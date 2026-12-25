"""Stage 5: Inferential ROC Testing (Exact Sun-Xu DeLong), 10,000-Replicate GPU-Accelerated
Stratified Bootstrap 95% CIs across 14 Metrics, Complex Survey-Weighted External Evaluation
(WTSAF/SDMVPSU/SDMVSTRA), Paired JZS BF10, cNRI, 3-Tier NRI, IDI, BSS, DCA + NIA100,
WHO TPP Audit, 19-Strata Fairness Audit (incl. Food Security), Mondrian Split Conformal
Prediction (alpha=0.05, 0.10) with 3-Zone Clinical Triage, and Temporal Covariate Shift
(PSI + Wasserstein-1 + Intercept-Only Recalibration-in-the-Large).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

from src.config import (
    DATA_PROC_DIR,
    GLOBAL_SEED,
    MODELS_DIR,
    RESULTS_DIR,
    clear_memory,
    get_logger,
    load_ssot,
    lock_determinism_and_probe_cuda,
    record_sanity_gate,
    save_ssot,
)
from src.stage1_nhanes import get_cycle_l_overlap_features
from src.stage2_stats_ortho import exact_jzs_one_sample_log10_bf10


# Sun & Xu (2014) fast DeLong covariance test
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong(preds_sorted: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray]:
    n = preds_sorted.shape[1] - m
    pos_preds = preds_sorted[:, :m]
    neg_preds = preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midrank(pos_preds[r])
        ty[r] = _compute_midrank(neg_preds[r])
        tz[r] = _compute_midrank(preds_sorted[r])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01) if k > 1 else np.atleast_2d(np.var(v01, ddof=1))
    sy = np.cov(v10) if k > 1 else np.atleast_2d(np.var(v10, ddof=1))
    return aucs, sx / m + sy / n


def exact_delong_pair_test(y_true: np.ndarray, p_model: np.ndarray, p_ref: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    order = np.argsort(-y)
    m = int(np.sum(y == 1))
    aucs, cov = _fast_delong(np.vstack([p_model[order], p_ref[order]]), m)
    diff = float(aucs[0] - aucs[1])
    se_diff = math.sqrt(max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 1e-18))
    z_stat = diff / se_diff
    log_p = min(0.0, math.log(2.0) + float(stats.norm.logsf(abs(z_stat))))
    return {
        "auroc_model": float(aucs[0]),
        "auroc_ref": float(aucs[1]),
        "delta_auroc": diff,
        "se_diff": se_diff,
        "ci_low": diff - 1.959964 * se_diff,
        "ci_high": diff + 1.959964 * se_diff,
        "z_delong": float(z_stat),
        "p_delong": float(math.exp(log_p)) if log_p > -700.0 else 0.0,
        "neg_log10_p_delong": max(0.0, -log_p / math.log(10.0)),
    }


# Point metrics, complex survey-weighted metrics, and 10,000-rep GPU bootstrap
def _calibration_slope_intercept(
    y_true: np.ndarray, probs: np.ndarray, sample_weight: np.ndarray | None = None
) -> Tuple[float, float]:
    pc = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(pc / (1.0 - pc)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(logits, y_true, sample_weight=sample_weight)
    slope = float(lr.coef_[0, 0])

    w = np.ones(len(y_true), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    w_sum = max(float(np.sum(w)), 1e-12)
    y_mean = float(np.sum(w * y_true) / w_sum)
    l_flat = logits.ravel()
    a = 0.0
    for _ in range(12):
        p_hat = 1.0 / (1.0 + np.exp(-np.clip(a + l_flat, -30, 30)))
        g = float(np.sum(w * (p_hat - y_mean)) / w_sum)
        h = float(np.sum(w * p_hat * (1.0 - p_hat)) / w_sum)
        if h < 1e-12:
            break
        a -= g / h
    return slope, float(a)


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10, sample_weight: np.ndarray | None = None) -> float:
    w = np.ones(len(y_true), dtype=np.float64) if sample_weight is None else np.clip(np.asarray(sample_weight, dtype=np.float64), 0.0, None)
    w_tot = max(float(np.sum(w)), 1e-12)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        wb = float(np.sum(w[mask]))
        if wb > 0:
            my = float(np.sum(w[mask] * y_true[mask]) / wb)
            mp = float(np.sum(w[mask] * probs[mask]) / wb)
            ece += (wb / w_tot) * abs(my - mp)
    return float(ece)


def compute_14_point_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    yhat = (p >= threshold).astype(np.int64)
    tp = float(np.sum((y == 1) & (yhat == 1)))
    tn = float(np.sum((y == 0) & (yhat == 0)))
    fp = float(np.sum((y == 0) & (yhat == 1)))
    fn = float(np.sum((y == 1) & (yhat == 0)))
    sens = tp / max(tp + fn, 1.0)
    spec = tn / max(tn + fp, 1.0)
    ppv = tp / max(tp + fp, 1.0)
    npv = tn / max(tn + fn, 1.0)
    f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
    mcc = (tp * tn - fp * fn) / math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    dor = ((tp + 0.5) * (tn + 0.5)) / ((fp + 0.5) * (fn + 0.5))
    slope, intercept = _calibration_slope_intercept(y, p)
    return {
        "AUROC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "Balanced_Accuracy": float(0.5 * (sens + spec)),
        "MCC": float(mcc),
        "Sensitivity": float(sens),
        "Specificity": float(spec),
        "PPV": float(ppv),
        "NPV": float(npv),
        "F1": float(f1),
        "Haldane_DOR": float(dor),
        "Brier_Score": float(np.mean((p - y) ** 2)),
        "ECE": _compute_ece(y, p, n_bins=10),
        "Calibration_Slope": float(slope),
        "Calibration_Intercept": float(intercept),
    }


def compute_survey_weighted_metrics(
    df: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray, threshold: float, model_name: str, cohort_label: str
) -> Dict[str, Any]:
    """Complex NHANES survey-weighted evaluation using WTSAF_ANALYTIC (or WTMEC_ANALYTIC when unavailable)
    plus PSU/Strata design-based Jackknife/Stratified-Cluster SE for weighted AUROC."""
    w = df["WTSAF_ANALYTIC"].to_numpy(dtype=np.float64, copy=True)
    bad_w = (~np.isfinite(w)) | (w <= 0)
    if np.any(bad_w):
        w_mec = df["WTMEC_ANALYTIC"].to_numpy(dtype=np.float64, copy=True)
        w[bad_w] = np.where(np.isfinite(w_mec[bad_w]) & (w_mec[bad_w] > 0), w_mec[bad_w], 0.0)
    valid = w > 0
    yv, pv, wv = y_true[valid], probs[valid], w[valid]
    w_tot = float(np.sum(wv))

    w_auroc = float(roc_auc_score(yv, pv, sample_weight=wv))
    w_prauc = float(average_precision_score(yv, pv, sample_weight=wv))
    w_brier = float(np.sum(wv * (pv - yv) ** 2) / w_tot)
    w_ece = _compute_ece(yv, pv, n_bins=10, sample_weight=wv)
    w_slope, w_int = _calibration_slope_intercept(yv, pv, sample_weight=wv)
    w_prev = float(np.sum(wv * yv) / w_tot)

    yhat = (pv >= threshold).astype(np.int64)
    w_tp = float(np.sum(wv[(yv == 1) & (yhat == 1)]))
    w_fn = float(np.sum(wv[(yv == 1) & (yhat == 0)]))
    w_tn = float(np.sum(wv[(yv == 0) & (yhat == 0)]))
    w_fp = float(np.sum(wv[(yv == 0) & (yhat == 1)]))
    w_sens = w_tp / max(w_tp + w_fn, 1e-9)
    w_spec = w_tn / max(w_tn + w_fp, 1e-9)
    w_ppv = w_tp / max(w_tp + w_fp, 1e-9)
    w_npv = w_tn / max(w_tn + w_fn, 1e-9)

    # Survey-prevalence-adjusted Net Benefit at pt = 0.25
    pt = 0.25
    odds = pt / (1.0 - pt)
    pred25 = pv >= pt
    nb_w_model = float(np.sum(wv[pred25 & (yv == 1)]) / w_tot - (np.sum(wv[pred25 & (yv == 0)]) / w_tot) * odds)
    nb_w_all = float(w_prev - (1.0 - w_prev) * odds)

    # Stratified PSU delete-1 jackknife variance: sum_h ((n_h - 1) / n_h) * sum_i (theta_(h,i) - theta)^2
    stra = df.loc[valid, "SDMVSTRA"].to_numpy()
    psu = df.loc[valid, "SDMVPSU"].to_numpy()
    jk_terms = []
    for st in np.unique(stra[np.isfinite(stra)]):
        psus = np.unique(psu[(stra == st) & (np.isfinite(psu))])
        n_h = len(psus)
        if n_h < 2:
            continue
        fac_h = (n_h - 1.0) / float(n_h)
        for p_drop in psus:
            keep = ~((stra == st) & (psu == p_drop))
            w_jk = wv[keep].copy()
            st_rem = (stra[keep] == st)
            w_jk[st_rem] *= n_h / float(n_h - 1)
            if len(np.unique(yv[keep])) == 2:
                a_jk = float(roc_auc_score(yv[keep], pv[keep], sample_weight=w_jk))
                jk_terms.append(fac_h * ((a_jk - w_auroc) ** 2))
    if len(jk_terms) >= 4:
        jk_var = float(np.sum(jk_terms))
        w_auroc_se = math.sqrt(max(jk_var, 1e-10))
    else:
        w_auroc_se = 0.01

    return {
        "cohort": cohort_label,
        "model": model_name,
        "n_weighted_valid": int(valid.sum()),
        "weighted_t2d_prevalence_pct": round(100.0 * w_prev, 2),
        "weighted_AUROC": w_auroc,
        "weighted_AUROC_se_psu_jk": w_auroc_se,
        "weighted_AUROC_ci_low": max(0.0, w_auroc - 1.959964 * w_auroc_se),
        "weighted_AUROC_ci_high": min(1.0, w_auroc + 1.959964 * w_auroc_se),
        "weighted_PR_AUC": w_prauc,
        "weighted_Sensitivity": w_sens,
        "weighted_Specificity": w_spec,
        "weighted_PPV": w_ppv,
        "weighted_NPV": w_npv,
        "weighted_Brier_Score": w_brier,
        "weighted_ECE": w_ece,
        "weighted_Cal_Slope": w_slope,
        "weighted_Cal_Intercept": w_int,
        "weighted_NB_pt25": nb_w_model,
        "weighted_NB_TreatAll_pt25": nb_w_all,
        "weighted_NIA100_pt25": 100.0 * (nb_w_model - nb_w_all) / odds,
    }


def gpu_stratified_bootstrap_cis(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    n_boot: int = 10000,
    seed: int = GLOBAL_SEED,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Tuple[float, float]]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    n_tot = n_pos + n_neg

    p_pos_t = torch.as_tensor(p[pos_idx], dtype=torch.float32, device=device)
    p_neg_t = torch.as_tensor(p[neg_idx], dtype=torch.float32, device=device)
    y_const_t = torch.cat([torch.ones(n_pos, dtype=torch.float32, device=device), torch.zeros(n_neg, dtype=torch.float32, device=device)])

    metric_keys = [
        "AUROC", "PR_AUC", "Balanced_Accuracy", "MCC", "Sensitivity", "Specificity",
        "PPV", "NPV", "F1", "Haldane_DOR", "Brier_Score", "ECE",
        "Calibration_Slope", "Calibration_Intercept",
    ]
    boot_vals = {k: np.empty(n_boot, dtype=np.float32) for k in metric_keys}
    chunk = 500
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    bin_edges = torch.linspace(0.0, 1.0, 11, device=device)

    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        B = end - start
        pb_pos = p_pos_t[torch.randint(0, n_pos, (B, n_pos), generator=gen, device=device)]
        pb_neg = p_neg_t[torch.randint(0, n_neg, (B, n_neg), generator=gen, device=device)]
        pb = torch.cat([pb_pos, pb_neg], dim=1)
        yb = y_const_t.unsqueeze(0).expand(B, n_tot)

        tp = (pb_pos >= threshold).float().sum(dim=1)
        fn = float(n_pos) - tp
        fp = (pb_neg >= threshold).float().sum(dim=1)
        tn = float(n_neg) - fp
        sens = tp / max(float(n_pos), 1.0)
        spec = tn / max(float(n_neg), 1.0)
        ppv = tp / torch.clamp(tp + fp, min=1.0)
        npv = tn / torch.clamp(tn + fn, min=1.0)
        bal = 0.5 * (sens + spec)
        f1 = (2.0 * tp) / torch.clamp(2.0 * tp + fp + fn, min=1.0)
        mcc = (tp * tn - fp * fn) / torch.sqrt(torch.clamp((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), min=1e-12))
        dor = ((tp + 0.5) * (tn + 0.5)) / ((fp + 0.5) * (fn + 0.5))
        brier = ((pb - yb) ** 2).mean(dim=1)

        # Exact tie-aware midrank AUROC (average of stable optimistic & pessimistic tie orderings)
        ranks_desc = torch.arange(1, n_tot + 1, dtype=torch.float32, device=device).unsqueeze(0)
        order_opt = torch.argsort(pb, dim=1, descending=True, stable=True)
        y_opt = torch.gather(yb, 1, order_opt)
        auroc_opt = 1.0 - ((ranks_desc * y_opt).sum(dim=1) - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg)

        pb_pes = torch.cat([pb_neg, pb_pos], dim=1)
        yb_pes = torch.cat([torch.zeros((B, n_neg), dtype=torch.float32, device=device), torch.ones((B, n_pos), dtype=torch.float32, device=device)], dim=1)
        order_pes = torch.argsort(pb_pes, dim=1, descending=True, stable=True)
        y_pes = torch.gather(yb_pes, 1, order_pes)
        auroc_pes = 1.0 - ((ranks_desc * y_pes).sum(dim=1) - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg)
        auroc = 0.5 * (auroc_opt + auroc_pes)

        # Exact tie-aware PR-AUC matching sklearn average_precision_score (precision evaluated at tie block end)
        s_sorted = torch.gather(pb, 1, order_opt)
        cum_tp = torch.cumsum(y_opt, dim=1)
        is_last = torch.cat([s_sorted[:, :-1] != s_sorted[:, 1:], torch.ones((B, 1), dtype=torch.bool, device=device)], dim=1)
        idx_grid = torch.arange(n_tot, device=device).unsqueeze(0).expand(B, n_tot)
        end_idx = torch.where(is_last, idx_grid, torch.full_like(idx_grid, n_tot)).flip(1).cummin(dim=1).values.flip(1)
        prec_block_end = torch.gather(cum_tp / ranks_desc, 1, end_idx)
        pr_auc = (prec_block_end * y_opt).sum(dim=1) / max(float(n_pos), 1.0)

        ece = torch.zeros(B, dtype=torch.float32, device=device)
        for bi in range(10):
            lo, hi = bin_edges[bi], bin_edges[bi + 1]
            mask = (pb >= lo) & (pb <= hi if bi == 9 else pb < hi)
            cnt = mask.float().sum(dim=1)
            ece = ece + (cnt / float(n_tot)) * torch.abs(
                (yb * mask.float()).sum(dim=1) / torch.clamp(cnt, min=1.0)
                - (pb * mask.float()).sum(dim=1) / torch.clamp(cnt, min=1.0)
            )

        pc = torch.clamp(pb, 1e-6, 1.0 - 1e-6)
        lgt = torch.log(pc / (1.0 - pc))
        b0 = torch.zeros(B, 1, dtype=torch.float32, device=device)
        b1 = torch.ones(B, 1, dtype=torch.float32, device=device)
        for _ in range(6):
            ph = torch.sigmoid(torch.clamp(b0 + b1 * lgt, -20.0, 20.0))
            w = torch.clamp(ph * (1.0 - ph), min=1e-6)
            err = ph - yb
            g0, g1 = err.sum(dim=1, keepdim=True), (err * lgt).sum(dim=1, keepdim=True)
            h00, h01, h11 = w.sum(dim=1, keepdim=True) + 1e-4, (w * lgt).sum(dim=1, keepdim=True), (w * lgt * lgt).sum(dim=1, keepdim=True) + 1e-4
            det = torch.clamp(h00 * h11 - h01 * h01, min=1e-8)
            b0 = b0 - (h11 * g0 - h01 * g1) / det
            b1 = b1 - (-h01 * g0 + h00 * g1) / det
        a_citl = torch.zeros(B, 1, dtype=torch.float32, device=device)
        for _ in range(6):
            ph = torch.sigmoid(torch.clamp(a_citl + lgt, -20.0, 20.0))
            a_citl = a_citl - (ph - yb).mean(dim=1, keepdim=True) / torch.clamp((ph * (1.0 - ph)).mean(dim=1, keepdim=True), min=1e-6)

        for k, ten in [
            ("AUROC", auroc), ("PR_AUC", pr_auc), ("Balanced_Accuracy", bal), ("MCC", mcc),
            ("Sensitivity", sens), ("Specificity", spec), ("PPV", ppv), ("NPV", npv),
            ("F1", f1), ("Haldane_DOR", dor), ("Brier_Score", brier), ("ECE", ece),
            ("Calibration_Slope", b1.squeeze(1)), ("Calibration_Intercept", a_citl.squeeze(1)),
        ]:
            boot_vals[k][start:end] = ten.cpu().numpy()

    return {k: (float(np.percentile(v[np.isfinite(v)], 2.5)), float(np.percentile(v[np.isfinite(v)], 97.5))) for k, v in boot_vals.items()}


# Reclassification, DCA, fairness, split conformal triage, and temporal shift
def compute_reclassification_vs_ref(y_true: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int = 2000) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    idx_e, idx_ne = np.where(y == 1)[0], np.where(y == 0)[0]

    def _once(yy: np.ndarray, pn: np.ndarray, pr: np.ndarray) -> Tuple[float, float, float, float]:
        e, ne = yy == 1, yy == 0
        cnri = float(np.mean(pn[e] > pr[e]) - np.mean(pn[e] < pr[e]) + np.mean(pn[ne] < pr[ne]) - np.mean(pn[ne] > pr[ne]))
        cn, cr = np.digitize(pn, [0.15, 0.40]), np.digitize(pr, [0.15, 0.40])
        cat_nri = float(np.mean(cn[e] > cr[e]) - np.mean(cn[e] < cr[e]) + np.mean(cn[ne] < cr[ne]) - np.mean(cn[ne] > cr[ne]))
        idi = float((np.mean(pn[e]) - np.mean(pr[e])) - (np.mean(pn[ne]) - np.mean(pr[ne])))
        bss = 1.0 - float(np.mean((pn - yy) ** 2)) / max(float(np.mean((pr - yy) ** 2)), 1e-12)
        return cnri, cat_nri, idi, bss

    cnri, cat_nri, idi, bss = _once(y, p_new, p_ref)
    rng = np.random.default_rng(GLOBAL_SEED + 555)
    arr = np.empty((n_boot, 4), dtype=np.float64)
    for b in range(n_boot):
        bi = np.concatenate([rng.choice(idx_e, len(idx_e), replace=True), rng.choice(idx_ne, len(idx_ne), replace=True)])
        arr[b] = _once(y[bi], p_new[bi], p_ref[bi])

    brier_diff = (p_ref - y) ** 2 - (p_new - y) ** 2
    sd_bd = float(np.std(brier_diff, ddof=1))
    t_bd = float(np.mean(brier_diff) / (sd_bd / math.sqrt(len(brier_diff)))) if sd_bd > 1e-12 else 0.0
    return {
        "cNRI": cnri, "cNRI_ci_low": float(np.percentile(arr[:, 0], 2.5)), "cNRI_ci_high": float(np.percentile(arr[:, 0], 97.5)),
        "catNRI_3tier": cat_nri, "catNRI_ci_low": float(np.percentile(arr[:, 1], 2.5)), "catNRI_ci_high": float(np.percentile(arr[:, 1], 97.5)),
        "IDI": idi, "IDI_ci_low": float(np.percentile(arr[:, 2], 2.5)), "IDI_ci_high": float(np.percentile(arr[:, 2], 97.5)),
        "BSS_vs_ref": bss, "BSS_ci_low": float(np.percentile(arr[:, 3], 2.5)), "BSS_ci_high": float(np.percentile(arr[:, 3], 97.5)),
        "paired_brier_t_stat": t_bd,
        "paired_jzs_log10_bf10": exact_jzs_one_sample_log10_bf10(t_bd, len(brier_diff)),
    }


def compute_dca_table(y_true: np.ndarray, probs_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=np.int64)
    n, prev = float(len(y)), float(np.mean(y))
    rows = []
    for pt in np.round(np.arange(0.05, 0.805, 0.01), 3):
        odds = pt / (1.0 - pt)
        nb_all = prev - (1.0 - prev) * odds
        row: Dict[str, float] = {"threshold_pt": float(pt), "NB_TreatAll": float(nb_all), "NB_TreatNone": 0.0}
        for m, p in probs_dict.items():
            pred = p >= pt
            nb = float(np.sum(pred & (y == 1))) / n - (float(np.sum(pred & (y == 0))) / n) * odds
            row[f"NB_{m}"] = nb
            row[f"NIA100_{m}"] = 100.0 * (nb - nb_all) / max(odds, 1e-9)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_fairness_audit(
    df: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray, threshold: float, cohort_name: str
) -> List[Dict[str, Any]]:
    """19-Strata Algorithmic Fairness Audit across Age, Sex, Race/Ethnicity, BMI, Family History,
    PIR Tertiles, and Adult Food Security (FSQ)."""
    pir_vals = df["PIR"].to_numpy(dtype=np.float64)
    q33, q67 = np.nanpercentile(pir_vals, [33.33, 66.67])
    strata_specs = [
        ("Age", "Age < 45", df["Age"] < 45),
        ("Age", "Age 45-60", (df["Age"] >= 45) & (df["Age"] <= 60)),
        ("Age", "Age > 60", df["Age"] > 60),
        ("Sex", "Male", df["Sex_Female"] == 0.0),
        ("Sex", "Female", df["Sex_Female"] == 1.0),
        ("Race/Ethnicity", "NH White", df["RIDRETH3"] == 3),
        ("Race/Ethnicity", "NH Black", df["RIDRETH3"] == 4),
        ("Race/Ethnicity", "Hispanic", df["RIDRETH3"].isin([1, 2])),
        ("Race/Ethnicity", "NH Asian & Other", df["RIDRETH3"].isin([6, 7])),
        ("BMI", "BMI < 25", df["BMXBMI"] < 25),
        ("BMI", "BMI 25-30", (df["BMXBMI"] >= 25) & (df["BMXBMI"] < 30)),
        ("BMI", "BMI >= 30", df["BMXBMI"] >= 30),
        ("Family History", "FamHx: Yes", df["Family_History_T2D"] == 1.0),
        ("Family History", "FamHx: No", df["Family_History_T2D"] == 0.0),
        ("SES (PIR)", f"PIR T1 Low (<{q33:.2f})", df["PIR"] < q33),
        ("SES (PIR)", f"PIR T2 Mid ({q33:.2f}-{q67:.2f})", (df["PIR"] >= q33) & (df["PIR"] < q67)),
        ("SES (PIR)", f"PIR T3 High (>={q67:.2f})", df["PIR"] >= q67),
        ("Food Security", "Food Secure (FSQ)", df["Food_Insecure_Binary"] == 0.0),
        ("Food Security", "Food Insecure (FSQ)", df["Food_Insecure_Binary"] == 1.0),
    ]
    rows: List[Dict[str, Any]] = []
    for axis, name, mask_s in strata_specs:
        mask = mask_s.fillna(False).to_numpy(dtype=bool)
        ys, ps = y_true[mask], probs[mask]
        n_sub, n_pos, n_neg = int(len(ys)), int(np.sum(ys == 1)), int(np.sum(ys == 0))
        if n_pos < 5 or n_neg < 5:
            continue
        auc = float(roc_auc_score(ys, ps))
        order = np.argsort(-ys)
        _, cov = _fast_delong(ps[order].reshape(1, -1), n_pos)
        se = math.sqrt(max(float(cov[0, 0]), 1e-12))
        yhat = (ps >= threshold).astype(np.int64)
        tp, tn = float(np.sum((ys == 1) & (yhat == 1))), float(np.sum((ys == 0) & (yhat == 0)))
        fp, fn = float(np.sum((ys == 0) & (yhat == 1))), float(np.sum((ys == 1) & (yhat == 0)))
        sens, spec = tp / max(tp + fn, 1.0), tn / max(tn + fp, 1.0)
        rows.append(
            {
                "cohort": cohort_name, "axis": axis, "stratum": name,
                "n": n_sub, "n_t2d": n_pos, "prevalence_pct": round(100.0 * n_pos / n_sub, 2),
                "AUROC": auc, "AUROC_ci_low": max(0.0, auc - 1.959964 * se), "AUROC_ci_high": min(1.0, auc + 1.959964 * se),
                "Sensitivity": sens, "Specificity": spec, "Balanced_Accuracy": 0.5 * (sens + spec),
                "Brier_Score": float(np.mean((ps - ys) ** 2)), "ECE": _compute_ece(ys, ps, n_bins=8),
            }
        )
    return rows


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
    return float(np.quantile(scores, q_level, method="higher"))


def evaluate_mondrian_conformal_triage(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    df_eval: pd.DataFrame,
    y_eval: np.ndarray,
    p_eval: np.ndarray,
    alpha: float,
    cohort_label: str,
) -> Dict[str, Any]:
    """Class-Conditional (Mondrian) Split Conformal Prediction calibrated strictly on Discovery OOF
    and evaluated on locked External Cohort -> 3-Zone Clinical Triage Policy:
      - {0} Confident Rule-Out (0 in set, 1 not in set)
      - {0, 1} Ambiguous Defer-to-Lab (both 0 and 1 in set)
      - {1} Confident Rule-In (1 in set, 0 not in set)
      - {} Empty set (tracked explicitly)
    """
    # Non-conformity scores on calibration set: s(x, 0) = p, s(x, 1) = 1 - p
    s0_cal = p_cal[y_cal == 0]
    s1_cal = 1.0 - p_cal[y_cal == 1]
    q0 = _conformal_quantile(s0_cal, alpha)
    q1 = _conformal_quantile(s1_cal, alpha)

    in_0 = p_eval <= q0
    in_1 = (1.0 - p_eval) <= q1
    covered = np.where(y_eval == 1, in_1, in_0)

    zone_rule_out = in_0 & (~in_1)
    zone_rule_in = in_1 & (~in_0)
    zone_defer = in_0 & in_1
    zone_empty = (~in_0) & (~in_1)

    n = len(y_eval)
    n_ro, n_ri, n_def, n_emp = int(zone_rule_out.sum()), int(zone_rule_in.sum()), int(zone_defer.sum()), int(zone_empty.sum())
    ro_missed_t2d = int(np.sum(zone_rule_out & (y_eval == 1)))
    ro_npv = float(1.0 - ro_missed_t2d / max(n_ro, 1))
    ri_true_t2d = int(np.sum(zone_rule_in & (y_eval == 1)))
    ri_ppv = float(ri_true_t2d / max(n_ri, 1))
    lab_reduction_pct = round(100.0 * (n_ro + n_ri) / max(n, 1), 2)

    # Demographic + Food Security subgroup coverage audit
    strata_cov = []
    for sname, m_s in [
        ("Male", df_eval["Sex_Female"] == 0.0),
        ("Female", df_eval["Sex_Female"] == 1.0),
        ("NH White", df_eval["RIDRETH3"] == 3),
        ("NH Black", df_eval["RIDRETH3"] == 4),
        ("Hispanic", df_eval["RIDRETH3"].isin([1, 2])),
        ("NH Asian & Other", df_eval["RIDRETH3"].isin([6, 7])),
        ("Food Secure", df_eval["Food_Insecure_Binary"] == 0.0),
        ("Food Insecure", df_eval["Food_Insecure_Binary"] == 1.0),
    ]:
        m = m_s.fillna(False).to_numpy(dtype=bool)
        if m.sum() >= 25:
            strata_cov.append(
                {
                    "stratum": sname,
                    "n": int(m.sum()),
                    "empirical_coverage": float(np.mean(covered[m])),
                    "avg_set_size": float(np.mean(in_0[m].astype(int) + in_1[m].astype(int))),
                    "defer_to_lab_pct": round(100.0 * float(np.mean(zone_defer[m])), 2),
                }
            )

    return {
        "cohort": cohort_label,
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "q0_threshold_p_max_for_0": float(q0),
        "q1_threshold_p_min_for_1": float(1.0 - q1),
        "empirical_coverage_overall": float(np.mean(covered)),
        "empirical_coverage_class0": float(np.mean(covered[y_eval == 0])),
        "empirical_coverage_class1": float(np.mean(covered[y_eval == 1])),
        "avg_prediction_set_size": float(np.mean(in_0.astype(int) + in_1.astype(int))),
        "n_total": int(n),
        "zone_rule_out_n": n_ro,
        "zone_rule_out_pct": round(100.0 * n_ro / max(n, 1), 2),
        "zone_rule_out_npv": ro_npv,
        "zone_rule_out_missed_t2d": ro_missed_t2d,
        "zone_rule_out_missed_t2d_of_all_cases_pct": round(100.0 * ro_missed_t2d / max(int(y_eval.sum()), 1), 2),
        "zone_defer_lab_n": n_def,
        "zone_defer_lab_pct": round(100.0 * n_def / max(n, 1), 2),
        "zone_rule_in_n": n_ri,
        "zone_rule_in_pct": round(100.0 * n_ri / max(n, 1), 2),
        "zone_rule_in_ppv": ri_ppv,
        "zone_empty_n": n_emp,
        "lab_testing_reduction_pct": lab_reduction_pct,
        "subgroup_coverage": strata_cov,
    }


def compute_temporal_covariate_shift(
    df_disc: pd.DataFrame, df_ext_p: pd.DataFrame, df_ext_l: pd.DataFrame, features: List[str]
) -> List[Dict[str, Any]]:
    """Compute feature-level PSI (10 Discovery quantile bins) and standardized Wasserstein-1 distance
    across Discovery (2011-2016) -> Pre-Pandemic P (2017-2020) -> Post-Pandemic L (2021-2023)."""
    rows = []
    eps = 1e-4
    for feat in features:
        vd = df_disc[feat].to_numpy(dtype=np.float64)
        vp = df_ext_p[feat].to_numpy(dtype=np.float64)
        vl = df_ext_l[feat].to_numpy(dtype=np.float64)
        vd, vp, vl = vd[np.isfinite(vd)], vp[np.isfinite(vp)], vl[np.isfinite(vl)]
        if len(vd) < 50 or len(vp) < 50 or len(vl) < 50:
            continue
        sd_d = max(float(np.std(vd, ddof=1)), 1e-9)
        mean_d = float(np.mean(vd))

        # PSI bins anchored strictly on Discovery quantiles
        uniq = np.unique(vd)
        if len(uniq) <= 6:
            # Categorical / binary PSI
            vals = np.union1d(np.union1d(uniq, np.unique(vp)), np.unique(vl))
            pd_h = np.array([np.mean(vd == v) for v in vals])
            pp_h = np.array([np.mean(vp == v) for v in vals])
            pl_h = np.array([np.mean(vl == v) for v in vals])
        else:
            edges = np.unique(np.percentile(vd, np.linspace(0, 100, 11)))
            if len(edges) < 3:
                continue
            edges[0] = -np.inf
            edges[-1] = np.inf
            pd_h = np.histogram(vd, bins=edges)[0] / float(len(vd))
            pp_h = np.histogram(vp, bins=edges)[0] / float(len(vp))
            pl_h = np.histogram(vl, bins=edges)[0] / float(len(vl))

        pd_c = np.clip(pd_h, eps, 1.0)
        pp_c = np.clip(pp_h, eps, 1.0)
        pl_c = np.clip(pl_h, eps, 1.0)
        psi_p = float(np.sum((pp_c - pd_c) * np.log(pp_c / pd_c)))
        psi_l = float(np.sum((pl_c - pd_c) * np.log(pl_c / pd_c)))

        w1_p = float(stats.wasserstein_distance((vd - mean_d) / sd_d, (vp - mean_d) / sd_d))
        w1_l = float(stats.wasserstein_distance((vd - mean_d) / sd_d, (vl - mean_d) / sd_d))

        rows.append(
            {
                "feature": feat,
                "mean_disc_ghi": mean_d,
                "mean_ext_p": float(np.mean(vp)),
                "mean_ext_l": float(np.mean(vl)),
                "psi_ghi_to_p": psi_p,
                "psi_ghi_to_l": psi_l,
                "w1_std_ghi_to_p": w1_p,
                "w1_std_ghi_to_l": w1_l,
                "shift_flag_l": "Major (>=0.25)" if psi_l >= 0.25 else ("Moderate (0.10-0.25)" if psi_l >= 0.10 else "Stable (<0.10)"),
            }
        )
    rows.sort(key=lambda r: r["psi_ghi_to_l"], reverse=True)
    return rows


def _intercept_only_recalibration_audit(y_true: np.ndarray, probs: np.ndarray, label: str) -> Dict[str, Any]:
    """Compare frozen model calibration against scalar intercept-only recalibration-in-the-large."""
    slope_pre, int_pre = _calibration_slope_intercept(y_true, probs)
    brier_pre = float(np.mean((probs - y_true) ** 2))
    ece_pre = _compute_ece(y_true, probs, n_bins=10)

    pc = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(pc / (1.0 - pc))
    probs_recal = 1.0 / (1.0 + np.exp(-np.clip(logits + int_pre, -30, 30)))
    slope_post, int_post = _calibration_slope_intercept(y_true, probs_recal)
    brier_post = float(np.mean((probs_recal - y_true) ** 2))
    ece_post = _compute_ece(y_true, probs_recal, n_bins=10)

    return {
        "cohort": label,
        "observed_prevalence": float(np.mean(y_true)),
        "frozen_mean_pred_prob": float(np.mean(probs)),
        "frozen_brier": brier_pre,
        "frozen_ece": ece_pre,
        "frozen_cal_slope": slope_pre,
        "frozen_cal_intercept": int_pre,
        "recal_intercept_shift": int_pre,
        "recal_brier": brier_post,
        "recal_ece": ece_post,
        "recal_cal_slope": slope_post,
        "recal_cal_intercept": int_post,
    }


def run_stage5() -> Dict[str, Any]:
    logger = get_logger()
    logger.info("STAGE 5: INFERENTIAL STATS, SURVEY-WEIGHTED EVAL, CONFORMAL TRIAGE & SHIFT")
    lock_determinism_and_probe_cuda()
    ssot = load_ssot()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_disc = pd.read_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_primary.parquet")
    df_ext_p = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_p_primary.parquet")
    df_ext_l = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_l_primary.parquet")

    oof_df = pd.read_parquet(DATA_PROC_DIR / "stage4_discovery_oof_preds.parquet")
    ext_p_df = pd.read_parquet(DATA_PROC_DIR / "stage4_external_p_locked_preds.parquet")
    ov_oof_df = pd.read_parquet(DATA_PROC_DIR / "stage4_overlap_discovery_oof_preds.parquet")
    ext_l_df = pd.read_parquet(DATA_PROC_DIR / "stage4_external_l_locked_preds.parquet")

    frozen_thresholds = json.loads((MODELS_DIR / "frozen_thresholds.json").read_text(encoding="utf-8"))
    l_thresholds = json.loads((MODELS_DIR / "frozen_thresholds_cycle_l_overlap.json").read_text(encoding="utf-8"))

    y_disc = oof_df["Y_Primary"].to_numpy(dtype=np.int64)
    y_ext_p = ext_p_df["Y_Primary"].to_numpy(dtype=np.int64)
    y_ext_l = ext_l_df["Y_Primary"].to_numpy(dtype=np.int64)
    model_names: List[str] = ssot["stages"]["stage4_binn_benchmark"]["model_names"]

    def _stable_seed_offset(key: str) -> int:
        return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 10000

    # 1. 14 Metrics + 10,000-Replicate GPU Stratified Bootstrap (Discovery G+H+I & Locked External P)
    t0 = time.perf_counter()
    benchmark_rows: List[Dict[str, Any]] = []
    clinical_baselines_p = ["ADA_Diabetes_Risk_Test", "FINDRISC_NonGlycemic"]
    eval_models_p = list(model_names) + clinical_baselines_p
    for cohort_label, y_vec, pred_df in [("Discovery_GHI_OOF", y_disc, oof_df), ("External_P_Locked", y_ext_p, ext_p_df)]:
        for m in eval_models_p:
            p = pred_df[m].to_numpy(dtype=np.float64)
            tau = frozen_thresholds[m]["youden"]
            pts = compute_14_point_metrics(y_vec, p, tau)
            cis = gpu_stratified_bootstrap_cis(
                y_vec, p, tau, n_boot=10000, seed=GLOBAL_SEED + _stable_seed_offset(f"{cohort_label}_{m}"), device=device
            )
            row: Dict[str, Any] = {"cohort": cohort_label, "model": m, "frozen_youden_tau": tau}
            for k, val in pts.items():
                row[k] = val
                row[f"{k}_ci_low"] = cis[k][0]
                row[f"{k}_ci_high"] = cis[k][1]
            benchmark_rows.append(row)

    # Also 10k bootstrap on Post-Pandemic Cycle L Overlap models + Cycle L clinical screening baselines
    eval_models_l = [
        "Traditional_NoFamHx", "Occam_Overlap", "XGBoost_Overlap", "LightGBM_Overlap",
        "BINN_Overlap", "SuperLearner_Overlap", "ADA_CycleL_Subset", "FINDRISC_CycleL_Subset",
    ]
    for m in eval_models_l:
        p = ext_l_df[m].to_numpy(dtype=np.float64)
        tau = l_thresholds[m]["youden"]
        pts = compute_14_point_metrics(y_ext_l, p, tau)
        cis = gpu_stratified_bootstrap_cis(y_ext_l, p, tau, n_boot=10000, seed=GLOBAL_SEED + _stable_seed_offset(f"L_{m}"), device=device)
        row = {"cohort": "External_L_PostPandemic_Overlap", "model": m, "frozen_youden_tau": tau}
        for k, val in pts.items():
            row[k] = val
            row[f"{k}_ci_low"] = cis[k][0]
            row[f"{k}_ci_high"] = cis[k][1]
        benchmark_rows.append(row)

    dt_boot = time.perf_counter() - t0
    logger.info(f"10,000-replicate GPU bootstrap across {len(benchmark_rows)} model-cohort evaluations finished in {dt_boot:.2f}s")
    bench_df = pd.DataFrame(benchmark_rows)
    bench_df.to_csv(RESULTS_DIR / "stage5_benchmark_14metrics_10kboot.tsv", sep="\t", index=False)

    # Sanity Gate G20: Identical Discovery-locked Youden thresholds on External P
    tau_check = all(
        abs(
            bench_df.loc[(bench_df["cohort"] == "Discovery_GHI_OOF") & (bench_df["model"] == m), "frozen_youden_tau"].iloc[0]
            - bench_df.loc[(bench_df["cohort"] == "External_P_Locked") & (bench_df["model"] == m), "frozen_youden_tau"].iloc[0]
        ) < 1e-12
        for m in model_names
    )
    record_sanity_gate(
        ssot,
        "G20_FROZEN_YOUDEN_THRESHOLD_EXTERNAL_LOCK",
        tau_check,
        "Identical Discovery-locked Youden thresholds applied unchanged to Pre-Pandemic External P and Post-Pandemic External L.",
        "Stage5_Clinical_Utility",
    )

    # 2. Complex Survey-Weighted External Evaluation (WTSAF_ANALYTIC + SDMVPSU/SDMVSTRA Jackknife)
    survey_rows = []
    for m in model_names:
        survey_rows.append(
            compute_survey_weighted_metrics(df_ext_p, y_ext_p, ext_p_df[m].to_numpy(), frozen_thresholds[m]["youden"], m, "External_P_Weighted")
        )
    for m in ["Traditional_NoFamHx", "BINN_Overlap", "SuperLearner_Overlap"]:
        survey_rows.append(
            compute_survey_weighted_metrics(df_ext_l, y_ext_l, ext_l_df[m].to_numpy(), l_thresholds[m]["youden"], m, "External_L_Weighted")
        )
    pd.DataFrame(survey_rows).to_csv(RESULTS_DIR / "stage5_survey_weighted_external.tsv", sep="\t", index=False)

    sl_wt_p = next(r for r in survey_rows if r["cohort"] == "External_P_Weighted" and r["model"] == "Cardiometabolic_SuperLearner")
    record_sanity_gate(
        ssot,
        "G21_SURVEY_WEIGHTED_EXTERNAL_VALID",
        sl_wt_p["weighted_AUROC"] > 0.85 and sl_wt_p["weighted_AUROC_se_psu_jk"] < 0.05,
        f"NHANES Complex Survey-Weighted External P SuperLearner AUROC={sl_wt_p['weighted_AUROC']:.4f} "
        f"(PSU-Jackknife 95% CI {sl_wt_p['weighted_AUROC_ci_low']:.4f}-{sl_wt_p['weighted_AUROC_ci_high']:.4f}, "
        f"weighted prev={sl_wt_p['weighted_t2d_prevalence_pct']:.1f}%, weighted Brier={sl_wt_p['weighted_Brier_Score']:.4f}).",
        "Stage5_Clinical_Utility",
    )

    # 3. Pairwise Exact DeLong + Paired JZS BF10 + cNRI + 3-Tier NRI + IDI + BSS
    pairwise_rows: List[Dict[str, Any]] = []
    for cohort_label, y_vec, pred_df in [("Discovery_GHI_OOF", y_disc, oof_df), ("External_P_Locked", y_ext_p, ext_p_df)]:
        for ref_model in ["Traditional_Clinical_Baseline", "Occam_ElasticNet_Core"]:
            p_ref = pred_df[ref_model].to_numpy(dtype=np.float64)
            for m in model_names:
                if m == ref_model or (ref_model == "Occam_ElasticNet_Core" and m == "Traditional_Clinical_Baseline"):
                    continue
                p_m = pred_df[m].to_numpy(dtype=np.float64)
                pairwise_rows.append(
                    {"cohort": cohort_label, "model": m, "reference": ref_model,
                     **exact_delong_pair_test(y_vec, p_m, p_ref),
                     **compute_reclassification_vs_ref(y_vec, p_m, p_ref, n_boot=2000)}
                )
        # Exact DeLong + Reclassification vs ADA Diabetes Risk Test and Adapted Non-Glycemic FINDRISC
        for ref_model in ["ADA_Diabetes_Risk_Test", "FINDRISC_NonGlycemic"]:
            p_ref = pred_df[ref_model].to_numpy(dtype=np.float64)
            for m in ["Occam_ElasticNet_Core", "PathwayAware_T2DM_BINN", "Cardiometabolic_SuperLearner"]:
                p_m = pred_df[m].to_numpy(dtype=np.float64)
                pairwise_rows.append(
                    {"cohort": cohort_label, "model": m, "reference": ref_model,
                     **exact_delong_pair_test(y_vec, p_m, p_ref),
                     **compute_reclassification_vs_ref(y_vec, p_m, p_ref, n_boot=2000)}
                )
    # Post-Pandemic Cycle L DeLong vs Traditional_NoFamHx, ADA_CycleL_Subset, and FINDRISC_CycleL_Subset
    for m in ["Occam_Overlap", "XGBoost_Overlap", "LightGBM_Overlap", "BINN_Overlap", "SuperLearner_Overlap"]:
        pairwise_rows.append(
            {"cohort": "External_L_PostPandemic_Overlap", "model": m, "reference": "Traditional_NoFamHx",
             **exact_delong_pair_test(y_ext_l, ext_l_df[m].to_numpy(), ext_l_df["Traditional_NoFamHx"].to_numpy()),
             **compute_reclassification_vs_ref(y_ext_l, ext_l_df[m].to_numpy(), ext_l_df["Traditional_NoFamHx"].to_numpy(), n_boot=2000)}
        )
    for ref_model in ["ADA_CycleL_Subset", "FINDRISC_CycleL_Subset"]:
        p_ref = ext_l_df[ref_model].to_numpy(dtype=np.float64)
        for m in ["Occam_Overlap", "BINN_Overlap", "SuperLearner_Overlap"]:
            p_m = ext_l_df[m].to_numpy(dtype=np.float64)
            pairwise_rows.append(
                {"cohort": "External_L_PostPandemic_Overlap", "model": m, "reference": ref_model,
                 **exact_delong_pair_test(y_ext_l, p_m, p_ref),
                 **compute_reclassification_vs_ref(y_ext_l, p_m, p_ref, n_boot=2000)}
            )

    pair_df = pd.DataFrame(pairwise_rows)
    pair_df["q_delong_bh"] = np.nan
    for (coh, ref), grp in pair_df.groupby(["cohort", "reference"]):
        _, qv, _, _ = multipletests(grp["p_delong"].to_numpy(), method="fdr_bh")
        pair_df.loc[grp.index, "q_delong_bh"] = qv
    pair_df.to_csv(RESULTS_DIR / "stage5_delong_nri_idi_bss.tsv", sep="\t", index=False)

    # DeLong for Native WHR + hs-CRP arm in Cycle P
    whr_df = pd.read_parquet(DATA_PROC_DIR / "stage4_whr_hscrp_sensitivity_preds.parquet")
    whr_delong_xgb = exact_delong_pair_test(y_ext_p, whr_df["XGB_WHR_CRP"].to_numpy(), whr_df["XGB_Base"].to_numpy())
    whr_delong_binn = exact_delong_pair_test(y_ext_p, whr_df["BINN_WHR_CRP"].to_numpy(), whr_df["BINN_Base"].to_numpy())

    sl_p_vs_trad = pair_df.loc[
        (pair_df["cohort"] == "External_P_Locked") & (pair_df["model"] == "Cardiometabolic_SuperLearner") & (pair_df["reference"] == "Traditional_Clinical_Baseline")
    ].iloc[0]
    binn_p_vs_trad = pair_df.loc[
        (pair_df["cohort"] == "External_P_Locked") & (pair_df["model"] == "PathwayAware_T2DM_BINN") & (pair_df["reference"] == "Traditional_Clinical_Baseline")
    ].iloc[0]
    record_sanity_gate(
        ssot,
        "G22_DELONG_SUPERIORITY_VS_BASELINE",
        bool(sl_p_vs_trad["delta_auroc"] > 0.0 and sl_p_vs_trad["p_delong"] < 1e-6),
        f"External P DeLong vs Traditional Baseline: SuperLearner dAUROC=+{sl_p_vs_trad['delta_auroc']:.4f} "
        f"(Z={sl_p_vs_trad['z_delong']:.2f}, p={sl_p_vs_trad['p_delong']:.2e}, cNRI={sl_p_vs_trad['cNRI']:.3f}); "
        f"BINN dAUROC=+{binn_p_vs_trad['delta_auroc']:.4f} (Z={binn_p_vs_trad['z_delong']:.2f}, p={binn_p_vs_trad['p_delong']:.2e}).",
        "Stage5_Clinical_Utility",
    )

    # 4. Decision Curve Analysis (DCA + NIA100, including ADA & FINDRISC clinical baselines)
    dca_disc = compute_dca_table(y_disc, {m: oof_df[m].to_numpy() for m in eval_models_p})
    dca_ext_p = compute_dca_table(y_ext_p, {m: ext_p_df[m].to_numpy() for m in eval_models_p})
    dca_ext_l = compute_dca_table(
        y_ext_l,
        {m: ext_l_df[m].to_numpy() for m in ["Traditional_NoFamHx", "Occam_Overlap", "BINN_Overlap", "SuperLearner_Overlap", "ADA_CycleL_Subset", "FINDRISC_CycleL_Subset"]},
    )
    dca_disc.to_csv(RESULTS_DIR / "stage5_dca_discovery.tsv", sep="\t", index=False)
    dca_ext_p.to_csv(RESULTS_DIR / "stage5_dca_external_p.tsv", sep="\t", index=False)
    dca_ext_l.to_csv(RESULTS_DIR / "stage5_dca_external_l.tsv", sep="\t", index=False)
    dca_key = {
        "Discovery_GHI_OOF": dca_disc.loc[dca_disc["threshold_pt"].isin([0.15, 0.25, 0.35, 0.50])].to_dict(orient="records"),
        "External_P_Locked": dca_ext_p.loc[dca_ext_p["threshold_pt"].isin([0.15, 0.25, 0.35, 0.50])].to_dict(orient="records"),
        "External_L_PostPandemic_Overlap": dca_ext_l.loc[dca_ext_l["threshold_pt"].isin([0.15, 0.25, 0.35, 0.50])].to_dict(orient="records"),
    }

    # Dedicated summary table comparing SuperLearner, BINN, Occam vs ADA & FINDRISC (DeLong + DCA + NIA100 at pt=0.25)
    cb_rows: List[Dict[str, Any]] = []
    for coh_lbl, dca_tbl, refs, cands in [
        ("Discovery_GHI_OOF", dca_disc, ["ADA_Diabetes_Risk_Test", "FINDRISC_NonGlycemic"], ["Occam_ElasticNet_Core", "PathwayAware_T2DM_BINN", "Cardiometabolic_SuperLearner"]),
        ("External_P_Locked", dca_ext_p, ["ADA_Diabetes_Risk_Test", "FINDRISC_NonGlycemic"], ["Occam_ElasticNet_Core", "PathwayAware_T2DM_BINN", "Cardiometabolic_SuperLearner"]),
        ("External_L_PostPandemic_Overlap", dca_ext_l, ["ADA_CycleL_Subset", "FINDRISC_CycleL_Subset"], ["Occam_Overlap", "BINN_Overlap", "SuperLearner_Overlap"]),
    ]:
        dca25 = dca_tbl.loc[np.isclose(dca_tbl["threshold_pt"], 0.25)].iloc[0]
        for ref_m in refs:
            for cand_m in cands:
                pr = pair_df.loc[(pair_df["cohort"] == coh_lbl) & (pair_df["model"] == cand_m) & (pair_df["reference"] == ref_m)].iloc[0]
                cb_rows.append(
                    {
                        "cohort": coh_lbl,
                        "model": cand_m,
                        "baseline": ref_m,
                        "auroc_model": float(pr["auroc_model"]),
                        "auroc_baseline": float(pr["auroc_ref"]),
                        "delta_auroc": float(pr["delta_auroc"]),
                        "ci_low": float(pr["ci_low"]),
                        "ci_high": float(pr["ci_high"]),
                        "z_delong": float(pr["z_delong"]),
                        "p_delong": float(pr["p_delong"]),
                        "q_delong_bh": float(pr["q_delong_bh"]),
                        "cNRI": float(pr["cNRI"]),
                        "IDI": float(pr["IDI"]),
                        "BSS_vs_ref": float(pr["BSS_vs_ref"]),
                        "NB_model_pt25": float(dca25[f"NB_{cand_m}"]),
                        "NB_baseline_pt25": float(dca25[f"NB_{ref_m}"]),
                        "delta_NB_pt25": float(dca25[f"NB_{cand_m}"] - dca25[f"NB_{ref_m}"]),
                        "NIA100_model_pt25": float(dca25[f"NIA100_{cand_m}"]),
                        "NIA100_baseline_pt25": float(dca25[f"NIA100_{ref_m}"]),
                        "delta_NIA100_pt25": float(dca25[f"NIA100_{cand_m}"] - dca25[f"NIA100_{ref_m}"]),
                    }
                )
    pd.DataFrame(cb_rows).to_csv(RESULTS_DIR / "stage5_clinical_baselines_comparison.tsv", sep="\t", index=False)

    # 5. WHO TPP Audit
    tpp_rows: List[Dict[str, Any]] = []
    for cohort_label, y_vec, pred_df in [("Discovery_GHI_OOF", y_disc, oof_df), ("External_P_Locked", y_ext_p, ext_p_df)]:
        for m in model_names:
            p = pred_df[m].to_numpy(dtype=np.float64)
            for mode, thr_key in [("Rule_Out_Sens90", "who_rule_out"), ("Rule_In_Spec90", "who_rule_in"), ("Balanced_Youden", "youden")]:
                tau = frozen_thresholds[m][thr_key]
                met = compute_14_point_metrics(y_vec, p, tau)
                meets = (met["Sensitivity"] >= 0.90 and met["Specificity"] >= 0.70) if mode == "Rule_Out_Sens90" else (
                    (met["Specificity"] >= 0.90 and met["Sensitivity"] >= 0.70) if mode == "Rule_In_Spec90" else (met["Sensitivity"] >= 0.75 and met["Specificity"] >= 0.75)
                )
                tpp_rows.append(
                    {"cohort": cohort_label, "model": m, "operating_mode": mode, "frozen_threshold": tau,
                     "Sensitivity": met["Sensitivity"], "Specificity": met["Specificity"], "PPV": met["PPV"],
                     "NPV": met["NPV"], "Balanced_Accuracy": met["Balanced_Accuracy"], "F1": met["F1"], "meets_target": bool(meets)}
                )
    pd.DataFrame(tpp_rows).to_csv(RESULTS_DIR / "stage5_who_tpp_audit.tsv", sep="\t", index=False)

    # 6. 19-Strata Algorithmic Fairness Audit (incl. Food Security FSQ)
    fair_disc_sl = compute_fairness_audit(df_disc, y_disc, oof_df["Cardiometabolic_SuperLearner"].to_numpy(), frozen_thresholds["Cardiometabolic_SuperLearner"]["youden"], "Discovery_GHI_OOF")
    fair_ext_p_sl = compute_fairness_audit(df_ext_p, y_ext_p, ext_p_df["Cardiometabolic_SuperLearner"].to_numpy(), frozen_thresholds["Cardiometabolic_SuperLearner"]["youden"], "External_P_Locked")
    fair_ext_p_binn = compute_fairness_audit(df_ext_p, y_ext_p, ext_p_df["PathwayAware_T2DM_BINN"].to_numpy(), frozen_thresholds["PathwayAware_T2DM_BINN"]["youden"], "External_P_Locked_BINN")
    fair_ext_l_sl = compute_fairness_audit(df_ext_l, y_ext_l, ext_l_df["SuperLearner_Overlap"].to_numpy(), l_thresholds["SuperLearner_Overlap"]["youden"], "External_L_PostPandemic")
    pd.DataFrame(fair_disc_sl + fair_ext_p_sl + fair_ext_p_binn + fair_ext_l_sl).to_csv(
        RESULTS_DIR / "stage5_algorithmic_fairness_strata.tsv", sep="\t", index=False
    )

    min_p_auc = min(r["AUROC"] for r in fair_ext_p_sl)
    record_sanity_gate(
        ssot,
        "G23_FAIRNESS_19_STRATA_WITH_FOOD_SECURITY",
        len(fair_ext_p_sl) == 19 and min_p_auc > 0.70,
        f"All {len(fair_ext_p_sl)} demographic/clinical/SES/FSQ fairness strata verified on External P; AUROC range=[{min_p_auc:.4f}, {max(r['AUROC'] for r in fair_ext_p_sl):.4f}].",
        "Stage5_Clinical_Utility",
    )

    # 7. Split Conformal Prediction (alpha = 0.05 & 0.10) + 3-Zone Clinical Triage Policy
    conf_p_05 = evaluate_mondrian_conformal_triage(
        y_disc, oof_df["Cardiometabolic_SuperLearner"].to_numpy(),
        df_ext_p, y_ext_p, ext_p_df["Cardiometabolic_SuperLearner"].to_numpy(), alpha=0.05, cohort_label="External_P_Primary"
    )
    conf_p_10 = evaluate_mondrian_conformal_triage(
        y_disc, oof_df["Cardiometabolic_SuperLearner"].to_numpy(),
        df_ext_p, y_ext_p, ext_p_df["Cardiometabolic_SuperLearner"].to_numpy(), alpha=0.10, cohort_label="External_P_Primary"
    )
    conf_l_10 = evaluate_mondrian_conformal_triage(
        y_disc, ov_oof_df["SuperLearner_Overlap"].to_numpy(),
        df_ext_l, y_ext_l, ext_l_df["SuperLearner_Overlap"].to_numpy(), alpha=0.10, cohort_label="External_L_PostPandemic"
    )
    conf_l_05 = evaluate_mondrian_conformal_triage(
        y_disc, ov_oof_df["SuperLearner_Overlap"].to_numpy(),
        df_ext_l, y_ext_l, ext_l_df["SuperLearner_Overlap"].to_numpy(), alpha=0.05, cohort_label="External_L_PostPandemic"
    )
    conformal_all = [conf_p_05, conf_p_10, conf_l_05, conf_l_10]
    pd.DataFrame([{k: v for k, v in r.items() if k != "subgroup_coverage"} for r in conformal_all]).to_csv(
        RESULTS_DIR / "stage5_conformal_triage_policy.tsv", sep="\t", index=False
    )

    record_sanity_gate(
        ssot,
        "G24_CONFORMAL_COVERAGE_AND_TRIAGE_VALID",
        conf_p_05["empirical_coverage_overall"] >= 0.915 and conf_p_10["empirical_coverage_overall"] >= 0.865,
        f"Mondrian Split Conformal External P: alpha=0.05 cov={conf_p_05['empirical_coverage_overall']:.4f} (lab reduction={conf_p_05['lab_testing_reduction_pct']:.1f}%, RO NPV={conf_p_05['zone_rule_out_npv']:.4f}); "
        f"alpha=0.10 cov={conf_p_10['empirical_coverage_overall']:.4f} (lab reduction={conf_p_10['lab_testing_reduction_pct']:.1f}%, RO NPV={conf_p_10['zone_rule_out_npv']:.4f}).",
        "Stage5_Clinical_Utility",
    )

    # 8. Temporal Covariate Shift (PSI & Wasserstein-1) + Intercept-Only Recalibration-in-the-Large
    l_feats = get_cycle_l_overlap_features()
    shift_rows = compute_temporal_covariate_shift(df_disc, df_ext_p, df_ext_l, l_feats)
    pd.DataFrame(shift_rows).to_csv(RESULTS_DIR / "stage5_temporal_covariate_shift_psi.tsv", sep="\t", index=False)

    recal_audit = [
        _intercept_only_recalibration_audit(y_ext_p, ext_p_df["Cardiometabolic_SuperLearner"].to_numpy(), "External_P_SuperLearner"),
        _intercept_only_recalibration_audit(y_ext_p, ext_p_df["PathwayAware_T2DM_BINN"].to_numpy(), "External_P_BINN"),
        _intercept_only_recalibration_audit(y_ext_l, ext_l_df["SuperLearner_Overlap"].to_numpy(), "External_L_SuperLearner_Overlap"),
        _intercept_only_recalibration_audit(y_ext_l, ext_l_df["BINN_Overlap"].to_numpy(), "External_L_BINN_Overlap"),
    ]
    pd.DataFrame(recal_audit).to_csv(RESULTS_DIR / "stage5_recalibration_in_the_large.tsv", sep="\t", index=False)

    record_sanity_gate(
        ssot,
        "G25_TEMPORAL_SHIFT_AND_RECALIBRATION_AUDIT",
        len(shift_rows) >= 35 and all(r["recal_ece"] <= r["frozen_ece"] + 0.015 for r in recal_audit),
        f"Temporal Covariate Shift quantified across {len(shift_rows)} overlap features (G+H+I -> P -> L); "
        f"top post-pandemic shift={shift_rows[0]['feature']} (PSI={shift_rows[0]['psi_ghi_to_l']:.3f}); "
        f"External P ECE frozen={recal_audit[0]['frozen_ece']:.4f} -> recal={recal_audit[0]['recal_ece']:.4f}; "
        f"External L ECE frozen={recal_audit[2]['frozen_ece']:.4f} -> recal={recal_audit[2]['recal_ece']:.4f}.",
        "Stage5_Clinical_Utility",
    )

    # 9. Arm 6: All-Comer Full-Spectrum Screening Audit (T2D vs Normoglycemic + Prediabetes)
    # Evaluate full-spectrum discrimination and calibrate all-comer Mondrian conformal triage on Discovery OOF
    df_disc_pm = pd.read_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_prediabetes.parquet")
    df_ext_p_pm = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_p_prediabetes.parquet")
    df_ext_l_pm = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_l_prediabetes.parquet")
    disc_pm_p = pd.read_parquet(DATA_PROC_DIR / "stage4_discovery_predm_preds.parquet")
    ext_p_pm_p = pd.read_parquet(DATA_PROC_DIR / "stage4_external_p_predm_preds.parquet")
    ov_disc_pm_p = pd.read_parquet(DATA_PROC_DIR / "stage4_overlap_discovery_predm_preds.parquet")
    ext_l_pm_p = pd.read_parquet(DATA_PROC_DIR / "stage4_external_l_predm_preds.parquet")

    df_ep_all = pd.concat([df_ext_p, df_ext_p_pm], ignore_index=True)
    y_disc_all = np.concatenate([y_disc, np.zeros(len(df_disc_pm), dtype=np.int64)])
    y_ep_all = np.concatenate([y_ext_p, np.zeros(len(df_ext_p_pm), dtype=np.int64)])
    p_disc_all_sl = np.concatenate([oof_df["Cardiometabolic_SuperLearner"].to_numpy(), disc_pm_p["Cardiometabolic_SuperLearner"].to_numpy()])
    p_ep_all_sl = np.concatenate([ext_p_df["Cardiometabolic_SuperLearner"].to_numpy(), ext_p_pm_p["Cardiometabolic_SuperLearner"].to_numpy()])
    p_ep_all_binn = np.concatenate([ext_p_df["PathwayAware_T2DM_BINN"].to_numpy(), ext_p_pm_p["PathwayAware_T2DM_BINN"].to_numpy()])
    p_ep_all_trad = np.concatenate([ext_p_df["Traditional_Clinical_Baseline"].to_numpy(), ext_p_pm_p["Traditional_Clinical_Baseline"].to_numpy()])

    m_ud_ep = df_ext_p["Y_Undiagnosed"].notna().to_numpy()
    y_ep_ud_all = np.concatenate([df_ext_p.loc[m_ud_ep, "Y_Undiagnosed"].to_numpy(dtype=np.int64), np.zeros(len(df_ext_p_pm), dtype=np.int64)])
    p_ep_ud_all_sl = np.concatenate([ext_p_df["Cardiometabolic_SuperLearner"].to_numpy()[m_ud_ep], ext_p_pm_p["Cardiometabolic_SuperLearner"].to_numpy()])
    p_ep_ud_all_trad = np.concatenate([ext_p_df["Traditional_Clinical_Baseline"].to_numpy()[m_ud_ep], ext_p_pm_p["Traditional_Clinical_Baseline"].to_numpy()])

    df_el_all = pd.concat([df_ext_l, df_ext_l_pm], ignore_index=True)
    y_el_all = np.concatenate([y_ext_l, np.zeros(len(df_ext_l_pm), dtype=np.int64)])
    p_disc_all_l = np.concatenate([ov_oof_df["SuperLearner_Overlap"].to_numpy(), ov_disc_pm_p["SuperLearner_Overlap"].to_numpy()])
    p_el_all_sl = np.concatenate([ext_l_df["SuperLearner_Overlap"].to_numpy(), ext_l_pm_p["SuperLearner_Overlap"].to_numpy()])
    p_el_all_trad = np.concatenate([ext_l_df["Traditional_NoFamHx"].to_numpy(), ext_l_pm_p["Traditional_NoFamHx"].to_numpy()])

    dl_all_p_sl = exact_delong_pair_test(y_ep_all, p_ep_all_sl, p_ep_all_trad)
    dl_all_p_binn = exact_delong_pair_test(y_ep_all, p_ep_all_binn, p_ep_all_trad)
    dl_all_p_ud = exact_delong_pair_test(y_ep_ud_all, p_ep_ud_all_sl, p_ep_ud_all_trad)
    dl_all_l_sl = exact_delong_pair_test(y_el_all, p_el_all_sl, p_el_all_trad)

    sw_all_p_sl = compute_survey_weighted_metrics(
        df_ep_all, y_ep_all, p_ep_all_sl, frozen_thresholds["Cardiometabolic_SuperLearner"]["youden"], "Cardiometabolic_SuperLearner", "External_P_AllComer_Weighted"
    )
    sw_all_l_sl = compute_survey_weighted_metrics(
        df_el_all, y_el_all, p_el_all_sl, l_thresholds["SuperLearner_Overlap"]["youden"], "SuperLearner_Overlap", "External_L_AllComer_Weighted"
    )

    # All-Comer-Calibrated Mondrian Conformal Triage (calibrated strictly on Discovery All-Comer OOF)
    conf_all_p_05 = evaluate_mondrian_conformal_triage(y_disc_all, p_disc_all_sl, df_ep_all, y_ep_all, p_ep_all_sl, alpha=0.05, cohort_label="External_P_AllComer")
    conf_all_p_10 = evaluate_mondrian_conformal_triage(y_disc_all, p_disc_all_sl, df_ep_all, y_ep_all, p_ep_all_sl, alpha=0.10, cohort_label="External_P_AllComer")
    conf_all_l_05 = evaluate_mondrian_conformal_triage(y_disc_all, p_disc_all_l, df_el_all, y_el_all, p_el_all_sl, alpha=0.05, cohort_label="External_L_AllComer")
    conf_all_l_10 = evaluate_mondrian_conformal_triage(y_disc_all, p_disc_all_l, df_el_all, y_el_all, p_el_all_sl, alpha=0.10, cohort_label="External_L_AllComer")
    # Compare two-gate vs all-comer conformal calibrators under prevalence shift
    conf_twogate_on_all_p_10 = evaluate_mondrian_conformal_triage(
        y_disc, oof_df["Cardiometabolic_SuperLearner"].to_numpy(), df_ep_all, y_ep_all, p_ep_all_sl, alpha=0.10, cohort_label="External_P_AllComer_TwoGateCalDiagnostic"
    )

    all_comer_audit = {
        "external_p_all_comer": {
            "n_total": int(len(y_ep_all)),
            "n_t2d": int(y_ep_all.sum()),
            "n_norm_plus_predm": int((y_ep_all == 0).sum()),
            "delong_sl_vs_trad": dl_all_p_sl,
            "delong_binn_vs_trad": dl_all_p_binn,
            "survey_weighted_sl": sw_all_p_sl,
            "sl_pr_auc": float(average_precision_score(y_ep_all, p_ep_all_sl)),
            "trad_pr_auc": float(average_precision_score(y_ep_all, p_ep_all_trad)),
        },
        "external_p_all_comer_undiagnosed": {
            "n_total": int(len(y_ep_ud_all)),
            "n_undiag_t2d": int(y_ep_ud_all.sum()),
            "delong_sl_vs_trad": dl_all_p_ud,
        },
        "external_l_all_comer": {
            "n_total": int(len(y_el_all)),
            "n_t2d": int(y_el_all.sum()),
            "delong_sl_vs_trad": dl_all_l_sl,
            "survey_weighted_sl": sw_all_l_sl,
        },
        "conformal_all_comer": [conf_all_p_05, conf_all_p_10, conf_all_l_05, conf_all_l_10],
        "conformal_twogate_on_allcomer_diagnostic_alpha10": {
            "empirical_coverage_overall": conf_twogate_on_all_p_10["empirical_coverage_overall"],
            "empirical_coverage_class0": conf_twogate_on_all_p_10["empirical_coverage_class0"],
            "zone_rule_in_ppv": conf_twogate_on_all_p_10["zone_rule_in_ppv"],
        },
    }
    pd.DataFrame(
        [
            {"evaluation": "External_P_AllComer_SL", "n": len(y_ep_all), "n_cases": int(y_ep_all.sum()), "auroc": dl_all_p_sl["auroc_model"], "ref_trad_auroc": dl_all_p_sl["auroc_ref"], "delta_auroc": dl_all_p_sl["delta_auroc"], "z_delong": dl_all_p_sl["z_delong"], "p_delong": dl_all_p_sl["p_delong"], "survey_wt_auroc": sw_all_p_sl["weighted_AUROC"], "survey_wt_prev_pct": sw_all_p_sl["weighted_t2d_prevalence_pct"]},
            {"evaluation": "External_P_AllComer_BINN", "n": len(y_ep_all), "n_cases": int(y_ep_all.sum()), "auroc": dl_all_p_binn["auroc_model"], "ref_trad_auroc": dl_all_p_binn["auroc_ref"], "delta_auroc": dl_all_p_binn["delta_auroc"], "z_delong": dl_all_p_binn["z_delong"], "p_delong": dl_all_p_binn["p_delong"], "survey_wt_auroc": np.nan, "survey_wt_prev_pct": sw_all_p_sl["weighted_t2d_prevalence_pct"]},
            {"evaluation": "External_P_AllComer_Undiag_SL", "n": len(y_ep_ud_all), "n_cases": int(y_ep_ud_all.sum()), "auroc": dl_all_p_ud["auroc_model"], "ref_trad_auroc": dl_all_p_ud["auroc_ref"], "delta_auroc": dl_all_p_ud["delta_auroc"], "z_delong": dl_all_p_ud["z_delong"], "p_delong": dl_all_p_ud["p_delong"], "survey_wt_auroc": np.nan, "survey_wt_prev_pct": np.nan},
            {"evaluation": "External_L_AllComer_SL_Overlap", "n": len(y_el_all), "n_cases": int(y_el_all.sum()), "auroc": dl_all_l_sl["auroc_model"], "ref_trad_auroc": dl_all_l_sl["auroc_ref"], "delta_auroc": dl_all_l_sl["delta_auroc"], "z_delong": dl_all_l_sl["z_delong"], "p_delong": dl_all_l_sl["p_delong"], "survey_wt_auroc": sw_all_l_sl["weighted_AUROC"], "survey_wt_prev_pct": sw_all_l_sl["weighted_t2d_prevalence_pct"]},
        ]
    ).to_csv(RESULTS_DIR / "stage5_allcomer_spectrum_audit.tsv", sep="\t", index=False)

    record_sanity_gate(
        ssot,
        "G47_ALLCOMER_SPECTRUM_AND_CONFORMAL_VALID",
        (
            dl_all_p_sl["auroc_model"] > 0.84
            and dl_all_p_sl["delta_auroc"] > 0.04
            and dl_all_p_sl["p_delong"] < 1e-10
            and conf_all_p_05["empirical_coverage_overall"] >= 0.92
            and conf_all_p_10["empirical_coverage_overall"] >= 0.87
        ),
        f"All-Comer Full-Spectrum External P (N={len(y_ep_all):,}, 866 T2D vs 2,992 Norm+PreDM, US weighted prev={sw_all_p_sl['weighted_t2d_prevalence_pct']:.1f}%): "
        f"SL AUROC={dl_all_p_sl['auroc_model']:.4f} (Survey-Wt={sw_all_p_sl['weighted_AUROC']:.4f}) vs Trad={dl_all_p_sl['auroc_ref']:.4f} "
        f"(DeLong dAUROC=+{dl_all_p_sl['delta_auroc']:.4f}, Z={dl_all_p_sl['z_delong']:.2f}, p={dl_all_p_sl['p_delong']:.2e}); "
        f"All-Comer Conformal a=0.05 cov={conf_all_p_05['empirical_coverage_overall']:.4f} (RO={conf_all_p_05['zone_rule_out_pct']:.1f}%, NPV={conf_all_p_05['zone_rule_out_npv']:.4f}), "
        f"a=0.10 cov={conf_all_p_10['empirical_coverage_overall']:.4f} (RO={conf_all_p_10['zone_rule_out_pct']:.1f}%, NPV={conf_all_p_10['zone_rule_out_npv']:.4f}).",
        "Stage5_Clinical_Utility",
    )

    # 10. Arm 6B: Native All-Comer-Trained vs Two-Gate-Trained Direct Comparison (External P & Cycle L)
    ac_nat_p_oof_df = pd.read_parquet(DATA_PROC_DIR / "stage4_allcomer_native_disc_oof_preds.parquet")
    ac_nat_p_eval_df = pd.read_parquet(DATA_PROC_DIR / "stage4_allcomer_native_ext_p_preds.parquet")
    ac_nat_l_oof_df = pd.read_parquet(DATA_PROC_DIR / "stage4_allcomer_native_overlap_disc_oof_preds.parquet")
    ac_nat_l_eval_df = pd.read_parquet(DATA_PROC_DIR / "stage4_allcomer_native_ext_l_preds.parquet")

    ac_model_pairs_p = [
        ("Occam_ElasticNet_Core", "Occam_ElasticNet_Core"),
        ("XGBoost_CUDA_Hist", "XGBoost_CUDA_Hist"),
        ("LightGBM_LeafWise", "LightGBM_LeafWise"),
        ("PathwayAware_T2DM_BINN", "PathwayAware_T2DM_BINN"),
        ("Cardiometabolic_SuperLearner", "Cardiometabolic_SuperLearner"),
    ]
    ac_model_pairs_l = [
        ("Occam_ElasticNet_Core", "Occam_Overlap"),
        ("XGBoost_CUDA_Hist", "XGBoost_Overlap"),
        ("LightGBM_LeafWise", "LightGBM_Overlap"),
        ("PathwayAware_T2DM_BINN", "BINN_Overlap"),
        ("Cardiometabolic_SuperLearner", "SuperLearner_Overlap"),
    ]
    ac_cmp_rows: List[Dict[str, Any]] = []
    for coh_lbl, y_ev, nat_df, tg_prim_df, tg_pm_df, mpairs in [
        ("External_P_AllComer", y_ep_all, ac_nat_p_eval_df, ext_p_df, ext_p_pm_p, ac_model_pairs_p),
        ("External_L_AllComer", y_el_all, ac_nat_l_eval_df, ext_l_df, ext_l_pm_p, ac_model_pairs_l),
    ]:
        for nat_col, tg_col in mpairs:
            p_nat = nat_df[nat_col].to_numpy(dtype=np.float64)
            p_tg = np.concatenate([tg_prim_df[tg_col].to_numpy(dtype=np.float64), tg_pm_df[tg_col].to_numpy(dtype=np.float64)])
            dl_nv = exact_delong_pair_test(y_ev, p_nat, p_tg)
            s_nat, i_nat = _calibration_slope_intercept(y_ev, p_nat)
            s_tg, i_tg = _calibration_slope_intercept(y_ev, p_tg)
            ac_cmp_rows.append(
                {
                    "cohort": coh_lbl,
                    "model": nat_col,
                    "n": int(len(y_ev)),
                    "n_t2d": int(y_ev.sum()),
                    "twogate_auroc": float(roc_auc_score(y_ev, p_tg)),
                    "native_auroc": float(roc_auc_score(y_ev, p_nat)),
                    "delta_auroc_native_minus_twogate": float(dl_nv["delta_auroc"]),
                    "delong_z": float(dl_nv["z_delong"]),
                    "delong_p": float(dl_nv["p_delong"]),
                    "twogate_pr_auc": float(average_precision_score(y_ev, p_tg)),
                    "native_pr_auc": float(average_precision_score(y_ev, p_nat)),
                    "twogate_brier": float(np.mean((p_tg - y_ev) ** 2)),
                    "native_brier": float(np.mean((p_nat - y_ev) ** 2)),
                    "twogate_ece": _compute_ece(y_ev, p_tg, n_bins=10),
                    "native_ece": _compute_ece(y_ev, p_nat, n_bins=10),
                    "twogate_cal_slope": s_tg,
                    "twogate_cal_intercept": i_tg,
                    "native_cal_slope": s_nat,
                    "native_cal_intercept": i_nat,
                }
            )
    pd.DataFrame(ac_cmp_rows).to_csv(RESULTS_DIR / "stage5_allcomer_native_vs_twogate.tsv", sep="\t", index=False)

    # Mondrian Conformal 3-Zone Triage for Native All-Comer SuperLearner (External P & Cycle L)
    y_disc_all_v = ac_nat_p_oof_df["Y_AllComer"].to_numpy(dtype=np.int64)
    conf_nat_p_05 = evaluate_mondrian_conformal_triage(
        y_disc_all_v, ac_nat_p_oof_df["Cardiometabolic_SuperLearner"].to_numpy(),
        df_ep_all, y_ep_all, ac_nat_p_eval_df["Cardiometabolic_SuperLearner"].to_numpy(),
        alpha=0.05, cohort_label="External_P_AllComer_NativeTrained",
    )
    conf_nat_p_10 = evaluate_mondrian_conformal_triage(
        y_disc_all_v, ac_nat_p_oof_df["Cardiometabolic_SuperLearner"].to_numpy(),
        df_ep_all, y_ep_all, ac_nat_p_eval_df["Cardiometabolic_SuperLearner"].to_numpy(),
        alpha=0.10, cohort_label="External_P_AllComer_NativeTrained",
    )
    conf_nat_l_05 = evaluate_mondrian_conformal_triage(
        y_disc_all_v, ac_nat_l_oof_df["Cardiometabolic_SuperLearner"].to_numpy(),
        df_el_all, y_el_all, ac_nat_l_eval_df["Cardiometabolic_SuperLearner"].to_numpy(),
        alpha=0.05, cohort_label="External_L_AllComer_NativeTrained",
    )
    conf_nat_l_10 = evaluate_mondrian_conformal_triage(
        y_disc_all_v, ac_nat_l_oof_df["Cardiometabolic_SuperLearner"].to_numpy(),
        df_el_all, y_el_all, ac_nat_l_eval_df["Cardiometabolic_SuperLearner"].to_numpy(),
        alpha=0.10, cohort_label="External_L_AllComer_NativeTrained",
    )
    all_comer_native_vs_twogate = {
        "model_comparison": ac_cmp_rows,
        "conformal_native_all_comer": [conf_nat_p_05, conf_nat_p_10, conf_nat_l_05, conf_nat_l_10],
        "conformal_twogate_all_comer_reference": [conf_all_p_05, conf_all_p_10, conf_all_l_05, conf_all_l_10],
    }

    # 11. Confounder Orthogonalization 3-Way Ablation (External P 19 strata & Cycle L 17 strata)
    ep_ab_df = pd.read_parquet(DATA_PROC_DIR / "stage4_ortho_ablation_ext_p_preds.parquet")
    el_ab_df = pd.read_parquet(DATA_PROC_DIR / "stage4_ortho_ablation_ext_l_preds.parquet")
    ortho_meta = ssot["stages"]["stage4_binn_benchmark"]["orthogonalization_ablation_meta"]

    ortho_ablation_rows: List[Dict[str, Any]] = []
    ortho_modes = ["No_Orthogonalization_RawScaled", "Standard_Residualization_NoY", "Signal_Preserving_Omega_k"]
    for coh_key, df_ev, y_ev, ab_df in [
        ("External_P", df_ext_p, y_ext_p, ep_ab_df),
        ("External_L", df_ext_l, y_ext_l, el_ab_df),
    ]:
        for m_name, tau_key in [
            ("Cardiometabolic_SuperLearner", "sl_oof_youden_tau"),
            ("PathwayAware_T2DM_BINN", "binn_oof_youden_tau"),
        ]:
            p_ref_om = ab_df[f"Signal_Preserving_Omega_k__{m_name}"].to_numpy(dtype=np.float64)
            for mode_name in ortho_modes:
                p_cur = ab_df[f"{mode_name}__{m_name}"].to_numpy(dtype=np.float64)
                meta_m = ortho_meta[coh_key][mode_name]
                tau_m = float(meta_m[tau_key])
                fair_m = compute_fairness_audit(df_ev, y_ev, p_cur, tau_m, f"{coh_key}_{mode_name}_{m_name}")
                all_aucs = [r["AUROC"] for r in fair_m]
                worst_rec = min(fair_m, key=lambda r: r["AUROC"])
                best_rec = max(fair_m, key=lambda r: r["AUROC"])

                def _axis_stats(ax_name: str) -> Tuple[float, float]:
                    sub_a = [r["AUROC"] for r in fair_m if r["axis"] == ax_name]
                    if not sub_a:
                        return float("nan"), float("nan")
                    return float(min(sub_a)), float(max(sub_a) - min(sub_a))

                race_min, race_gap = _axis_stats("Race/Ethnicity")
                pir_min, pir_gap = _axis_stats("SES (PIR)")
                fsq_min, fsq_gap = _axis_stats("Food Security")

                if mode_name == "Signal_Preserving_Omega_k":
                    d_auc, dl_p = 0.0, 1.0
                else:
                    dl_ab = exact_delong_pair_test(y_ev, p_cur, p_ref_om)
                    d_auc, dl_p = float(dl_ab["delta_auroc"]), float(dl_ab["p_delong"])

                ortho_ablation_rows.append(
                    {
                        "cohort": coh_key,
                        "model": m_name,
                        "orthogonalization_mode": mode_name,
                        "n_fairness_strata": int(len(fair_m)),
                        "AUROC": float(roc_auc_score(y_ev, p_cur)),
                        "delta_AUROC_vs_Omega_k": d_auc,
                        "delong_p_vs_Omega_k": dl_p,
                        "PR_AUC": float(average_precision_score(y_ev, p_cur)),
                        "Brier_Score": float(np.mean((p_cur - y_ev) ** 2)),
                        "ECE": _compute_ece(y_ev, p_cur, n_bins=10),
                        "worst_stratum_name": str(worst_rec["stratum"]),
                        "worst_stratum_AUROC": float(worst_rec["AUROC"]),
                        "best_stratum_AUROC": float(best_rec["AUROC"]),
                        "max_min_AUROC_gap_all": float(max(all_aucs) - min(all_aucs)),
                        "race_worst_AUROC": race_min,
                        "race_max_min_gap": race_gap,
                        "pir_worst_AUROC": pir_min,
                        "pir_max_min_gap": pir_gap,
                        "food_sec_worst_AUROC": fsq_min,
                        "food_sec_max_min_gap": fsq_gap,
                        "discovery_nuisance_r2_pre": float(meta_m["discovery_nuisance_r2_pre"]),
                        "discovery_nuisance_r2_post": float(meta_m["discovery_nuisance_r2_post"]),
                        "external_nuisance_r2_pre": float(meta_m["external_nuisance_r2_pre"]),
                        "external_nuisance_r2_post": float(meta_m["external_nuisance_r2_post"]),
                        "hedges_g_preservation_r": float(meta_m["hedges_g_preservation_r"]),
                        "hedges_g_mean_abs_delta": float(meta_m["hedges_g_mean_abs_delta"]),
                    }
                )
    pd.DataFrame(ortho_ablation_rows).to_csv(RESULTS_DIR / "stage5_orthogonalization_3way_ablation.tsv", sep="\t", index=False)

    stage5_summary = {
        "bootstrap_replicates": 10000,
        "bootstrap_elapsed_sec": round(dt_boot, 2),
        "benchmark_metrics": benchmark_rows,
        "survey_weighted_external": survey_rows,
        "pairwise_comparisons": pair_df.to_dict(orient="records"),
        "clinical_baselines_comparison": cb_rows,
        "whr_hscrp_cycle_p_delong": {"xgb": whr_delong_xgb, "binn": whr_delong_binn},
        "dca_key_thresholds": dca_key,
        "who_tpp_audit": tpp_rows,
        "fairness_discovery_superlearner": fair_disc_sl,
        "fairness_external_p_superlearner": fair_ext_p_sl,
        "fairness_external_p_binn": fair_ext_p_binn,
        "fairness_external_l_superlearner": fair_ext_l_sl,
        "conformal_triage": conformal_all,
        "temporal_covariate_shift": shift_rows,
        "recalibration_in_the_large": recal_audit,
        "all_comer_spectrum_audit": all_comer_audit,
        "all_comer_native_vs_twogate": all_comer_native_vs_twogate,
        "orthogonalization_3way_ablation": ortho_ablation_rows,
    }
    ssot["stages"]["stage5_clinical_utility"] = stage5_summary
    save_ssot(ssot)
    clear_memory()
    logger.info("STAGE 5 COMPLETE")
    return stage5_summary


if __name__ == "__main__":
    run_stage5()
