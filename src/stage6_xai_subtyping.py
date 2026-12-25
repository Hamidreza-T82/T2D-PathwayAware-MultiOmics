"""Stage 6: Axiomatic Tri-Modal XAI (Exact TreeSHAP, Exact Second-Order TreeSHAP Interaction
Tensor Phi_{j,m}, 256-Point Gauss-Legendre 6-Pillar BINN Path-Integrated Gradients, and
1,000-Repeat GPU Permutation Importance on Locked External P), Expanded 2x2 Biological Synergy
(incl. Weight Trajectory & Sleep/Psychosocial Epistasis), and Regime B Unsupervised T2D
Phenotypic Subtyping with External Replication, CKD (KIQ_U) & Insulin-Dependency (DIQ050)
Enrichment, and Prospective 9-Year US Linked Mortality Stratification.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import torch
import xgboost as xgb
from scipy import stats
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_PROC_DIR,
    GLOBAL_SEED,
    MODELS_DIR,
    PILLAR_ONTOLOGY,
    RESULTS_DIR,
    clear_memory,
    get_logger,
    load_ssot,
    lock_determinism_and_probe_cuda,
    record_sanity_gate,
    save_ssot,
)
from src.stage1_nhanes import get_regime_a_features
from src.stage4_binn_benchmark import PathwayAwareT2DMBINN


def _gauss_legendre_ig_256(
    model: PathwayAwareT2DMBINN, X_np: np.ndarray, device: torch.device, batch_size: int = 64
) -> Tuple[np.ndarray, float]:
    model.eval()
    nodes_leg, weights_leg = np.polynomial.legendre.leggauss(256)
    t_nodes = torch.as_tensor(0.5 * (nodes_leg + 1.0), dtype=torch.float32, device=device)
    w_nodes = torch.as_tensor(0.5 * weights_leg, dtype=torch.float32, device=device)

    N, P = X_np.shape
    ig_out = np.zeros((N, P), dtype=np.float64)
    max_comp_err = 0.0

    with torch.no_grad():
        f_x0 = float(model(torch.zeros((1, P), dtype=torch.float32, device=device)).item())

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        xb = torch.as_tensor(X_np[s:e], dtype=torch.float32, device=device)
        B = xb.shape[0]
        with torch.no_grad():
            f_xb = model(xb).detach().cpu().numpy()

        grad_accum = torch.zeros((B, P), dtype=torch.float32, device=device)
        for m0 in range(0, 256, 32):
            m1 = m0 + 32
            tm = t_nodes[m0:m1].view(1, 32, 1)
            wm = w_nodes[m0:m1].view(1, 32, 1)
            x_interp = (xb.unsqueeze(1) * tm).reshape(B * 32, P).detach().requires_grad_(True)
            out = model(x_interp).sum()
            grads = torch.autograd.grad(out, x_interp, create_graph=False)[0].view(B, 32, P)
            grad_accum += (grads * wm).sum(dim=1)

        ig_b = (xb * grad_accum).detach().cpu().numpy().astype(np.float64)
        ig_out[s:e] = ig_b
        max_comp_err = max(max_comp_err, float(np.max(np.abs(ig_b.sum(axis=1) - (f_xb - f_x0)))))

    return ig_out, max_comp_err


def _gpu_permutation_importance_1000(
    binn_models: List[PathwayAwareT2DMBINN],
    X_folds_ext: List[np.ndarray],
    y_ext: np.ndarray,
    n_repeats: int = 1000,
    device: torch.device = torch.device("cuda"),
) -> Tuple[np.ndarray, np.ndarray]:
    N, P = X_folds_ext[0].shape
    y_t = torch.as_tensor(y_ext, dtype=torch.float32, device=device)
    n_pos = float((y_t == 1).sum().item())
    n_neg = float((y_t == 0).sum().item())
    X_tensors = [torch.as_tensor(xf, dtype=torch.float32, device=device) for xf in X_folds_ext]

    def _ens(x_list: List[torch.Tensor]) -> torch.Tensor:
        acc = None
        for m, xt in zip(binn_models, x_list):
            lg = m(xt)
            acc = lg if acc is None else acc + lg
        return acc / float(len(binn_models))

    def _gpu_auroc_batch(scores: torch.Tensor) -> torch.Tensor:
        R = scores.shape[0]
        order = torch.argsort(scores, dim=1, descending=True)
        y_sorted = torch.gather(y_t.unsqueeze(0).expand(R, N), 1, order)
        ranks = torch.arange(1, N + 1, dtype=torch.float32, device=device).unsqueeze(0)
        return 1.0 - ((ranks * y_sorted).sum(dim=1) - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg)

    with torch.no_grad():
        base_auc = float(_gpu_auroc_batch(_ens(X_tensors).unsqueeze(0)).item())

    gen = torch.Generator(device=device)
    gen.manual_seed(GLOBAL_SEED + 606)
    mean_drop = np.zeros(P, dtype=np.float64)
    sd_drop = np.zeros(P, dtype=np.float64)
    chunk = 50
    for j in range(P):
        drops = np.empty(n_repeats, dtype=np.float64)
        for s in range(0, n_repeats, chunk):
            e = min(s + chunk, n_repeats)
            R = e - s
            # Vectorized permutation batch: evaluate (R*N, P) in a single batched forward pass
            rand_keys = torch.rand((R, N), generator=gen, device=device)
            perms = torch.argsort(rand_keys, dim=1)  # (R, N)
            with torch.no_grad():
                acc_scores = None
                for m, xt in zip(binn_models, X_tensors):
                    xb = xt.unsqueeze(0).expand(R, N, P).clone()
                    xb[:, :, j] = xt[perms, j]
                    lg = m(xb.reshape(R * N, P)).view(R, N)
                    acc_scores = lg if acc_scores is None else acc_scores + lg
                aucs_r = _gpu_auroc_batch(acc_scores / float(len(binn_models))).cpu().numpy()
            drops[s:e] = base_auc - aucs_r
        mean_drop[j] = float(np.mean(drops))
        sd_drop[j] = float(np.std(drops, ddof=1))
    return mean_drop, sd_drop


def _synergy_2x2_analysis(
    df: pd.DataFrame,
    feat_a: str,
    feat_b: str,
    cut_a: float,
    cut_b: float,
    label_a: str,
    label_b: str,
    cohort_label: str,
) -> Dict[str, Any]:
    import statsmodels.api as sm

    sub = df[["Y_Primary", feat_a, feat_b]].dropna().copy()
    a = (sub[feat_a] >= cut_a).astype(int).to_numpy()
    b = (sub[feat_b] >= cut_b).astype(int).to_numpy()
    y = sub["Y_Primary"].astype(int).to_numpy()

    def _cell(ma: np.ndarray, mb: np.ndarray) -> Tuple[int, int]:
        m = ma & mb
        return int(np.sum(y[m] == 1)), int(np.sum(y[m] == 0))

    c00, c10, c01, c11 = _cell(a == 0, b == 0), _cell(a == 1, b == 0), _cell(a == 0, b == 1), _cell(a == 1, b == 1)

    def _or(c_exp: Tuple[int, int], c_ref: Tuple[int, int]) -> Tuple[float, float, float]:
        a1, b1, a0, b0 = c_exp[0] + 0.5, c_exp[1] + 0.5, c_ref[0] + 0.5, c_ref[1] + 0.5
        lor = math.log((a1 * b0) / (b1 * a0))
        se = math.sqrt(1.0 / a1 + 1.0 / b1 + 1.0 / a0 + 1.0 / b0)
        return math.exp(lor), math.exp(lor - 1.96 * se), math.exp(lor + 1.96 * se)

    or10, or10_lo, or10_hi = _or(c10, c00)
    or01, or01_lo, or01_hi = _or(c01, c00)
    or11, or11_lo, or11_hi = _or(c11, c00)
    reri = or11 - or10 - or01 + 1.0
    ap = reri / max(or11, 1e-9)
    denom_s = (or10 - 1.0) + (or01 - 1.0)
    synergy_s = (or11 - 1.0) / denom_s if abs(denom_s) > 1e-6 else float("nan")

    try:
        logit_mod = sm.Logit(y, sm.add_constant(np.column_stack([a, b, a * b]))).fit(disp=False)
        mult_beta, mult_p = float(logit_mod.params[3]), float(logit_mod.pvalues[3])
    except Exception:
        mult_beta, mult_p = 0.0, 1.0

    rng = np.random.default_rng(GLOBAL_SEED + 777)
    n = len(y)
    reri_boot = np.empty(2000, dtype=np.float64)
    for bi in range(2000):
        idx = rng.integers(0, n, size=n)
        ab, bb, yb = a[idx], b[idx], y[idx]
        r00 = (int(np.sum(yb[(ab == 0) & (bb == 0)] == 1)), int(np.sum(yb[(ab == 0) & (bb == 0)] == 0)))
        r10 = (int(np.sum(yb[(ab == 1) & (bb == 0)] == 1)), int(np.sum(yb[(ab == 1) & (bb == 0)] == 0)))
        r01 = (int(np.sum(yb[(ab == 0) & (bb == 1)] == 1)), int(np.sum(yb[(ab == 0) & (bb == 1)] == 0)))
        r11 = (int(np.sum(yb[(ab == 1) & (bb == 1)] == 1)), int(np.sum(yb[(ab == 1) & (bb == 1)] == 0)))
        o10, _, _ = _or(r10, r00)
        o01, _, _ = _or(r01, r00)
        o11, _, _ = _or(r11, r00)
        reri_boot[bi] = o11 - o10 - o01 + 1.0

    return {
        "cohort": cohort_label,
        "pair": f"{label_a} x {label_b}",
        "feat_a": feat_a, "feat_b": feat_b, "cut_a": float(cut_a), "cut_b": float(cut_b),
        "n_total": int(n),
        "cells_t2d_ctrl": {"00": list(c00), "10": list(c10), "01": list(c01), "11": list(c11)},
        "OR_A_only": or10, "OR_A_ci": [or10_lo, or10_hi],
        "OR_B_only": or01, "OR_B_ci": [or01_lo, or01_hi],
        "OR_Both": or11, "OR_Both_ci": [or11_lo, or11_hi],
        "RERI": float(reri),
        "RERI_ci": [float(np.percentile(reri_boot, 2.5)), float(np.percentile(reri_boot, 97.5))],
        "AP_due_to_interaction": float(ap),
        "Synergy_Index_S": float(synergy_s) if np.isfinite(synergy_s) else None,
        "multiplicative_interaction_beta": mult_beta,
        "multiplicative_interaction_p": mult_p,
    }


def _multi_group_logrank_test(times: np.ndarray, events: np.ndarray, groups: np.ndarray) -> Tuple[float, float]:
    """Exact K-group Mantel-Haenszel log-rank chi-square test (pure NumPy/SciPy)."""
    uniq_g = np.unique(groups)
    K = len(uniq_g)
    if K < 2:
        return 0.0, 1.0
    event_times = np.unique(times[events == 1])
    O_minus_E = np.zeros(K, dtype=np.float64)
    V = np.zeros((K, K), dtype=np.float64)
    for t in event_times:
        at_risk = times >= t
        n_total = float(np.sum(at_risk))
        if n_total <= 1.0:
            continue
        d_total = float(np.sum((times == t) & (events == 1)))
        n_k = np.array([float(np.sum(at_risk & (groups == g))) for g in uniq_g])
        d_k = np.array([float(np.sum((times == t) & (events == 1) & (groups == g))) for g in uniq_g])
        e_k = n_k * (d_total / n_total)
        O_minus_E += (d_k - e_k)
        factor = d_total * (n_total - d_total) / (n_total * n_total * max(n_total - 1.0, 1.0))
        for i in range(K):
            for j in range(K):
                if i == j:
                    V[i, i] += factor * n_k[i] * (n_total - n_k[i])
                else:
                    V[i, j] -= factor * n_k[i] * n_k[j]
    # Drop last group (rank K-1)
    u = O_minus_E[:-1]
    V_sub = V[:-1, :-1]
    chi2 = float(u @ np.linalg.pinv(V_sub) @ u)
    pval = float(stats.chi2.sf(max(chi2, 0.0), K - 1))
    return chi2, pval


def _run_regime_b_subtyping(df_disc: pd.DataFrame, df_ext_p: pd.DataFrame) -> Dict[str, Any]:
    """Regime B unsupervised T2D phenotypic subtyping across features measured in G+H+I and P
    with External Replication, CKD (KIQ_U) & Insulin-Dependency (DIQ050) Complication Enrichment,
    and Prospective 9-Year US Linked Mortality Validation."""
    t2d_disc = df_disc.loc[df_disc["Y_Primary"] == 1.0].copy().reset_index(drop=True)
    t2d_ext = df_ext_p.loc[df_ext_p["Y_Primary"] == 1.0].copy().reset_index(drop=True)

    # All 8 traits measured natively across G, H, I, and P
    raw_feats = ["HOMA_IR", "HOMA_B", "WHtR", "TG_HDL", "ALT", "GGT", "Family_History_T2D", "Pct_Wt_Change_10yr"]
    log_skew = {"HOMA_IR", "HOMA_B", "TG_HDL", "ALT", "GGT"}

    def _prep(d: pd.DataFrame, med: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
        M = np.zeros((len(d), len(raw_feats)), dtype=np.float64)
        for j, c in enumerate(raw_feats):
            v = d[c].to_numpy(dtype=np.float64, copy=True)
            if c in log_skew:
                v = np.log1p(np.clip(v, 0.0, None))
            M[:, j] = v
        if med is None:
            med = np.nanmedian(M, axis=0)
        for j in range(M.shape[1]):
            M[~np.isfinite(M[:, j]), j] = med[j]
        return M, med

    M_disc, disc_meds = _prep(t2d_disc)
    M_ext, _ = _prep(t2d_ext, disc_meds)
    sc = StandardScaler().fit(M_disc)
    Z_disc = np.clip(sc.transform(M_disc), -4.0, 4.0)
    Z_ext = np.clip(sc.transform(M_ext), -4.0, 4.0)

    k_eval = []
    gmm_models: Dict[int, GaussianMixture] = {}
    for k in range(2, 7):
        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=15, random_state=GLOBAL_SEED)
        labels_g = gmm.fit_predict(Z_disc)
        bic = float(gmm.bic(Z_disc))
        sil_g = float(silhouette_score(Z_disc, labels_g))
        labels_w = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z_disc)
        sil_w = float(silhouette_score(Z_disc, labels_w))
        k_eval.append({"K": k, "gmm_bic": bic, "gmm_silhouette": sil_g, "ward_silhouette": sil_w, "min_cluster_n": int(np.min(np.bincount(labels_g)))})
        gmm_models[k] = gmm

    valid_ks = [r for r in k_eval if r["K"] >= 3 and r["K"] <= 5 and r["min_cluster_n"] >= 80]
    if not valid_ks:
        valid_ks = [r for r in k_eval if r["K"] >= 3 and r["min_cluster_n"] >= 40]
    best_k_entry = min(valid_ks, key=lambda r: r["gmm_bic"])
    k_opt = int(best_k_entry["K"])
    best_gmm = gmm_models[k_opt]

    labels_disc = best_gmm.predict(Z_disc)
    labels_ext = best_gmm.predict(Z_ext)

    # Order clusters deterministically by mean HOMA-IR descending
    ir_means = [float(np.mean(Z_disc[labels_disc == c, 0])) for c in range(k_opt)]
    order_map = {old_c: new_c for new_c, old_c in enumerate(np.argsort(ir_means)[::-1])}
    labels_disc = np.array([order_map[c] for c in labels_disc], dtype=int)
    labels_ext = np.array([order_map[c] for c in labels_ext], dtype=int)

    profiles_disc, profiles_ext = [], []
    cent_disc = np.zeros((k_opt, len(raw_feats)))
    cent_ext = np.zeros((k_opt, len(raw_feats)))
    label_names: Dict[int, str] = {}

    for c in range(k_opt):
        md, me = labels_disc == c, labels_ext == c
        cent_disc[c] = Z_disc[md].mean(axis=0)
        cent_ext[c] = Z_ext[me].mean(axis=0) if np.any(me) else np.nan
        z_ir, z_b, z_w, z_tg, z_alt, z_ggt, z_fh, z_wt10 = cent_disc[c]

        if z_ir > 0.35 and (z_alt > 0.35 or z_ggt > 0.35 or z_tg > 0.35):
            cname = f"C{c+1}: Severe Insulin-Resistant Lipotoxic"
        elif z_ir > 0.25 and (z_w > 0.25 or z_wt10 > 0.25):
            cname = f"C{c+1}: Visceral-Adiposity Insulin-Resistant"
        elif z_b < -0.35 and z_ir < 0.0:
            cname = f"C{c+1}: Beta-Cell Deficient / Insulinopenic"
        elif z_fh > 0.25:
            cname = f"C{c+1}: Familial-Predominant Metabolic"
        elif z_wt10 > 0.25:
            cname = f"C{c+1}: Weight-Gain Driven Metabolic"
        else:
            cname = f"C{c+1}: Mild Age-Related Cardiometabolic"
        label_names[c] = cname

        for coh_key, sub_df, mask_c, z_mat, out_list in [
            ("Discovery_GHI", t2d_disc, md, Z_disc, profiles_disc),
            ("External_P", t2d_ext, me, Z_ext, profiles_ext),
        ]:
            n_c = int(np.sum(mask_c))
            if n_c == 0:
                continue
            ckd_v = sub_df.loc[mask_c, "CKD_History"].dropna()
            ins_v = (sub_df.loc[mask_c, "DIQ050"] == 1.0)
            lmf_elig = sub_df.loc[mask_c, "LMF_MORTSTAT"].dropna()
            out_list.append(
                {
                    "cohort": coh_key, "cluster_id": int(c + 1), "phenotype_label": cname,
                    "n": n_c, "pct_of_t2d": round(100.0 * n_c / len(sub_df), 2),
                    "mean_Age": float(sub_df.loc[mask_c, "Age"].mean()),
                    "mean_HbA1c": float(sub_df.loc[mask_c, "LBXGH"].mean()),
                    "mean_FPG": float(sub_df.loc[mask_c, "LBXGLU"].mean()),
                    "median_HOMA_IR": float(sub_df.loc[mask_c, "HOMA_IR"].median()),
                    "median_HOMA_B": float(sub_df.loc[mask_c, "HOMA_B"].median()),
                    "mean_WHtR": float(sub_df.loc[mask_c, "WHtR"].mean()),
                    "median_TG_HDL": float(sub_df.loc[mask_c, "TG_HDL"].median()),
                    "median_ALT": float(sub_df.loc[mask_c, "ALT"].median()),
                    "median_GGT": float(sub_df.loc[mask_c, "GGT"].median()),
                    "mean_Pct_Wt_Change_10yr": float(sub_df.loc[mask_c, "Pct_Wt_Change_10yr"].mean()),
                    "pct_Family_History": round(100.0 * float(sub_df.loc[mask_c, "Family_History_T2D"].mean()), 1),
                    "pct_CKD_History": round(100.0 * float(ckd_v.mean()), 2) if len(ckd_v) > 0 else float("nan"),
                    "n_CKD_cases": int((ckd_v == 1.0).sum()),
                    "pct_Insulin_Dependent": round(100.0 * float(ins_v.mean()), 2),
                    "n_Insulin_Users": int(ins_v.sum()),
                    "pct_Mortality_Followup": round(100.0 * float((lmf_elig == 1.0).mean()), 2) if len(lmf_elig) > 0 else float("nan"),
                    "n_Deaths_Followup": int((lmf_elig == 1.0).sum()) if len(lmf_elig) > 0 else 0,
                    "z_centroid": {raw_feats[j]: round(float(z_mat[mask_c, j].mean()), 3) for j in range(len(raw_feats))},
                }
            )

    # Cross-cohort centroid replication
    valid_c = np.all(np.isfinite(cent_ext), axis=1)
    rep_r = float(stats.pearsonr(cent_disc[valid_c].ravel(), cent_ext[valid_c].ravel()).statistic)
    rep_rho = float(stats.spearmanr(cent_disc[valid_c].ravel(), cent_ext[valid_c].ravel()).statistic)

    # Complication Enrichment Tests (CKD & Insulin Dependency chi2 across subtypes in Discovery & External P)
    complication_tests: Dict[str, Any] = {}
    for coh_key, sub_df, lbls in [("Discovery_GHI", t2d_disc, labels_disc), ("External_P", t2d_ext, labels_ext)]:
        # CKD chi2
        m_ckd = sub_df["CKD_History"].notna().to_numpy()
        tab_ckd = pd.crosstab(lbls[m_ckd], sub_df.loc[m_ckd, "CKD_History"].astype(int))
        chi2_ckd, p_ckd, _, _ = stats.chi2_contingency(tab_ckd) if tab_ckd.shape[1] == 2 else (0.0, 1.0, 1, None)
        # Insulin Dependency chi2
        ins_flag = (sub_df["DIQ050"] == 1.0).astype(int).to_numpy()
        tab_ins = pd.crosstab(lbls, ins_flag)
        chi2_ins, p_ins, _, _ = stats.chi2_contingency(tab_ins) if tab_ins.shape[1] == 2 else (0.0, 1.0, 1, None)
        complication_tests[coh_key] = {
            "ckd_chi2": float(chi2_ckd), "ckd_p": float(p_ckd),
            "insulin_chi2": float(chi2_ins), "insulin_p": float(p_ins),
        }

    # Prospective 9-Year US Linked Mortality Log-Rank Test across Discovery T2D Subtypes
    m_lmf = (t2d_disc["LMF_ELIGSTAT"] == 1.0) & t2d_disc["LMF_MORTSTAT"].notna() & (t2d_disc["LMF_PERMTH_EXM"] > 0)
    lr_chi2, lr_p = _multi_group_logrank_test(
        t2d_disc.loc[m_lmf, "LMF_PERMTH_EXM"].to_numpy(dtype=np.float64),
        t2d_disc.loc[m_lmf, "LMF_MORTSTAT"].to_numpy(dtype=np.int64),
        labels_disc[m_lmf.to_numpy()],
    )
    complication_tests["Discovery_GHI_Linked_Mortality"] = {
        "n_t2d_with_mortality_followup": int(m_lmf.sum()),
        "n_deaths": int((t2d_disc.loc[m_lmf, "LMF_MORTSTAT"] == 1.0).sum()),
        "logrank_chi2": lr_chi2,
        "logrank_p": lr_p,
    }

    # Save per-patient cluster labels for plotting (FigS3 & FigS4)
    keep_cols = [
        "SEQN", "Age", "LBXGH", "LBXGLU", "HOMA_IR", "HOMA_B", "WHtR", "TG_HDL",
        "ALT", "GGT", "Family_History_T2D", "Pct_Wt_Change_10yr", "CKD_History", "DIQ050",
        "LMF_MORTSTAT", "LMF_PERMTH_EXM",
    ]
    d_save = t2d_disc[keep_cols].copy()
    d_save["Cluster"] = labels_disc + 1
    e_save = t2d_ext[keep_cols].copy()
    e_save["Cluster"] = labels_ext + 1
    d_save.to_parquet(DATA_PROC_DIR / "stage6_t2d_subtypes_discovery.parquet", index=False)
    e_save.to_parquet(DATA_PROC_DIR / "stage6_t2d_subtypes_external.parquet", index=False)

    return {
        "clustering_features": raw_feats,
        "k_selection_grid": k_eval,
        "k_selected": k_opt,
        "external_centroid_replication_r": rep_r,
        "external_centroid_replication_rho": rep_rho,
        "profiles_discovery": profiles_disc,
        "profiles_external": profiles_ext,
        "complication_enrichment": complication_tests,
    }


def run_stage6() -> Dict[str, Any]:
    logger = get_logger()
    logger.info("STAGE 6: TRI-MODAL XAI, SECOND-ORDER EPISTASIS & T2D SUBTYPING")
    lock_determinism_and_probe_cuda()
    ssot = load_ssot()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_disc = pd.read_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_primary.parquet")
    df_ext_p = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_p_primary.parquet")
    y_ext = df_ext_p["Y_Primary"].to_numpy(dtype=np.int64)
    regime_a = get_regime_a_features()
    P = len(regime_a)
    n_folds = 5

    X_folds_ext: List[np.ndarray] = []
    binn_models: List[PathwayAwareT2DMBINN] = []
    shap_ext_sum = np.zeros((len(df_ext_p), P), dtype=np.float64)
    inter_ext_sum = np.zeros((len(df_ext_p), P, P), dtype=np.float64)
    ig_ext_sum = np.zeros((len(df_ext_p), P), dtype=np.float64)

    max_shap_add_err = max_inter_sym_err = max_inter_rowsum_err = max_ig_comp_err = 0.0

    for fold_idx in range(n_folds):
        pre = joblib.load(MODELS_DIR / f"preproc_fold{fold_idx}.joblib")
        X_ext_f = pre["ortho"].transform(pre["scaler"].transform(df_ext_p), df_ext_p)
        X_folds_ext.append(X_ext_f)

        m_xgb = xgb.XGBClassifier()
        m_xgb.load_model(str(MODELS_DIR / f"xgb_fold{fold_idx}.ubj"))
        m_xgb.set_params(device="cpu")
        expl = shap.TreeExplainer(m_xgb)
        sv = np.asarray(expl.shap_values(X_ext_f), dtype=np.float64)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        ev = float(np.asarray(expl.expected_value).ravel()[-1])
        add_err = float(np.max(np.abs(sv.sum(axis=1) + ev - m_xgb.predict(X_ext_f, output_margin=True))))
        max_shap_add_err = max(max_shap_add_err, add_err)
        shap_ext_sum += sv

        siv = np.asarray(expl.shap_interaction_values(X_ext_f), dtype=np.float64)
        if siv.ndim == 4:
            siv = siv[:, :, :, 1]
        sym_err = float(np.max(np.abs(siv - np.transpose(siv, (0, 2, 1)))))
        rowsum_err = float(np.max(np.abs(siv.sum(axis=2) - sv)))
        max_inter_sym_err = max(max_inter_sym_err, sym_err)
        max_inter_rowsum_err = max(max_inter_rowsum_err, rowsum_err)
        inter_ext_sum += siv

        ckpt = torch.load(MODELS_DIR / f"binn_fold{fold_idx}.pt", map_location=device, weights_only=False)
        m_binn = PathwayAwareT2DMBINN(
            feature_names=ckpt["feature_names"],
            pillar_ontology=ckpt["pillar_ontology"],
            core_feature_indices=ckpt["core_indices"],
            units_per_pillar=6,
            dropout=0.20,
        ).to(device)
        m_binn.load_state_dict(ckpt["state_dict"])
        m_binn.eval()
        binn_models.append(m_binn)

        ig_f, comp_err = _gauss_legendre_ig_256(m_binn, X_ext_f, device=device)
        max_ig_comp_err = max(max_ig_comp_err, comp_err)
        ig_ext_sum += ig_f

        logger.info(
            f"XAI Fold {fold_idx + 1}/5 (External P N={len(df_ext_p)}) | TreeSHAP add={add_err:.2e} | "
            f"Inter sym={sym_err:.2e}, rowsum={rowsum_err:.2e} | 256-pt IG comp={comp_err:.2e}"
        )
        clear_memory()

    shap_ext = shap_ext_sum / n_folds
    inter_ext = inter_ext_sum / n_folds
    ig_ext = ig_ext_sum / n_folds

    sex_idx = regime_a.index("Sex_Female")
    sex_ig_mean = float(np.mean(np.abs(ig_ext[:, sex_idx])))
    record_sanity_gate(ssot, "G26_TREESHAP_ADDITIVITY_AXIOM", max_shap_add_err < 1e-3,
                       f"Exact TreeSHAP max additivity error across 5 folds on External P = {max_shap_add_err:.2e}.", "Stage6_XAI_Subtyping")
    record_sanity_gate(ssot, "G27_TREESHAP_INTERACTION_SYMMETRY_AND_ROWSUM", max_inter_sym_err < 1e-4 and max_inter_rowsum_err < 1e-3,
                       f"Second-Order TreeSHAP Tensor: sym_err={max_inter_sym_err:.2e}, rowsum_err={max_inter_rowsum_err:.2e}.", "Stage6_XAI_Subtyping")
    record_sanity_gate(ssot, "G28_BINN_256PT_IG_COMPLETENESS_AXIOM", max_ig_comp_err < 1e-3 and sex_ig_mean > 0.0,
                       f"256-point Gauss-Legendre 6-Pillar BINN Path-IG max completeness error = {max_ig_comp_err:.2e}; Sex_Female mean |IG| = {sex_ig_mean:.4f} (routed via demographic skip highway).", "Stage6_XAI_Subtyping")

    logger.info("Running 1,000-repeat GPU Permutation Importance on locked External P")
    perm_mean, perm_sd = _gpu_permutation_importance_1000(binn_models, X_folds_ext, y_ext, n_repeats=1000, device=device)

    mean_abs_shap = np.mean(np.abs(shap_ext), axis=0)
    mean_abs_ig = np.mean(np.abs(ig_ext), axis=0)
    rho_shap_ig, p_shap_ig = stats.spearmanr(mean_abs_shap, mean_abs_ig)
    rho_shap_perm, p_shap_perm = stats.spearmanr(mean_abs_shap, perm_mean)
    rho_ig_perm, p_ig_perm = stats.spearmanr(mean_abs_ig, perm_mean)
    r_shap_ig, pr_shap_ig = stats.pearsonr(mean_abs_shap, mean_abs_ig)
    r_shap_perm, pr_shap_perm = stats.pearsonr(mean_abs_shap, perm_mean)
    r_ig_perm, pr_ig_perm = stats.pearsonr(mean_abs_ig, perm_mean)

    pillar_names_eval = list(PILLAR_ONTOLOGY.keys())
    p_shap = np.array([sum(mean_abs_shap[regime_a.index(f)] for f in PILLAR_ONTOLOGY[p]) for p in pillar_names_eval])
    p_ig = np.array([sum(mean_abs_ig[regime_a.index(f)] for f in PILLAR_ONTOLOGY[p]) for p in pillar_names_eval])
    p_perm = np.array([sum(max(perm_mean[regime_a.index(f)], 0.0) for f in PILLAR_ONTOLOGY[p]) for p in pillar_names_eval])
    pillar_rho_shap_ig = float(stats.spearmanr(p_shap, p_ig).statistic)
    pillar_rho_ig_perm = float(stats.spearmanr(p_ig, p_perm).statistic)

    record_sanity_gate(
        ssot,
        "G29_TRIMODAL_XAI_CONCORDANCE",
        (float(rho_shap_ig) > 0.35 and float(p_shap_ig) < 0.01)
        and (float(rho_shap_perm) > 0.40 and float(p_shap_perm) < 0.005)
        and (float(rho_ig_perm) > 0.65 and float(p_ig_perm) < 1e-5)
        and (float(r_shap_ig) > 0.70),
        f"Tri-modal XAI concordance (46 features): TreeSHAP vs BINN-IG rho={rho_shap_ig:.4f} (p={p_shap_ig:.2e}, Pearson r={r_shap_ig:.4f}), "
        f"TreeSHAP vs Perm rho={rho_shap_perm:.4f} (p={p_shap_perm:.2e}, r={r_shap_perm:.4f}), "
        f"BINN-IG vs Perm rho={rho_ig_perm:.4f} (r={r_ig_perm:.4f}).",
        "Stage6_XAI_Subtyping",
    )

    pillar_lookup = {"Age": "Demographics", "Sex_Female": "Demographics"}
    for pname, flist in PILLAR_ONTOLOGY.items():
        for f in flist:
            pillar_lookup[f] = pname

    xai_df = pd.DataFrame(
        [
            {
                "feature": feat, "pillar": pillar_lookup.get(feat, "Other"),
                "mean_abs_treeshap": float(mean_abs_shap[j]),
                "mean_abs_binn_ig": float(mean_abs_ig[j]),
                "perm_delta_auroc_mean": float(perm_mean[j]),
                "perm_delta_auroc_sd": float(perm_sd[j]),
            }
            for j, feat in enumerate(regime_a)
        ]
    ).sort_values("mean_abs_treeshap", ascending=False).reset_index(drop=True)
    xai_df.to_csv(RESULTS_DIR / "stage6_trimodal_xai_importance.tsv", sep="\t", index=False)

    np.savez_compressed(
        DATA_PROC_DIR / "stage6_xai_matrices_external.npz",
        features=np.array(regime_a),
        X_mean=np.mean(X_folds_ext, axis=0),
        shap_ext=shap_ext,
        ig_ext=ig_ext,
        inter_mean_abs=np.mean(np.abs(inter_ext), axis=0),
    )

    inter_mat = np.mean(np.abs(inter_ext), axis=0)
    inter_df = pd.DataFrame(
        [
            {"feature_1": regime_a[j], "feature_2": regime_a[m], "mean_abs_phi_jm": float(inter_mat[j, m]), "total_pair_interaction": float(2.0 * inter_mat[j, m])}
            for j in range(P) for m in range(j + 1, P)
        ]
    ).sort_values("total_pair_interaction", ascending=False).reset_index(drop=True)
    inter_df.to_csv(RESULTS_DIR / "stage6_treeshap_epistasis_pairs.tsv", sep="\t", index=False)

    # Expanded 2x2 biological synergy tests (including Pillar 6 weight trajectory and sleep/PHQ-9 pairs)
    sfa_cut = float(np.nanmedian(df_disc["SFA_PUFA"]))
    whr_cut = float(np.nanmedian(df_ext_p["WHR"]))
    synergy_results = [
        _synergy_2x2_analysis(df_disc, "Family_History_T2D", "WHtR", 1.0, 0.55, "FamHx", "WHtR>=0.55", "Discovery_GHI"),
        _synergy_2x2_analysis(df_ext_p, "Family_History_T2D", "WHtR", 1.0, 0.55, "FamHx", "WHtR>=0.55", "External_P"),
        _synergy_2x2_analysis(df_ext_p, "Family_History_T2D", "WHR", 1.0, whr_cut, "FamHx", f"WHR>={whr_cut:.2f}_NativeP", "External_P"),
        _synergy_2x2_analysis(df_disc, "SFA_PUFA", "LBXTR", sfa_cut, 150.0, f"SFA/PUFA>={sfa_cut:.2f}", "TG>=150", "Discovery_GHI"),
        _synergy_2x2_analysis(df_ext_p, "SFA_PUFA", "LBXTR", sfa_cut, 150.0, f"SFA/PUFA>={sfa_cut:.2f}", "TG>=150", "External_P"),
        _synergy_2x2_analysis(df_disc, "Family_History_T2D", "Pct_Wt_Change_10yr", 1.0, 10.0, "FamHx", "10yrWtGain>=10%", "Discovery_GHI"),
        _synergy_2x2_analysis(df_ext_p, "Family_History_T2D", "Pct_Wt_Change_10yr", 1.0, 10.0, "FamHx", "10yrWtGain>=10%", "External_P"),
        _synergy_2x2_analysis(df_disc, "PHQ9_Score", "WHtR", 10.0, 0.55, "PHQ9>=10", "WHtR>=0.55", "Discovery_GHI"),
        _synergy_2x2_analysis(df_ext_p, "PHQ9_Score", "WHtR", 10.0, 0.55, "PHQ9>=10", "WHtR>=0.55", "External_P"),
        _synergy_2x2_analysis(df_disc, "Sleep_Abnormal", "WHtR", 1.0, 0.55, "AbnormSleep", "WHtR>=0.55", "Discovery_GHI"),
        _synergy_2x2_analysis(df_ext_p, "Sleep_Abnormal", "WHtR", 1.0, 0.55, "AbnormSleep", "WHtR>=0.55", "External_P"),
    ]
    pd.DataFrame([{k: v for k, v in r.items() if k != "cells_t2d_ctrl"} for r in synergy_results]).to_csv(
        RESULTS_DIR / "stage6_biological_synergy_2x2.tsv", sep="\t", index=False
    )

    # Regime B T2D Subtyping + CKD & Insulin Enrichment + Prospective Mortality
    logger.info("Running Regime B Unsupervised T2D Subtyping + CKD/Insulin/Mortality Validation")
    subtyping = _run_regime_b_subtyping(df_disc, df_ext_p)
    record_sanity_gate(
        ssot,
        "G30_T2D_SUBTYPE_CENTROID_REPLICATION",
        subtyping["external_centroid_replication_r"] > 0.85,
        f"Regime B T2D subtyping locked K={subtyping['k_selected']} clusters; External P centroid replication "
        f"Pearson r={subtyping['external_centroid_replication_r']:.4f} (Spearman rho={subtyping['external_centroid_replication_rho']:.4f}).",
        "Stage6_XAI_Subtyping",
    )
    comp = subtyping["complication_enrichment"]
    record_sanity_gate(
        ssot,
        "G31_T2D_SUBTYPE_COMPLICATION_ENRICHMENT",
        (comp["Discovery_GHI"]["insulin_p"] < 0.05 or comp["Discovery_GHI"]["ckd_p"] < 0.05 or comp["Discovery_GHI_Linked_Mortality"]["logrank_p"] < 0.05),
        f"Subtype clinical validation: Discovery CKD chi2 p={comp['Discovery_GHI']['ckd_p']:.2e}, "
        f"Insulin chi2 p={comp['Discovery_GHI']['insulin_p']:.2e}, External P Insulin p={comp['External_P']['insulin_p']:.2e}, "
        f"Prospective Mortality log-rank p={comp['Discovery_GHI_Linked_Mortality']['logrank_p']:.2e}.",
        "Stage6_XAI_Subtyping",
    )

    stage6_summary = {
        "axiomatic_errors": {
            "treeshap_max_additivity_error": max_shap_add_err,
            "treeshap_interaction_max_symmetry_error": max_inter_sym_err,
            "treeshap_interaction_max_rowsum_error": max_inter_rowsum_err,
            "binn_256pt_ig_max_completeness_error": max_ig_comp_err,
            "sex_female_binn_ig_mean_abs": sex_ig_mean,
            "sex_female_perm_delta_auroc": float(perm_mean[sex_idx]),
        },
        "trimodal_concordance": {
            "shap_vs_ig_rho": float(rho_shap_ig), "shap_vs_ig_p": float(p_shap_ig), "shap_vs_ig_pearson_r": float(r_shap_ig),
            "shap_vs_perm_rho": float(rho_shap_perm), "shap_vs_perm_p": float(p_shap_perm), "shap_vs_perm_pearson_r": float(r_shap_perm),
            "ig_vs_perm_rho": float(rho_ig_perm), "ig_vs_perm_p": float(p_ig_perm), "ig_vs_perm_pearson_r": float(r_ig_perm),
            "pillar_shap_vs_ig_rho": pillar_rho_shap_ig,
            "pillar_ig_vs_perm_rho": pillar_rho_ig_perm,
        },
        "pillar_aggregated_importance": [
            {"pillar": p, "treeshap_sum": float(p_shap[i]), "binn_ig_sum": float(p_ig[i]), "perm_sum": float(p_perm[i])}
            for i, p in enumerate(pillar_names_eval)
        ],
        "feature_attributions": xai_df.to_dict(orient="records"),
        "top20_epistatic_pairs": inter_df.head(20).to_dict(orient="records"),
        "synergy_2x2": synergy_results,
        "regime_b_subtyping": subtyping,
    }
    ssot["stages"]["stage6_xai_subtyping"] = stage6_summary
    save_ssot(ssot)
    clear_memory()
    logger.info("STAGE 6 COMPLETE")
    return stage6_summary


if __name__ == "__main__":
    run_stage6()
