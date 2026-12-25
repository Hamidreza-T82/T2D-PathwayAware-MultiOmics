"""Stage 3: 5,000-Iteration CUDA-Accelerated Randomized ElasticNet Stability Selection
and 1-SE Rule Core Parsimonious Multi-Pillar Signature Selection (K*_1SE).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import (
    DATA_PROC_DIR,
    GLOBAL_SEED,
    NUISANCE_CONFOUNDERS,
    PILLAR_ONTOLOGY,
    RESULTS_DIR,
    clear_memory,
    get_logger,
    load_ssot,
    lock_determinism_and_probe_cuda,
    record_sanity_gate,
    save_ssot,
)
from src.stage1_nhanes import SigmaAlgebraScaler, get_regime_a_features
from src.stage2_stats_ortho import GramConfounderOrthogonalizer


def _batched_proximal_elasticnet_gpu(
    X_full: torch.Tensor,
    y_full: torch.Tensor,
    sample_indices: np.ndarray,
    weakening_weights: np.ndarray,
    l1_lambda: float = 0.015,
    l2_lambda: float = 0.015,
    n_iters: int = 260,
    device: torch.device = torch.device("cuda"),
) -> np.ndarray:
    """FISTA (accelerated proximal gradient) for batched randomized ElasticNet logistic regression.

    Solves for B subsamples simultaneously on GPU:
        min_{w, b}  (1/n_s) sum_i log(1 + exp(-y_signed * (x_i^T w + b)))
                    + 0.5 * l2_lambda * ||w||_2^2 + sum_j (l1_lambda / weight_{b,j}) |w_j|
    """
    B, n_s = sample_indices.shape
    P = X_full.shape[1]

    idx_t = torch.as_tensor(sample_indices, dtype=torch.long, device=device)  # (B, n_s)
    X_b = X_full[idx_t]  # (B, n_s, P)
    y_b = y_full[idx_t]  # (B, n_s) in {0, 1}

    # Class-balanced sample weights inside each subsample
    pos_frac = y_b.mean(dim=1, keepdim=True).clamp(min=0.05, max=0.95)
    sw = torch.where(y_b > 0.5, 0.5 / pos_frac, 0.5 / (1.0 - pos_frac))  # (B, n_s)
    sw = sw / sw.mean(dim=1, keepdim=True)

    # Estimate Lipschitz constant L <= 0.25 * max_eig(X^T diag(sw) X / n_s) + l2_lambda
    # Use Frobenius upper bound scaled safely for fast guaranteed FISTA convergence
    x_norm2 = (X_b * X_b * sw.unsqueeze(-1)).sum(dim=(1, 2)) / n_s  # (B,)
    L = (0.25 * x_norm2 + l2_lambda).clamp(min=1.0).view(B, 1)      # (B, 1)
    step = 1.0 / L                                                  # (B, 1)

    thresh = (l1_lambda / torch.as_tensor(weakening_weights, dtype=torch.float32, device=device)) * step  # (B, P)

    w = torch.zeros((B, P), dtype=torch.float32, device=device)
    b = torch.zeros((B, 1), dtype=torch.float32, device=device)
    w_y = w.clone()
    b_y = b.clone()
    t_k = 1.0

    for _ in range(n_iters):
        logits = torch.bmm(X_b, w_y.unsqueeze(-1)).squeeze(-1) + b_y  # (B, n_s)
        probs = torch.sigmoid(logits)
        err = (probs - y_b) * sw / n_s  # (B, n_s)

        grad_w = torch.bmm(err.unsqueeze(1), X_b).squeeze(1) + l2_lambda * w_y  # (B, P)
        grad_b = err.sum(dim=1, keepdim=True)                                   # (B, 1)

        w_next_raw = w_y - step * grad_w
        # Soft-thresholding proximal operator for weighted L1
        w_next = torch.sign(w_next_raw) * torch.clamp(torch.abs(w_next_raw) - thresh, min=0.0)
        b_next = b_y - step * grad_b

        t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_k * t_k) ** 0.5)
        mom = (t_k - 1.0) / t_next
        w_y = w_next + mom * (w_next - w)
        b_y = b_next + mom * (b_next - b)
        w, b, t_k = w_next, b_next, t_next

    return w.detach().cpu().numpy()


def _count_pillars(features: List[str]) -> int:
    feat_set = set(features)
    return sum(1 for plist in PILLAR_ONTOLOGY.values() if any(f in feat_set for f in plist))


def _feature_to_pillar(feat: str) -> str:
    if feat in ("Age", "Sex_Female"):
        return "Demographics"
    for p, flist in PILLAR_ONTOLOGY.items():
        if feat in flist:
            return p
    return "Other"


def run_stage3() -> Dict[str, Any]:
    logger = get_logger()
    logger.info("STAGE 3: 5,000-ITER CUDA STABILITY SELECTION & 1-SE RULE")
    cuda_info = lock_determinism_and_probe_cuda()
    ssot = load_ssot()
    ssot["metadata"]["hardware"] = cuda_info

    df_disc = pd.read_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_primary.parquet")
    regime_a = get_regime_a_features()
    y_disc = df_disc["Y_Primary"].to_numpy(dtype=np.int64)
    strat_key = df_disc["Cycle_Code"].astype(str) + "_" + df_disc["Y_Primary"].astype(int).astype(str)
    n_disc = len(df_disc)
    P = len(regime_a)

    # Fit SigmaAlgebraScaler and GramConfounderOrthogonalizer strictly on Discovery
    scaler = SigmaAlgebraScaler(regime_a).fit(df_disc, df_disc["SEQN"].to_numpy())
    X_scaled = scaler.transform(df_disc)
    ortho = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(X_scaled, df_disc, y_disc)
    X_ortho = ortho.transform(X_scaled, df_disc)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_t = torch.as_tensor(X_ortho, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_disc, dtype=torch.float32, device=device)

    # 1. Stratified 75% Subsample Schedule (B = 5,000)
    B_TOTAL = 5000
    BATCH_SIZE = 250
    rng = np.random.default_rng(GLOBAL_SEED)
    idx_pos = np.where(y_disc == 1)[0]
    idx_neg = np.where(y_disc == 0)[0]
    n_pos_sub = int(round(0.75 * len(idx_pos)))
    n_neg_sub = int(round(0.75 * len(idx_neg)))

    # 1a. CPU-GPU Parity Verification on first 10 subsamples (unweighted w=1.0)
    parity_idx = np.zeros((10, n_pos_sub + n_neg_sub), dtype=np.int64)
    for b in range(10):
        p_s = rng.choice(idx_pos, size=n_pos_sub, replace=False)
        n_s = rng.choice(idx_neg, size=n_neg_sub, replace=False)
        parity_idx[b] = np.concatenate([p_s, n_s])
    ones_w = np.ones((10, P), dtype=np.float32)

    w_gpu = _batched_proximal_elasticnet_gpu(
        X_t, y_t, parity_idx, ones_w, l1_lambda=0.015, l2_lambda=0.015, n_iters=300, device=device
    )
    w_cpu = _batched_proximal_elasticnet_gpu(
        X_t.cpu(), y_t.cpu(), parity_idx, ones_w, l1_lambda=0.015, l2_lambda=0.015, n_iters=300, device=torch.device("cpu")
    )
    parity_max_diff = float(np.max(np.abs(w_gpu - w_cpu)))
    record_sanity_gate(
        ssot,
        "G10_CUDA_CPU_ELASTICNET_PARITY",
        parity_max_diff < 1e-4,
        f"GPU vs CPU batched proximal ElasticNet max |diff| across 10 subsamples = {parity_max_diff:.2e} on {device}.",
        "Stage3_Stability",
    )

    # 1b. Execute B = 5,000 randomized ElasticNet stability selection on CUDA/CPU
    t0 = time.perf_counter()
    rng_stab = np.random.default_rng(GLOBAL_SEED + 303)
    coef_all = np.zeros((B_TOTAL, P), dtype=np.float32)

    for start in range(0, B_TOTAL, BATCH_SIZE):
        end = min(start + BATCH_SIZE, B_TOTAL)
        bs = end - start
        batch_idx = np.empty((bs, n_pos_sub + n_neg_sub), dtype=np.int64)
        for i in range(bs):
            p_s = rng_stab.choice(idx_pos, size=n_pos_sub, replace=False)
            n_s = rng_stab.choice(idx_neg, size=n_neg_sub, replace=False)
            batch_idx[i] = np.concatenate([p_s, n_s])
        # Meinshausen-Buhlmann randomized feature weakening weights w_j^(b) ~ Uniform(0.55, 1.0)
        weak_w = rng_stab.uniform(0.55, 1.0, size=(bs, P)).astype(np.float32)
        coef_all[start:end] = _batched_proximal_elasticnet_gpu(
            X_t, y_t, batch_idx, weak_w, l1_lambda=0.015, l2_lambda=0.015, n_iters=260, device=device
        )

    dt_stab = time.perf_counter() - t0
    sel_prob = np.mean(np.abs(coef_all) > 1e-4, axis=0)
    mean_beta = np.mean(coef_all, axis=0)
    sd_beta = np.std(coef_all, axis=0, ddof=1)
    sign_stab = np.maximum(np.mean(coef_all > 1e-4, axis=0), np.mean(coef_all < -1e-4, axis=0))

    stab_rows = []
    for j, feat in enumerate(regime_a):
        stab_rows.append(
            {
                "feature": feat,
                "pillar": _feature_to_pillar(feat),
                "selection_prob": float(sel_prob[j]),
                "mean_beta": float(mean_beta[j]),
                "sd_beta": float(sd_beta[j]),
                "sign_stability": float(sign_stab[j]),
            }
        )
    stab_df = pd.DataFrame(stab_rows).sort_values(
        ["selection_prob", "sign_stability"], ascending=[False, False]
    ).reset_index(drop=True)
    stab_df["rank"] = np.arange(1, len(stab_df) + 1)

    logger.info(
        f"5,000-iter CUDA Stability Selection completed in {dt_stab:.2f}s | "
        f"Features with Pi>=0.80: {int((stab_df['selection_prob'] >= 0.80).sum())}, "
        f"Pi>=0.60: {int((stab_df['selection_prob'] >= 0.60).sum())}"
    )

    # 2. 1-SE rule inner 5-fold cycle-by-outcome stratified CV curve (fold-isolated scaling)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
    ranked_features = stab_df["feature"].tolist()

    # Precompute fold-isolated scaled+orthogonalized matrices once for speed & exact fairness
    fold_cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in skf.split(df_disc, strat_key):
        assert len(set(tr_idx).intersection(set(va_idx))) == 0
        df_tr, df_va = df_disc.iloc[tr_idx], df_disc.iloc[va_idx]
        y_tr, y_va = y_disc[tr_idx], y_disc[va_idx]
        sc_f = SigmaAlgebraScaler(ranked_features).fit(df_tr, df_tr["SEQN"].to_numpy())
        X_tr_s = sc_f.transform(df_tr)
        X_va_s = sc_f.transform(df_va)
        or_f = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(X_tr_s, df_tr, y_tr)
        fold_cache.append((or_f.transform(X_tr_s, df_tr), y_tr, or_f.transform(X_va_s, df_va), y_va))

    cv_curve: List[Dict[str, Any]] = []
    for K in range(4, P + 1):
        sub_feats = ranked_features[:K]
        n_pillars = _count_pillars(sub_feats)
        fold_aucs = []
        for X_tr_f, y_tr_f, X_va_f, y_va_f in fold_cache:
            clf = LogisticRegression(C=0.5, max_iter=1000, random_state=GLOBAL_SEED)
            clf.fit(X_tr_f[:, :K], y_tr_f)
            probs = clf.predict_proba(X_va_f[:, :K])[:, 1]
            fold_aucs.append(float(roc_auc_score(y_va_f, probs)))
        mean_auc = float(np.mean(fold_aucs))
        se_auc = float(np.std(fold_aucs, ddof=1) / np.sqrt(len(fold_aucs)))
        cv_curve.append(
            {
                "K": K,
                "mean_auroc": mean_auc,
                "se_auroc": se_auc,
                "n_pillars_covered": n_pillars,
                "added_feature": ranked_features[K - 1],
                "added_feature_pi": float(stab_df.loc[K - 1, "selection_prob"]),
            }
        )

    cv_df = pd.DataFrame(cv_curve)
    best_row = cv_df.loc[cv_df["mean_auroc"].idxmax()]
    k_max = int(best_row["K"])
    auroc_max = float(best_row["mean_auroc"])
    se_max = float(best_row["se_auroc"])
    one_se_threshold = auroc_max - se_max

    eligible_1se = cv_df.loc[(cv_df["mean_auroc"] >= one_se_threshold) & (cv_df["n_pillars_covered"] >= 5)]
    if len(eligible_1se) == 0:
        eligible_1se = cv_df.loc[(cv_df["mean_auroc"] >= one_se_threshold) & (cv_df["n_pillars_covered"] >= 4)]
    if len(eligible_1se) == 0:
        eligible_1se = cv_df.loc[cv_df["n_pillars_covered"] >= 5]
    k_star_row = eligible_1se.iloc[0]
    k_star = int(k_star_row["K"])
    core_signature = ranked_features[:k_star]

    # Mark core selection & compute VIF within core signature
    stab_df["in_core_1se"] = stab_df["feature"].isin(core_signature)
    X_core = X_scaled[:, [regime_a.index(f) for f in core_signature]]
    X_core_aug = np.column_stack([np.ones(len(X_core)), X_core])
    core_vifs = {
        feat: float(variance_inflation_factor(X_core_aug, j + 1))
        for j, feat in enumerate(core_signature)
    }
    stab_df["core_vif"] = stab_df["feature"].map(core_vifs)

    n_pillars_total = len(PILLAR_ONTOLOGY)
    record_sanity_gate(
        ssot,
        "G11_STABILITY_1SE_MULTIPILLAR_LOCK",
        (k_star >= 5) and (_count_pillars(core_signature) >= 5) and (float(k_star_row["mean_auroc"]) >= one_se_threshold - 1e-9),
        f"Locked K*_1SE={k_star} covering {_count_pillars(core_signature)}/{n_pillars_total} pillars | "
        f"CV AUROC(K*)={k_star_row['mean_auroc']:.4f} vs max(K={k_max})={auroc_max:.4f} (1-SE floor={one_se_threshold:.4f}).",
        "Stage3_Stability",
    )

    stab_df.to_csv(RESULTS_DIR / "stage3_stability_selection.tsv", sep="\t", index=False)
    cv_df.to_csv(RESULTS_DIR / "stage3_1se_cv_curve.tsv", sep="\t", index=False)

    stage3_summary = {
        "n_iterations": B_TOTAL,
        "subsample_fraction": 0.75,
        "weakening_range": [0.55, 1.0],
        "elapsed_sec": round(dt_stab, 2),
        "device": str(device),
        "cuda_cpu_parity_max_diff": parity_max_diff,
        "k_max": k_max,
        "auroc_max_cv": auroc_max,
        "se_max_cv": se_max,
        "one_se_threshold": one_se_threshold,
        "k_star_1se": k_star,
        "auroc_k_star_cv": float(k_star_row["mean_auroc"]),
        "pillars_covered_k_star": int(_count_pillars(core_signature)),
        "core_signature_features": core_signature,
        "core_vifs": core_vifs,
        "stability_table": stab_df.to_dict(orient="records"),
        "cv_curve": cv_curve,
    }
    ssot["stages"]["stage3_stability"] = stage3_summary
    save_ssot(ssot)
    clear_memory()
    logger.info(f"Core K*_1SE={k_star} signature locked: {core_signature}")
    logger.info("STAGE 3 COMPLETE")
    return stage3_summary


if __name__ == "__main__":
    run_stage3()
