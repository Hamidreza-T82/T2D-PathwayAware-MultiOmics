"""Stage 2: Signal-Preserving Gram-Matrix Confounder Orthogonalization (Omega_k),
Hybrid Frequentist-Bayesian Inference (Analytic -log10 p, Hedges' g, Cliff's delta,
Exact JZS BF10, Gunnel-Dickey 2x2 BF10, Multivariable ANCOVA, VIF), Survey-Weighted
Table 1 Descriptives, and Cross-Cohort Effect-Size Replication.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import integrate, linalg, special, stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import (
    DATA_PROC_DIR,
    NUISANCE_CONFOUNDERS,
    PILLAR_ONTOLOGY,
    RESULTS_DIR,
    get_logger,
    load_ssot,
    record_sanity_gate,
    save_ssot,
)
from src.stage1_nhanes import SigmaAlgebraScaler, get_regime_a_features


# Signal-preserving Gram-matrix confounder orthogonalizer (Omega_k)
class GramConfounderOrthogonalizer:
    """Ridge-stabilized Cholesky projection strictly fitted on training fold:
        D_aug = [1, C_train, y_train]
        [gamma_0, Gamma_C, beta_y]^T = (D_aug^T D_aug + lambda_G * I)^-1 D_aug^T X_train
        X_eval_perp = X_eval - C_eval @ Gamma_C
    Removes nuisance variance C while strictly preserving outcome signal y.
    """

    def __init__(self, confounder_cols: List[str], ridge_lambda: float = 1.0, include_outcome: bool = True):
        self.confounder_cols = list(confounder_cols)
        self.ridge_lambda = float(ridge_lambda)
        self.include_outcome = bool(include_outcome)
        self.c_scaler_: Optional[SigmaAlgebraScaler] = None
        self.gamma_c_: Optional[np.ndarray] = None
        self.beta_y_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, df_train: pd.DataFrame, y_train: Optional[np.ndarray] = None) -> "GramConfounderOrthogonalizer":
        self.c_scaler_ = SigmaAlgebraScaler(self.confounder_cols, clip_limit=5.0).fit(df_train)
        C = self.c_scaler_.transform(df_train)
        n, k = C.shape
        ones = np.ones((n, 1), dtype=np.float64)

        if self.include_outcome:
            if y_train is None:
                raise ValueError("y_train is required when include_outcome=True.")
            y_col = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
            y_centered = y_col - np.mean(y_col)
            D_aug = np.hstack([ones, C, y_centered])
        else:
            D_aug = np.hstack([ones, C])
        gram = D_aug.T @ D_aug
        reg = np.eye(gram.shape[0], dtype=np.float64) * self.ridge_lambda
        reg[0, 0] = 1e-6  # Do not shrink intercept
        gram_reg = gram + reg

        # Cholesky solve for numerical stability
        chol = linalg.cho_factor(gram_reg, lower=True)
        coef = linalg.cho_solve(chol, D_aug.T @ X_train)
        self.gamma_c_ = coef[1 : 1 + k, :]  # (k, P)
        self.beta_y_ = coef[1 + k, :] if self.include_outcome else np.zeros(X_train.shape[1], dtype=np.float64)
        return self

    def transform(self, X_eval: np.ndarray, df_eval: pd.DataFrame) -> np.ndarray:
        if self.c_scaler_ is None or self.gamma_c_ is None:
            raise RuntimeError("GramConfounderOrthogonalizer must be fitted before transform().")
        C_eval = self.c_scaler_.transform(df_eval)
        return X_eval - C_eval @ self.gamma_c_


# Statistical inference primitives (log-space evaluation)
def analytic_welch_t_test(x1: np.ndarray, x0: np.ndarray) -> Dict[str, float]:
    """Welch's two-sample t-test with exact analytic -log10(p) via scipy.stats.t.logsf."""
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    n1, n0 = len(x1), len(x0)
    m1, m0 = float(np.mean(x1)), float(np.mean(x0))
    v1, v0 = float(np.var(x1, ddof=1)), float(np.var(x0, ddof=1))
    se2 = v1 / n1 + v0 / n0
    if se2 <= 1e-18:
        return {"t_stat": 0.0, "df": float(n1 + n0 - 2), "neg_log10_p": 0.0, "p_value": 1.0, "hedges_g": 0.0}
    t_stat = (m1 - m0) / math.sqrt(se2)
    df = (se2**2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v0 / n0) ** 2) / (n0 - 1))

    # Analytic two-sided log p-value without float64 underflow
    log_p_one = float(stats.t.logsf(abs(t_stat), df))
    log_p_two = min(0.0, math.log(2.0) + log_p_one)
    neg_log10_p = max(0.0, -log_p_two / math.log(10.0))
    p_val = float(math.exp(log_p_two)) if log_p_two > -700.0 else 0.0

    # Exact Hedges' g
    nu = n1 + n0 - 2
    s_pooled = math.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / max(nu, 1))
    d = (m1 - m0) / s_pooled if s_pooled > 1e-12 else 0.0
    J = 1.0 - 3.0 / (4.0 * nu - 1.0) if nu > 1 else 1.0
    hedges_g = d * J

    return {
        "t_stat": float(t_stat),
        "df": float(df),
        "neg_log10_p": float(neg_log10_p),
        "p_value": float(p_val),
        "hedges_g": float(hedges_g),
    }


def cliffs_delta_and_mwu(x1: np.ndarray, x0: np.ndarray) -> Tuple[float, float]:
    """Mann-Whitney U and exact Cliff's delta in [-1, +1] (positive => x1 > x0)."""
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    if len(x1) == 0 or len(x0) == 0:
        return 0.0, 1.0
    res = stats.mannwhitneyu(x1, x0, alternative="two-sided")
    u_stat = float(res.statistic)
    delta = (2.0 * u_stat) / (len(x1) * len(x0)) - 1.0
    return float(delta), float(res.pvalue)


def exact_jzs_log10_bf10(t_stat: float, n1: int, n0: int, r: float = math.sqrt(2.0) / 2.0) -> float:
    """Exact Jeffreys-Zellner-Siow (Rouder et al. 2009) two-sample log10(BF10)
    computed in log-shifted space via scipy.integrate.quad (avoids overflow for large |t|).
    """
    if not np.isfinite(t_stat) or n1 < 2 or n0 < 2:
        return 0.0
    n_eff = (n1 * n0) / float(n1 + n0)
    nu = float(n1 + n0 - 2)
    t2 = float(t_stat) ** 2
    log_denom = -0.5 * (nu + 1.0) * math.log1p(t2 / nu)
    c_const = -0.5 * math.log(2.0 * math.pi) + math.log(r)

    def log_integrand(u: float) -> float:
        # u = ln(g), g = exp(u), dg = exp(u) du
        # g^(-3/2) * g = g^(-1/2) = exp(-0.5*u)
        g = math.exp(u)
        denom_t = 1.0 + n_eff * g
        return (
            -0.5 * math.log(denom_t)
            - 0.5 * (nu + 1.0) * math.log1p(t2 / (denom_t * nu))
            + c_const
            - 0.5 * u
            - (r * r) / (2.0 * g)
            - log_denom
        )

    # Locate peak on broad log-grid to shift exponent cleanly
    grid = np.linspace(-25.0, 45.0, 701)
    vals = np.array([log_integrand(float(u)) for u in grid])
    peak_idx = int(np.argmax(vals))
    l_max = float(vals[peak_idx])
    u_peak = float(grid[peak_idx])

    lo = max(-35.0, u_peak - 20.0)
    hi = min(60.0, u_peak + 25.0)
    integral, _ = integrate.quad(
        lambda u: math.exp(max(-700.0, log_integrand(u) - l_max)),
        lo,
        hi,
        epsabs=1e-10,
        epsrel=1e-8,
        limit=200,
    )
    if integral <= 0.0:
        return 0.0
    log_bf10 = l_max + math.log(integral)
    return float(log_bf10 / math.log(10.0))


def exact_jzs_one_sample_log10_bf10(t_stat: float, n: int, r: float = math.sqrt(2.0) / 2.0) -> float:
    """Exact paired/one-sample JZS log10(BF10) (Rouder et al. 2009) via quad in log-space."""
    if not np.isfinite(t_stat) or n < 2:
        return 0.0
    nu = float(n - 1)
    t2 = float(t_stat) ** 2
    log_denom = -0.5 * (nu + 1.0) * math.log1p(t2 / nu)
    c_const = -0.5 * math.log(2.0 * math.pi) + math.log(r)

    def log_integrand(u: float) -> float:
        g = math.exp(u)
        denom_t = 1.0 + n * g
        return (
            -0.5 * math.log(denom_t)
            - 0.5 * (nu + 1.0) * math.log1p(t2 / (denom_t * nu))
            + c_const
            - 0.5 * u
            - (r * r) / (2.0 * g)
            - log_denom
        )

    grid = np.linspace(-25.0, 45.0, 701)
    vals = np.array([log_integrand(float(u)) for u in grid])
    peak_idx = int(np.argmax(vals))
    l_max = float(vals[peak_idx])
    u_peak = float(grid[peak_idx])
    integral, _ = integrate.quad(
        lambda u: math.exp(max(-700.0, log_integrand(u) - l_max)),
        max(-35.0, u_peak - 20.0),
        min(60.0, u_peak + 25.0),
        epsabs=1e-10,
        epsrel=1e-8,
        limit=200,
    )
    if integral <= 0.0:
        return 0.0
    return float((l_max + math.log(integral)) / math.log(10.0))


def gunnel_dickey_2x2_log10_bf10(a: int, b: int, c: int, d: int, prior_a: float = 1.0) -> float:
    """Exact Gunnel & Dickey (1974) independent-multinomial 2x2 contingency table log10(BF10).
    Rows = Outcome (Y=1: [a, b], Y=0: [c, d]); Columns = Feature (X=1, X=0).
    Under H0: p1 = p0 ~ Beta(prior_a, prior_a). Under H1: p1, p0 indep ~ Beta(prior_a, prior_a).
    """
    n1 = a + b
    n0 = c + d
    if n1 == 0 or n0 == 0:
        return 0.0
    col1 = a + c
    col0 = b + d
    # Log marginal likelihood under H1 (independent Beta-Binomials) minus H0 (shared Beta-Binomial)
    # Binomial coefficients cancel
    log_m1 = (
        special.betaln(a + prior_a, b + prior_a)
        - special.betaln(prior_a, prior_a)
        + special.betaln(c + prior_a, d + prior_a)
        - special.betaln(prior_a, prior_a)
    )
    log_m0 = special.betaln(col1 + prior_a, col0 + prior_a) - special.betaln(prior_a, prior_a)
    return float((log_m1 - log_m0) / math.log(10.0))


def _weighted_stats(x: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(mask):
        return float("nan"), float("nan")
    xv, wv = x[mask], w[mask]
    wsum = float(np.sum(wv))
    wmean = float(np.sum(wv * xv) / wsum)
    wvar = float(np.sum(wv * (xv - wmean) ** 2) / wsum)
    return wmean, math.sqrt(max(wvar, 0.0))


def _compute_table1_cohort_descriptives(df: pd.DataFrame, weight_col: str) -> List[Dict[str, Any]]:
    """Compute unweighted AND NHANES survey-weighted descriptives for T2D vs Normoglycemic."""
    vars_spec = [
        ("Age", "Age (years)", False),
        ("Sex_Female", "Female sex (%)", True),
        ("Race_Black", "Non-Hispanic Black (%)", True),
        ("Race_Hispanic", "Hispanic (%)", True),
        ("Race_Asian", "Non-Hispanic Asian (%)", True),
        ("PIR", "Poverty-Income Ratio", False),
        ("Food_Insecure_Binary", "Adult Food Insecurity (%)", True),
        ("BMXBMI", "BMI (kg/m2)", False),
        ("BMXWAIST", "Waist circumference (cm)", False),
        ("WHtR", "Waist-to-Height Ratio (WHtR)", False),
        ("BRI", "Body Roundness Index (BRI)", False),
        ("WHR", "Waist-to-Hip Ratio (WHR, P & L native)", False),
        ("SBP", "Systolic BP (mmHg)", False),
        ("DBP", "Diastolic BP (mmHg)", False),
        ("LBXGLU", "Fasting Plasma Glucose (mg/dL) [Endpoint]", False),
        ("LBXGH", "HbA1c (%) [Endpoint]", False),
        ("LBXIN", "Fasting Insulin (uU/mL) [Regime B]", False),
        ("HOMA_IR", "HOMA-IR [Regime B]", False),
        ("LBXTR", "Triglycerides (mg/dL)", False),
        ("LBDHDD", "HDL-C (mg/dL)", False),
        ("LBDLDL", "LDL-C (mg/dL)", False),
        ("LBXTC", "Total Cholesterol (mg/dL)", False),
        ("AIP", "Atherogenic Index of Plasma (AIP)", False),
        ("ALT", "ALT (U/L)", False),
        ("GGT", "GGT (U/L)", False),
        ("Uric_Acid", "Uric Acid (mg/dL)", False),
        ("LBXHSCRP", "hs-CRP (mg/L, I/P/L native)", False),
        ("Family_History_T2D", "First-Degree Family History T2D (%)", True),
        ("Gestational_DM", "History of Gestational DM (%)", True),
        ("Macrosomia_9lb", "History of Macrosomia >=9 lb (%)", True),
        ("SFA_PUFA", "Dietary SFA/PUFA Ratio", False),
        ("Fiber_per_1000kcal", "Dietary Fiber (g/1000 kcal)", False),
        ("Current_Smoker", "Current Smoker (%)", True),
        ("Alcohol_Drinks_Wk", "Alcohol Intake log1p(drinks/wk)", False),
        ("Max_Lifetime_Wt_kg", "Max Lifetime Weight (kg)", False),
        ("Pct_Wt_Change_10yr", "10-Yr Weight Change (%)", False),
        ("Sleep_Hours", "Sleep Duration (h/night)", False),
        ("Sleep_Abnormal", "Abnormal Sleep (<6h or >9h, %)", True),
        ("PHQ9_Score", "PHQ-9 Depression Score (0-27)", False),
        ("Cardiometabolic_Med_User", "Cardiometabolic Rx User (%) [Held-Out]", True),
        ("CKD_History", "Self-Reported CKD (%) [Held-Out]", True),
    ]
    rows: List[Dict[str, Any]] = []
    m_t2d = df["Y_Primary"] == 1.0
    m_ctrl = df["Y_Primary"] == 0.0
    w_all = df[weight_col].to_numpy(dtype=np.float64)
    if np.nansum(w_all) <= 0:
        w_all = df["WTMEC_ANALYTIC"].to_numpy(dtype=np.float64)

    for col, label, is_bin in vars_spec:
        if col not in df.columns or df[col].notna().sum() == 0:
            continue
        x1 = df.loc[m_t2d, col].to_numpy(dtype=np.float64)
        x0 = df.loc[m_ctrl, col].to_numpy(dtype=np.float64)
        w1 = w_all[m_t2d.to_numpy()]
        w0 = w_all[m_ctrl.to_numpy()]
        x1v = x1[np.isfinite(x1)]
        x0v = x0[np.isfinite(x0)]
        if len(x1v) < 5 or len(x0v) < 5:
            continue

        wm1, ws1 = _weighted_stats(x1, w1)
        wm0, ws0 = _weighted_stats(x0, w0)
        res_t = analytic_welch_t_test(x1v, x0v)

        rows.append(
            {
                "feature": col,
                "label": label,
                "is_binary": is_bin,
                "t2d_n": int(len(x1v)),
                "ctrl_n": int(len(x0v)),
                "t2d_unweighted_mean": float(np.mean(x1v)),
                "t2d_unweighted_sd": float(np.std(x1v, ddof=1)),
                "ctrl_unweighted_mean": float(np.mean(x0v)),
                "ctrl_unweighted_sd": float(np.std(x0v, ddof=1)),
                "t2d_weighted_mean": float(wm1),
                "t2d_weighted_sd": float(ws1),
                "ctrl_weighted_mean": float(wm0),
                "ctrl_weighted_sd": float(ws0),
                "hedges_g": res_t["hedges_g"],
                "neg_log10_p": res_t["neg_log10_p"],
                "p_value": res_t["p_value"],
            }
        )
    return rows


def _multivariable_ancova(
    df: pd.DataFrame, feature: str, covariates: List[str]
) -> Dict[str, float]:
    """OLS ANCOVA: standardized feature ~ Y_Primary + covariates."""
    cols = [feature, "Y_Primary"] + [c for c in covariates if c != feature]
    sub = df[cols].dropna()
    if len(sub) < 50:
        return {"ancova_beta": 0.0, "ancova_t": 0.0, "ancova_neg_log10_p": 0.0, "ancova_p": 1.0}
    y_dep = sub[feature].to_numpy(dtype=np.float64)
    sd = float(np.std(y_dep, ddof=1))
    if sd <= 1e-12:
        return {"ancova_beta": 0.0, "ancova_t": 0.0, "ancova_neg_log10_p": 0.0, "ancova_p": 1.0}
    y_std = (y_dep - float(np.mean(y_dep))) / sd
    X_cols = ["Y_Primary"] + [c for c in covariates if c != feature]
    X = sub[X_cols].to_numpy(dtype=np.float64)
    X_design = np.column_stack([np.ones(len(sub)), X])
    beta, _, _, _ = np.linalg.lstsq(X_design, y_std, rcond=None)
    resid = y_std - X_design @ beta
    dof = len(sub) - X_design.shape[1]
    s2 = float((resid @ resid) / max(dof, 1))
    cov_b = s2 * np.linalg.pinv(X_design.T @ X_design)
    se_y = math.sqrt(max(float(cov_b[1, 1]), 1e-18))
    t_stat = float(beta[1] / se_y)
    log_p = min(0.0, math.log(2.0) + float(stats.t.logsf(abs(t_stat), dof)))
    return {
        "ancova_beta": float(beta[1]),
        "ancova_t": t_stat,
        "ancova_neg_log10_p": max(0.0, -log_p / math.log(10.0)),
        "ancova_p": float(math.exp(log_p)) if log_p > -700.0 else 0.0,
    }


def _evaluate_confounder_r2(X: np.ndarray, C: np.ndarray) -> float:
    """Mean R^2 across features X explained by nuisance covariates C."""
    C_aug = np.column_stack([np.ones(len(C)), C])
    B, _, _, _ = np.linalg.lstsq(C_aug, X, rcond=None)
    X_hat = C_aug @ B
    ss_res = np.sum((X - X_hat) ** 2, axis=0)
    ss_tot = np.sum((X - np.mean(X, axis=0, keepdims=True)) ** 2, axis=0)
    r2 = 1.0 - ss_res / np.clip(ss_tot, 1e-12, None)
    return float(np.mean(np.clip(r2, 0.0, 1.0)))


def run_stage2() -> Dict[str, Any]:
    logger = get_logger()
    logger.info("STAGE 2: GRAM ORTHOGONALIZATION & HYBRID FREQUENTIST-BAYESIAN STATS")
    ssot = load_ssot()

    df_disc = pd.read_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_primary.parquet")
    df_ext = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_p_primary.parquet")
    df_ext_l = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_l_primary.parquet")

    regime_a = get_regime_a_features()
    pillar_map: Dict[str, str] = {"Age": "Demographics", "Sex_Female": "Demographics"}
    for pname, plist in PILLAR_ONTOLOGY.items():
        for f in plist:
            pillar_map[f] = pname
    pillar_map["WHR"] = "P1_Central_Adiposity"
    pillar_map["hsCRP_log"] = "P5_Hemodynamic_Renal"

    # 1. Fit scaler and confounder orthogonalizer on Discovery (G+H+I)
    scaler = SigmaAlgebraScaler(regime_a).fit(df_disc, df_disc["SEQN"].to_numpy())
    X_disc_scaled = scaler.transform(df_disc)
    X_ext_scaled = scaler.transform(df_ext)
    y_disc = df_disc["Y_Primary"].to_numpy(dtype=np.float64)
    y_ext = df_ext["Y_Primary"].to_numpy(dtype=np.float64)

    ortho = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(
        X_disc_scaled, df_disc, y_disc
    )
    X_disc_ortho = ortho.transform(X_disc_scaled, df_disc)
    X_ext_ortho = ortho.transform(X_ext_scaled, df_ext)

    C_disc = ortho.c_scaler_.transform(df_disc)
    C_ext = ortho.c_scaler_.transform(df_ext)
    r2_disc_pre = _evaluate_confounder_r2(X_disc_scaled, C_disc)
    r2_disc_post = _evaluate_confounder_r2(X_disc_ortho, C_disc)
    r2_ext_pre = _evaluate_confounder_r2(X_ext_scaled, C_ext)
    r2_ext_post = _evaluate_confounder_r2(X_ext_ortho, C_ext)

    # Verify target signal preservation pre vs post Omega_k
    g_pre_list = [analytic_welch_t_test(X_disc_scaled[y_disc == 1, j], X_disc_scaled[y_disc == 0, j])["hedges_g"] for j in range(len(regime_a))]
    g_post_list = [analytic_welch_t_test(X_disc_ortho[y_disc == 1, j], X_disc_ortho[y_disc == 0, j])["hedges_g"] for j in range(len(regime_a))]
    signal_pres_r = float(stats.pearsonr(g_pre_list, g_post_list).statistic)

    record_sanity_gate(
        ssot,
        "G07_GRAM_ORTHO_ATTENUATION_AND_PRESERVATION",
        (r2_disc_post < r2_disc_pre * 0.15) and (signal_pres_r > 0.95),
        f"Nuisance R^2 Discovery (G+H+I): {r2_disc_pre:.4f} -> {r2_disc_post:.6f} | External P: {r2_ext_pre:.4f} -> {r2_ext_post:.4f} | Target signal Hedges' g r={signal_pres_r:.4f}.",
        "Stage2_Stats_Ortho",
    )

    # 2. Hybrid Frequentist + Bayesian Inference across all 46 Regime A features (+ native hsCRP_log in I/P/L & WHR in P/L)
    binary_features = {"Sex_Female", "Family_History_T2D", "Gestational_DM", "Macrosomia_9lb", "Current_Smoker", "Sleep_Abnormal"}
    ancova_covs = ["Age", "Sex_Female"] + NUISANCE_CONFOUNDERS

    stats_rows: List[Dict[str, Any]] = []
    all_eval_features = regime_a + ["WHR", "hsCRP_log"]

    for feat in all_eval_features:
        is_bin = feat in binary_features
        # Discovery (G+H+I)
        d1 = df_disc.loc[df_disc["Y_Primary"] == 1.0, feat].to_numpy(dtype=np.float64)
        d0 = df_disc.loc[df_disc["Y_Primary"] == 0.0, feat].to_numpy(dtype=np.float64)
        d1v, d0v = d1[np.isfinite(d1)], d0[np.isfinite(d0)]
        if len(d1v) >= 20 and len(d0v) >= 20:
            wt_d = analytic_welch_t_test(d1v, d0v)
            cd_d, mwu_p_d = cliffs_delta_and_mwu(d1v, d0v)
            anc_d = _multivariable_ancova(df_disc, feat, ancova_covs)
            if is_bin:
                log10_bf_d = gunnel_dickey_2x2_log10_bf10(
                    int(np.sum(d1v == 1.0)), int(np.sum(d1v == 0.0)),
                    int(np.sum(d0v == 1.0)), int(np.sum(d0v == 0.0)),
                )
                bf_method = "Gunnel-Dickey_2x2"
            else:
                log10_bf_d = exact_jzs_log10_bf10(wt_d["t_stat"], len(d1v), len(d0v))
                bf_method = "JZS_Cauchy_r0.707"
        else:
            wt_d = {"t_stat": np.nan, "hedges_g": np.nan, "neg_log10_p": np.nan, "p_value": np.nan}
            cd_d, mwu_p_d = np.nan, np.nan
            anc_d = {"ancova_beta": np.nan, "ancova_neg_log10_p": np.nan, "ancova_p": np.nan}
            log10_bf_d = np.nan
            bf_method = "JZS_Cauchy_r0.707"

        # Primary External Validation (Cycle P)
        e1 = df_ext.loc[df_ext["Y_Primary"] == 1.0, feat].to_numpy(dtype=np.float64)
        e0 = df_ext.loc[df_ext["Y_Primary"] == 0.0, feat].to_numpy(dtype=np.float64)
        e1v, e0v = e1[np.isfinite(e1)], e0[np.isfinite(e0)]
        if len(e1v) >= 20 and len(e0v) >= 20:
            wt_e = analytic_welch_t_test(e1v, e0v)
            cd_e, _ = cliffs_delta_and_mwu(e1v, e0v)
            anc_e = _multivariable_ancova(df_ext, feat, ancova_covs)
            if is_bin:
                log10_bf_e = gunnel_dickey_2x2_log10_bf10(
                    int(np.sum(e1v == 1.0)), int(np.sum(e1v == 0.0)),
                    int(np.sum(e0v == 1.0)), int(np.sum(e0v == 0.0)),
                )
            else:
                log10_bf_e = exact_jzs_log10_bf10(wt_e["t_stat"], len(e1v), len(e0v))
        else:
            wt_e = {"t_stat": np.nan, "hedges_g": np.nan, "neg_log10_p": np.nan, "p_value": np.nan}
            cd_e = np.nan
            anc_e = {"ancova_beta": np.nan, "ancova_neg_log10_p": np.nan, "ancova_p": np.nan}
            log10_bf_e = np.nan

        # Secondary Post-Pandemic External (Cycle L)
        l1 = df_ext_l.loc[df_ext_l["Y_Primary"] == 1.0, feat].to_numpy(dtype=np.float64)
        l0 = df_ext_l.loc[df_ext_l["Y_Primary"] == 0.0, feat].to_numpy(dtype=np.float64)
        l1v, l0v = l1[np.isfinite(l1)], l0[np.isfinite(l0)]
        if len(l1v) >= 20 and len(l0v) >= 20:
            wt_l = analytic_welch_t_test(l1v, l0v)
            ext_l_g = wt_l["hedges_g"]
            ext_l_neglogp = wt_l["neg_log10_p"]
        else:
            ext_l_g = np.nan
            ext_l_neglogp = np.nan

        g_ortho = g_post_list[regime_a.index(feat)] if feat in regime_a else np.nan

        stats_rows.append(
            {
                "feature": feat,
                "pillar": pillar_map.get(feat, "Other"),
                "is_binary": is_bin,
                "bf_method": bf_method,
                "disc_t_stat": wt_d["t_stat"],
                "disc_hedges_g": wt_d["hedges_g"],
                "disc_hedges_g_ortho": g_ortho,
                "disc_cliffs_delta": cd_d,
                "disc_neg_log10_p": wt_d["neg_log10_p"],
                "disc_p_value": wt_d["p_value"],
                "disc_mwu_p": mwu_p_d,
                "disc_log10_bf10": log10_bf_d,
                "disc_ancova_beta": anc_d["ancova_beta"],
                "disc_ancova_neg_log10_p": anc_d["ancova_neg_log10_p"],
                "disc_ancova_p": anc_d["ancova_p"],
                "ext_hedges_g": wt_e["hedges_g"],
                "ext_cliffs_delta": cd_e,
                "ext_neg_log10_p": wt_e["neg_log10_p"],
                "ext_p_value": wt_e["p_value"],
                "ext_log10_bf10": log10_bf_e,
                "ext_ancova_beta": anc_e["ancova_beta"],
                "ext_ancova_neg_log10_p": anc_e["ancova_neg_log10_p"],
                "ext_l_hedges_g": ext_l_g,
                "ext_l_neg_log10_p": ext_l_neglogp,
            }
        )

    stats_df = pd.DataFrame(stats_rows)
    disc_mask = stats_df["disc_p_value"].notna()
    stats_df["disc_fdr_q"] = np.nan
    stats_df["disc_ancova_fdr_q"] = np.nan
    _, q_uni, _, _ = multipletests(stats_df.loc[disc_mask, "disc_p_value"].to_numpy(), method="fdr_bh")
    _, q_anc, _, _ = multipletests(stats_df.loc[disc_mask, "disc_ancova_p"].fillna(1.0).to_numpy(), method="fdr_bh")
    stats_df.loc[disc_mask, "disc_fdr_q"] = q_uni
    stats_df.loc[disc_mask, "disc_ancova_fdr_q"] = q_anc

    ext_mask = stats_df["ext_p_value"].notna()
    stats_df["ext_fdr_q"] = np.nan
    _, q_ext, _, _ = multipletests(stats_df.loc[ext_mask, "ext_p_value"].to_numpy(), method="fdr_bh")
    stats_df.loc[ext_mask, "ext_fdr_q"] = q_ext

    # 3. VIF Collinearity Audit across all 46 Regime A features
    X_vif = np.column_stack([np.ones(len(X_disc_scaled)), X_disc_scaled])
    vifs: Dict[str, float] = {}
    for j, feat in enumerate(regime_a):
        try:
            vifs[feat] = float(variance_inflation_factor(X_vif, j + 1))
        except Exception:
            vifs[feat] = float("inf")
    stats_df["full_matrix_vif"] = stats_df["feature"].map(vifs)

    # 4. Cross-Cohort Effect-Size Replication (Discovery G+H+I vs External P, AND vs Post-Pandemic L)
    rep_df = stats_df.loc[stats_df["disc_hedges_g"].notna() & stats_df["ext_hedges_g"].notna()].copy()
    gd = rep_df["disc_hedges_g"].to_numpy()
    ge = rep_df["ext_hedges_g"].to_numpy()
    rep_r, rep_rp = stats.pearsonr(gd, ge)
    rep_rho, rep_rhop = stats.spearmanr(gd, ge)
    sig_mask = rep_df["disc_fdr_q"].to_numpy() < 0.05
    sign_concordance_all = float(np.mean(np.sign(gd) == np.sign(ge)))
    sign_concordance_sig = float(np.mean(np.sign(gd[sig_mask]) == np.sign(ge[sig_mask]))) if np.any(sig_mask) else 1.0

    rep_l_df = stats_df.loc[stats_df["disc_hedges_g"].notna() & stats_df["ext_l_hedges_g"].notna()].copy()
    rep_l_r, rep_l_rp = stats.pearsonr(rep_l_df["disc_hedges_g"].to_numpy(), rep_l_df["ext_l_hedges_g"].to_numpy())
    rep_l_rho, _ = stats.spearmanr(rep_l_df["disc_hedges_g"].to_numpy(), rep_l_df["ext_l_hedges_g"].to_numpy())

    record_sanity_gate(
        ssot,
        "G08_CROSS_COHORT_EFFECT_SIZE_REPLICATION",
        float(rep_r) > 0.90 and sign_concordance_sig >= 0.90 and float(rep_l_r) > 0.85,
        f"Discovery (G+H+I) vs External P Hedges' g replication: Pearson r={rep_r:.4f}, rho={rep_rho:.4f}, "
        f"Sign concordance (FDR<0.05)={100*sign_concordance_sig:.1f}%; vs Post-Pandemic L: r={rep_l_r:.4f}, rho={rep_l_rho:.4f}.",
        "Stage2_Stats_Ortho",
    )

    core_stats = stats_df.loc[stats_df["feature"].isin(regime_a)]
    max_neglogp = float(core_stats["disc_neg_log10_p"].max())
    record_sanity_gate(
        ssot,
        "G09_ANALYTIC_NEGLOG10P_AND_JZS_BF10_FINITE",
        bool(np.all(np.isfinite(core_stats["disc_neg_log10_p"])) and np.all(np.isfinite(core_stats["disc_log10_bf10"]))),
        f"All {len(regime_a)} Regime A analytic -log10(p) (max={max_neglogp:.2f}) and exact JZS/Gunnel-Dickey log10(BF10) (max={core_stats['disc_log10_bf10'].max():.2f}) are strictly finite.",
        "Stage2_Stats_Ortho",
    )

    # 5. Table 1 Descriptives (Weighted + Unweighted across G+H+I, External P, and External L)
    t1_disc = _compute_table1_cohort_descriptives(df_disc, "WTSAF_ANALYTIC")
    t1_ext = _compute_table1_cohort_descriptives(df_ext, "WTSAF_ANALYTIC")
    t1_ext_l = _compute_table1_cohort_descriptives(df_ext_l, "WTSAF_ANALYTIC")

    stats_df = stats_df.sort_values("disc_neg_log10_p", ascending=False, na_position="last").reset_index(drop=True)
    stats_df.to_csv(RESULTS_DIR / "stage2_univariate_ancova_bayesian.tsv", sep="\t", index=False)

    stage2_summary = {
        "orthogonalization": {
            "ridge_lambda": 1.0,
            "nuisance_confounders": NUISANCE_CONFOUNDERS,
            "discovery_nuisance_r2_pre": round(r2_disc_pre, 6),
            "discovery_nuisance_r2_post": round(r2_disc_post, 6),
            "external_nuisance_r2_pre": round(r2_ext_pre, 6),
            "external_nuisance_r2_post": round(r2_ext_post, 6),
            "target_signal_hedges_g_pearson_r": round(signal_pres_r, 6),
        },
        "cross_cohort_replication": {
            "n_shared_features": int(len(rep_df)),
            "pearson_r": float(rep_r),
            "pearson_p": float(rep_rp),
            "spearman_rho": float(rep_rho),
            "spearman_p": float(rep_rhop),
            "sign_concordance_all": sign_concordance_all,
            "sign_concordance_fdr_sig": sign_concordance_sig,
            "n_fdr_sig_discovery": int(np.sum(sig_mask)),
            "post_pandemic_l_n_shared": int(len(rep_l_df)),
            "post_pandemic_l_pearson_r": float(rep_l_r),
            "post_pandemic_l_pearson_p": float(rep_l_rp),
            "post_pandemic_l_spearman_rho": float(rep_l_rho),
        },
        "table1_discovery": t1_disc,
        "table1_external": t1_ext,
        "table1_external_l": t1_ext_l,
        "feature_statistics": stats_df.to_dict(orient="records"),
    }
    ssot["stages"]["stage2_stats_ortho"] = stage2_summary
    save_ssot(ssot)
    logger.info(
        f"Stage 2 Summary | Replication r={rep_r:.4f} (rho={rep_rho:.4f}), "
        f"Nuisance R^2 {r2_disc_pre:.4f}->{r2_disc_post:.6f}, Top feature={stats_df.iloc[0]['feature']} "
        f"(g={stats_df.iloc[0]['disc_hedges_g']:.3f}, -log10p={stats_df.iloc[0]['disc_neg_log10_p']:.1f}, "
        f"log10BF10={stats_df.iloc[0]['disc_log10_bf10']:.1f})"
    )
    logger.info("STAGE 2 COMPLETE")
    return stage2_summary


if __name__ == "__main__":
    run_stage2()
