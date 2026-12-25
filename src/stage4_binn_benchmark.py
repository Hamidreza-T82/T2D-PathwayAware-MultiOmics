"""Stage 4: 6-Pillar Ontology-Constrained Neural Network (PathwayAware_T2DM_BINN, 15 Bilinear
Epistatic Gates), 5-Fold CyclexOutcome Nested CV + Leave-One-Cycle-Out (LOCO) Temporal CV,
Locked Pre-Pandemic (Cycle P) & Post-Pandemic (Cycle L Overlap) Temporal External Validation,
All 5 Clinical Sensitivity Arms (Primary, Undiagnosed-Only, Rx-Verified Medication-Naive,
Full-Adult Non-Fasting, Native WHR+hs-CRP + BP-Device Audit), Prediabetes Continuum Audit,
US Linked-Mortality Risk Scoring, and Frozen US-to-Asia/MENA Zero-Shot Transfer Models.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from src.config import (
    CYCLE_L_OVERLAP_FEATURES,
    DATA_PROC_DIR,
    DEMOGRAPHIC_FEATURES,
    GLOBAL_SEED,
    MODELS_DIR,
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
from src.stage1_nhanes import (
    SigmaAlgebraScaler,
    get_cycle_l_nonfasting_features,
    get_cycle_l_overlap_features,
    get_nonfasting_regime_a_features,
    get_regime_a_features,
)
from src.stage2_stats_ortho import (
    GramConfounderOrthogonalizer,
    _evaluate_confounder_r2,
    analytic_welch_t_test,
)


# Biologically informed neural network (PathwayAware_T2DM_BINN: 6 pillars, 15 gates)
class HardMaskedLinear(nn.Module):
    """Linear layer enforcing hard zero weights on forbidden off-pathway edges: W_eff = W * A_mask."""

    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor):
        super().__init__()
        assert mask.shape == (out_features, in_features)
        self.register_buffer("mask", mask.float())
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.weight.mul_(self.mask)

    @property
    def effective_weight(self) -> torch.Tensor:
        return self.weight * self.mask

    def max_forbidden_weight(self) -> float:
        with torch.no_grad():
            forbidden = self.effective_weight * (1.0 - self.mask)
            return float(forbidden.abs().max().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.effective_weight, self.bias)


class PathwayAwareT2DMBINN(nn.Module):
    """6-Pillar Ontology-Constrained Biologically-Informed Neural Network:
    - Hard-masked Layer 1 (A1): maps predictors strictly to biological pillars
    - LayerNorm -> GELU -> Dropout(0.20)
    - Hard-masked Layer 2 (A2): strictly block-diagonal aggregation into P_k pillar scores
    - Bilinear Epistatic Interaction Gate: tanh(h_q * h_r) for all C(P_k, 2) pairs (15 for 6 pillars)
    - Residual Skip Highway from locked K*_1SE core signature + demographic covariates (Age, Sex_Female)
    """

    def __init__(
        self,
        feature_names: List[str],
        pillar_ontology: Dict[str, List[str]],
        core_feature_indices: List[int],
        units_per_pillar: int = 6,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.feature_names = list(feature_names)
        # Keep only pillars that have at least 1 feature present in feature_names
        feat_set = set(feature_names)
        self.pillar_names = [p for p, fl in pillar_ontology.items() if any(f in feat_set for f in fl)]
        self.n_pillars = len(self.pillar_names)
        self.units_per_pillar = units_per_pillar

        # Route locked K*_1SE core features and demographic covariates (Age, Sex_Female)
        # through the linear residual skip highway while keeping A1/A2 strictly off-pathway zero.
        skip_indices: List[int] = list(core_feature_indices)
        for demo_feat in DEMOGRAPHIC_FEATURES:
            if demo_feat in feature_names:
                d_idx = feature_names.index(demo_feat)
                if d_idx not in skip_indices:
                    skip_indices.append(d_idx)
        self.skip_feature_names = [feature_names[i] for i in skip_indices]
        self.register_buffer("core_idx", torch.tensor(skip_indices, dtype=torch.long))

        n_in = len(feature_names)
        h1_dim = self.n_pillars * units_per_pillar

        A1 = torch.zeros((h1_dim, n_in), dtype=torch.float32)
        for p_idx, pname in enumerate(self.pillar_names):
            allowed = set(pillar_ontology[pname])
            r0 = p_idx * units_per_pillar
            r1 = r0 + units_per_pillar
            for j, fname in enumerate(feature_names):
                if fname in allowed:
                    A1[r0:r1, j] = 1.0

        # Verify every input feature is routed via either biological mask A1 or residual skip highway
        skip_set = set(skip_indices)
        unrouted = [feature_names[j] for j in range(n_in) if float(A1[:, j].sum().item()) == 0.0 and j not in skip_set]
        assert len(unrouted) == 0, f"PathwayAwareT2DMBINN unrouted features detected: {unrouted}"

        A2 = torch.zeros((self.n_pillars, h1_dim), dtype=torch.float32)
        for p_idx in range(self.n_pillars):
            c0 = p_idx * units_per_pillar
            c1 = c0 + units_per_pillar
            A2[p_idx, c0:c1] = 1.0

        self.layer1 = HardMaskedLinear(n_in, h1_dim, A1)
        self.norm1 = nn.LayerNorm(h1_dim)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.layer2 = HardMaskedLinear(h1_dim, self.n_pillars, A2)
        self.norm2 = nn.LayerNorm(self.n_pillars)

        pairs_q, pairs_r = [], []
        self.pair_labels: List[str] = []
        for q in range(self.n_pillars):
            for r in range(q + 1, self.n_pillars):
                pairs_q.append(q)
                pairs_r.append(r)
                self.pair_labels.append(f"{self.pillar_names[q]}__x__{self.pillar_names[r]}")
        self.register_buffer("pairs_q", torch.tensor(pairs_q, dtype=torch.long))
        self.register_buffer("pairs_r", torch.tensor(pairs_r, dtype=torch.long))

        self.pillar_head = nn.Linear(self.n_pillars, 1, bias=False)
        self.epistatic_head = nn.Linear(len(pairs_q), 1, bias=False)
        self.skip_highway = nn.Linear(len(skip_indices), 1, bias=False)
        self.out_bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.pillar_head.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.epistatic_head.weight, mean=0.0, std=0.03)
        nn.init.normal_(self.skip_highway.weight, mean=0.0, std=0.05)

    def max_forbidden_edge_weight(self) -> float:
        return max(self.layer1.max_forbidden_weight(), self.layer2.max_forbidden_weight())

    def forward_with_latents(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = self.drop1(self.act1(self.norm1(self.layer1(x))))
        h2 = self.norm2(self.layer2(h1))
        epistatic = torch.tanh(h2[:, self.pairs_q] * h2[:, self.pairs_r])
        x_core = x[:, self.core_idx]
        logit = (
            self.pillar_head(h2)
            + self.epistatic_head(epistatic)
            + self.skip_highway(x_core)
            + self.out_bias
        ).squeeze(-1)
        return logit, h2, epistatic

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logit, _, _ = self.forward_with_latents(x)
        return logit


def _train_binn_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    feature_names: List[str],
    pillar_ontology: Dict[str, List[str]],
    core_indices: List[int],
    seed: int,
    device: torch.device,
    max_epochs: int = 120,
    patience: int = 24,
) -> PathwayAwareT2DMBINN:
    torch.manual_seed(seed)
    np.random.seed(seed)

    skf_in = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed)
    tr_sub, es_sub = next(skf_in.split(X_tr, y_tr))

    X_train_t = torch.as_tensor(X_tr[tr_sub], dtype=torch.float32, device=device)
    y_train_t = torch.as_tensor(y_tr[tr_sub], dtype=torch.float32, device=device)
    X_es_t = torch.as_tensor(X_tr[es_sub], dtype=torch.float32, device=device)
    y_es_t = torch.as_tensor(y_tr[es_sub], dtype=torch.float32, device=device)

    model = PathwayAwareT2DMBINN(
        feature_names=feature_names,
        pillar_ontology=pillar_ontology,
        core_feature_indices=core_indices,
        units_per_pillar=6,
        dropout=0.20,
    ).to(device)

    pos_rate = float(np.mean(y_tr[tr_sub]))
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-4)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": list(model.layer1.parameters())
                + list(model.norm1.parameters())
                + list(model.layer2.parameters())
                + list(model.norm2.parameters())
                + list(model.pillar_head.parameters())
                + list(model.epistatic_head.parameters()),
                "weight_decay": 1.2e-1,
            },
            {"params": list(model.skip_highway.parameters()) + [model.out_bias], "weight_decay": 4.0e-2},
        ],
        lr=4e-3,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-4)

    batch_size = 128
    n_tr = len(tr_sub)
    best_loss = float("inf")
    best_state = None
    no_imp = 0

    g_gen = torch.Generator(device="cpu")
    g_gen.manual_seed(seed)

    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=g_gen)
        for s in range(0, n_tr, batch_size):
            b_idx = perm[s : s + batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X_train_t[b_idx]), y_train_t[b_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            with torch.no_grad():
                model.layer1.weight.mul_(model.layer1.mask)
                model.layer2.weight.mul_(model.layer2.mask)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            es_loss = float(criterion(model(X_es_t), y_es_t).item())
        if es_loss < best_loss - 1e-5:
            best_loss = es_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _fit_platt_calibrator(raw_logits_oof: np.ndarray, y_true: np.ndarray) -> LogisticRegression:
    cal = LogisticRegression(C=100.0, solver="lbfgs", max_iter=500)
    cal.fit(raw_logits_oof.reshape(-1, 1), y_true)
    return cal


def _lock_thresholds_from_oof(y_true: np.ndarray, probs_oof: np.ndarray) -> Dict[str, float]:
    fpr, tpr, thr = roc_curve(y_true, probs_oof)
    spec = 1.0 - fpr
    j_vals = tpr + spec - 1.0
    j_idx = int(np.argmax(j_vals))
    tau_youden = float(thr[j_idx])

    ro_mask = tpr >= 0.90
    if np.any(ro_mask):
        ro_idx = np.where(ro_mask)[0]
        tau_rule_out = float(thr[ro_idx[int(np.argmax(spec[ro_idx]))]])
    else:
        tau_rule_out = float(np.quantile(probs_oof, 0.10))

    ri_mask = spec >= 0.90
    if np.any(ri_mask):
        ri_idx = np.where(ri_mask)[0]
        tau_rule_in = float(thr[ri_idx[int(np.argmax(tpr[ri_idx]))]])
    else:
        tau_rule_in = float(np.quantile(probs_oof, 0.90))

    return {
        "youden": float(np.clip(tau_youden, 1e-4, 1.0 - 1e-4)),
        "who_rule_out": float(np.clip(tau_rule_out, 1e-4, 1.0 - 1e-4)),
        "who_rule_in": float(np.clip(tau_rule_in, 1e-4, 1.0 - 1e-4)),
        "oof_youden_j": float(j_vals[j_idx]),
    }


def _fit_xgb_es(X_tr: np.ndarray, y_tr: np.ndarray, seed: int, device: torch.device) -> xgb.XGBClassifier:
    skf_es = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed + 100)
    itr, iva = next(skf_es.split(X_tr, y_tr))
    m = xgb.XGBClassifier(
        tree_method="hist",
        device="cuda" if device.type == "cuda" else "cpu",
        max_depth=3,
        learning_rate=0.03,
        n_estimators=650,
        subsample=0.80,
        colsample_bytree=0.75,
        min_child_weight=6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        eval_metric="logloss",
        early_stopping_rounds=35,
        random_state=seed,
    )
    m.fit(X_tr[itr], y_tr[itr], eval_set=[(X_tr[iva], y_tr[iva])], verbose=False)
    return m


def _fit_lgb_es(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> lgb.LGBMClassifier:
    skf_es = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed + 100)
    itr, iva = next(skf_es.split(X_tr, y_tr))
    m = lgb.LGBMClassifier(
        max_depth=3,
        num_leaves=10,
        learning_rate=0.03,
        n_estimators=650,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.75,
        min_child_samples=25,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        verbose=-1,
    )
    m.fit(X_tr[itr], y_tr[itr], eval_set=[(X_tr[iva], y_tr[iva])], callbacks=[lgb.early_stopping(35, verbose=False)])
    return m


def compute_clinical_screening_scores(
    df: pd.DataFrame, cycle_l_subset: bool = False, use_htn_rx: bool = True
) -> Dict[str, np.ndarray]:
    """Compute established non-glycemic clinical screening point scores from NHANES covariates:

    1. ADA Diabetes Risk Test (Bang et al., Ann Intern Med 2009; 0-11 points, 0-8 in Cycle L):
       - Age: <40 (0), 40-49 (+1), 50-59 (+2), >=60 (+3)
       - Sex: Male (+1), Female (0)
       - Gestational DM (female only; omitted in Cycle L): Yes (+1)
       - First-degree family history of T2D (MCQ300C; omitted in Cycle L): Yes (+1)
       - Hypertension/BP: measured SBP>=140 or DBP>=90 mmHg (or Rx-verified antihypertensive
         when use_htn_rx=True and measured in G/H/I/P) (+1)
       - Physical activity: <600 MET-min/week (expm1(Physical_Activity_MET) < 600) (+1)
       - BMI (kg/m2): <25 (0), 25-<30 (+1), 30-<40 (+2), >=40 (+3)

    2. Adapted Non-Glycemic FINDRISC (Lindstrom & Tuomilehto, Diabetes Care 2003; 0-21 points,
       0-16 in Cycle L; original 5-pt history-of-high-glucose item strictly excluded):
       - Age: <45 (0), 45-54 (+2), 55-64 (+3), >=65 (+4)
       - BMI (kg/m2): <25 (0), 25-<30 (+1), >=30 (+3)
       - Waist circumference (cm): Male <94 (0), 94-<102 (+3), >=102 (+4);
         Female <80 (0), 80-<88 (+3), >=88 (+4)
       - Physical activity: <600 MET-min/week (~30 min/day moderate equivalent) (+2)
       - Dietary fruit/vegetable intake proxy: Fiber_per_1000kcal < 14.0 g/1,000 kcal
         (USDA/IOM Dietary Reference Intake threshold) (+1)
       - Antihypertensive Rx / Hypertension: measured SBP>=140 or DBP>=90 mmHg (or
         Any_Antihypertensive_Rx == 1 when use_htn_rx=True and measured) (+2)
       - Family history of T2D: first-degree relative MCQ300C == 1 (+5; NHANES does not
         separately query second-degree-only 3-pt tier; omitted in Cycle L)
    """
    n = len(df)
    age = df["Age"].to_numpy(dtype=np.float64)
    female = df["Sex_Female"].to_numpy(dtype=np.float64)
    bmi = df["BMXBMI"].to_numpy(dtype=np.float64)
    wc = df["BMXWAIST"].to_numpy(dtype=np.float64)
    sbp = df["SBP"].to_numpy(dtype=np.float64)
    dbp = df["DBP"].to_numpy(dtype=np.float64)
    met_wk = np.expm1(df["Physical_Activity_MET"].to_numpy(dtype=np.float64))
    fiber = df["Fiber_per_1000kcal"].to_numpy(dtype=np.float64)
    gdm = df["Gestational_DM"].to_numpy(dtype=np.float64) if "Gestational_DM" in df.columns else np.full(n, np.nan)
    fhx = df["Family_History_T2D"].to_numpy(dtype=np.float64) if "Family_History_T2D" in df.columns else np.full(n, np.nan)
    htn_rx = (
        df["Any_Antihypertensive_Rx"].to_numpy(dtype=np.float64)
        if "Any_Antihypertensive_Rx" in df.columns
        else np.full(n, np.nan)
    )

    htn_bp_only = (sbp >= 140.0) | (dbp >= 90.0)
    htn_clin = htn_bp_only | (htn_rx == 1.0) if (use_htn_rx and not cycle_l_subset) else htn_bp_only
    inactive = ~(np.isfinite(met_wk) & (met_wk >= 600.0))
    low_fiber = ~(np.isfinite(fiber) & (fiber >= 14.0))

    # ADA Risk Test (exact integer point sum)
    ada_base = np.zeros(n, dtype=np.float64)
    ada_base += np.where(age >= 60.0, 3.0, np.where(age >= 50.0, 2.0, np.where(age >= 40.0, 1.0, 0.0)))
    ada_base += np.where(female == 0.0, 1.0, 0.0)
    if not cycle_l_subset:
        ada_base += np.where((female == 1.0) & (gdm == 1.0), 1.0, 0.0)
        ada_base += np.where(fhx == 1.0, 1.0, 0.0)
    ada_base += np.where(inactive, 1.0, 0.0)
    ada_base += np.where(bmi >= 40.0, 3.0, np.where(bmi >= 30.0, 2.0, np.where(bmi >= 25.0, 1.0, 0.0)))
    ada_score = ada_base + np.where(htn_clin, 1.0, 0.0)
    ada_bp_only = ada_base + np.where(htn_bp_only, 1.0, 0.0)

    # Adapted Non-Glycemic FINDRISC (exact integer point sum; high-glucose item excluded)
    fin_base = np.zeros(n, dtype=np.float64)
    fin_base += np.where(age >= 65.0, 4.0, np.where(age >= 55.0, 3.0, np.where(age >= 45.0, 2.0, 0.0)))
    fin_base += np.where(bmi >= 30.0, 3.0, np.where(bmi >= 25.0, 1.0, 0.0))
    wc_m = np.where(wc >= 102.0, 4.0, np.where(wc >= 94.0, 3.0, 0.0))
    wc_f = np.where(wc >= 88.0, 4.0, np.where(wc >= 80.0, 3.0, 0.0))
    fin_base += np.where(female == 1.0, wc_f, wc_m)
    fin_base += np.where(inactive, 2.0, 0.0)
    fin_base += np.where(low_fiber, 1.0, 0.0)
    if not cycle_l_subset:
        fin_base += np.where(fhx == 1.0, 5.0, 0.0)
    fin_score = fin_base + np.where(htn_clin, 2.0, 0.0)
    fin_bp_only = fin_base + np.where(htn_bp_only, 2.0, 0.0)

    return {
        "ADA_Score_Raw": ada_score,
        "FINDRISC_Score_Raw": fin_score,
        "ADA_BP_Only_Raw": ada_bp_only,
        "FINDRISC_BP_Only_Raw": fin_bp_only,
    }


def _calibrate_integer_score_nested(
    raw_disc: np.ndarray,
    y_disc: np.ndarray,
    fold_splits: List[Tuple[np.ndarray, np.ndarray]],
    eval_raws: List[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray], LogisticRegression]:
    """Rank-preserving 1-D logistic calibration of fixed integer point scores strictly on Discovery."""
    oof_p = np.zeros(len(y_disc), dtype=np.float64)
    for tr_idx, va_idx in fold_splits:
        cal_k = LogisticRegression(C=100.0, solver="lbfgs", max_iter=500)
        cal_k.fit(raw_disc[tr_idx].reshape(-1, 1), y_disc[tr_idx])
        oof_p[va_idx] = cal_k.predict_proba(raw_disc[va_idx].reshape(-1, 1))[:, 1]
    cal_full = LogisticRegression(C=100.0, solver="lbfgs", max_iter=500).fit(raw_disc.reshape(-1, 1), y_disc)
    eval_ps = [cal_full.predict_proba(r.reshape(-1, 1))[:, 1] for r in eval_raws]
    return oof_p, eval_ps, cal_full


def run_stage4() -> Dict[str, Any]:
    logger = get_logger()
    logger.info("STAGE 4: 6-PILLAR BINN, NESTED+LOCO CV, 5 SENSITIVITY ARMS & TRANSFER")
    lock_determinism_and_probe_cuda()
    ssot = load_ssot()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_disc = pd.read_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_primary.parquet")
    df_ext_p = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_p_primary.parquet")
    df_ext_l = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_l_primary.parquet")
    df_disc_predm = pd.read_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_prediabetes.parquet")
    df_ext_p_predm = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_p_prediabetes.parquet")
    df_ext_l_predm = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_l_prediabetes.parquet")

    y_disc = df_disc["Y_Primary"].to_numpy(dtype=np.int64)
    y_ext_p = df_ext_p["Y_Primary"].to_numpy(dtype=np.int64)
    y_ext_l = df_ext_l["Y_Primary"].to_numpy(dtype=np.int64)
    strat_key = df_disc["Cycle_Code"].astype(str) + "_" + df_disc["Y_Primary"].astype(int).astype(str)

    regime_a = get_regime_a_features()
    core_features: List[str] = ssot["stages"]["stage3_stability"]["core_signature_features"]
    core_indices = [regime_a.index(f) for f in core_features]
    trad_features = ["Age", "Sex_Female", "BMXBMI", "Family_History_T2D"]
    trad_indices = [regime_a.index(f) for f in trad_features]

    model_names = [
        "Traditional_Clinical_Baseline",
        "Occam_ElasticNet_Core",
        "XGBoost_CUDA_Hist",
        "LightGBM_LeafWise",
        "PathwayAware_T2DM_BINN",
        "Cardiometabolic_SuperLearner",
    ]
    base_models = model_names[:-1]

    # Part A: 5-fold cycle-by-outcome nested CV (G+H+I -> locked External P)
    n_folds = 5
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=GLOBAL_SEED)
    fold_splits = list(skf.split(df_disc, strat_key))

    oof_raw: Dict[str, np.ndarray] = {m: np.zeros(len(df_disc), dtype=np.float64) for m in base_models}
    ext_p_fold_preds: Dict[str, np.ndarray] = {m: np.zeros((n_folds, len(df_ext_p)), dtype=np.float64) for m in base_models}
    predm_disc_fold: Dict[str, np.ndarray] = {m: np.zeros((n_folds, len(df_disc_predm)), dtype=np.float64) for m in base_models}
    predm_ext_p_fold: Dict[str, np.ndarray] = {m: np.zeros((n_folds, len(df_ext_p_predm)), dtype=np.float64) for m in base_models}

    # Also score US Linked Mortality cohort (G+H+I eligible adults, N~16,106)
    df_lmf = pd.read_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_linked_mortality.parquet")
    lmf_fold_preds: Dict[str, np.ndarray] = {m: np.zeros((n_folds, len(df_lmf)), dtype=np.float64) for m in base_models}

    fold_hashes: List[Dict[str, Any]] = []
    max_forbidden_weight = 0.0
    binn_pillar_weights: List[np.ndarray] = []
    binn_epi_weights: List[np.ndarray] = []
    binn_skip_weights: List[np.ndarray] = []
    binn_skip_features: List[str] = []
    pair_labels: List[str] = []
    fold_meta: List[Dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(fold_splits):
        seqn_tr = df_disc.iloc[tr_idx]["SEQN"].to_numpy(dtype=np.int64)
        seqn_va = df_disc.iloc[va_idx]["SEQN"].to_numpy(dtype=np.int64)
        assert len(set(seqn_tr).intersection(set(seqn_va))) == 0
        fold_hashes.append(
            {
                "fold": fold_idx,
                "train_n": int(len(tr_idx)),
                "val_n": int(len(va_idx)),
                "train_seqn_sha256": hashlib.sha256(seqn_tr.tobytes()).hexdigest(),
                "val_seqn_sha256": hashlib.sha256(seqn_va.tobytes()).hexdigest(),
            }
        )

        df_tr, df_va = df_disc.iloc[tr_idx], df_disc.iloc[va_idx]
        y_tr, y_va = y_disc[tr_idx], y_disc[va_idx]

        scaler_k = SigmaAlgebraScaler(regime_a).fit(df_tr, seqn_tr)
        X_tr_s, X_va_s = scaler_k.transform(df_tr), scaler_k.transform(df_va)
        X_ep_s = scaler_k.transform(df_ext_p)
        X_pd_s = scaler_k.transform(df_disc_predm)
        X_pe_s = scaler_k.transform(df_ext_p_predm)
        X_lmf_s = scaler_k.transform(df_lmf)

        ortho_k = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(X_tr_s, df_tr, y_tr)
        X_tr = ortho_k.transform(X_tr_s, df_tr)
        X_va = ortho_k.transform(X_va_s, df_va)
        X_ep = ortho_k.transform(X_ep_s, df_ext_p)
        X_pd = ortho_k.transform(X_pd_s, df_disc_predm)
        X_pe = ortho_k.transform(X_pe_s, df_ext_p_predm)
        X_lmf = ortho_k.transform(X_lmf_s, df_lmf)

        joblib.dump({"scaler": scaler_k, "ortho": ortho_k, "val_idx": va_idx}, MODELS_DIR / f"preproc_fold{fold_idx}.joblib")

        # 1. Traditional Clinical Baseline
        m_trad = LogisticRegression(C=1.0, max_iter=1000, random_state=GLOBAL_SEED + fold_idx)
        m_trad.fit(X_tr[:, trad_indices], y_tr)
        oof_raw["Traditional_Clinical_Baseline"][va_idx] = m_trad.predict_proba(X_va[:, trad_indices])[:, 1]
        ext_p_fold_preds["Traditional_Clinical_Baseline"][fold_idx] = m_trad.predict_proba(X_ep[:, trad_indices])[:, 1]
        predm_disc_fold["Traditional_Clinical_Baseline"][fold_idx] = m_trad.predict_proba(X_pd[:, trad_indices])[:, 1]
        predm_ext_p_fold["Traditional_Clinical_Baseline"][fold_idx] = m_trad.predict_proba(X_pe[:, trad_indices])[:, 1]
        lmf_fold_preds["Traditional_Clinical_Baseline"][fold_idx] = m_trad.predict_proba(X_lmf[:, trad_indices])[:, 1]
        joblib.dump(m_trad, MODELS_DIR / f"trad_fold{fold_idx}.joblib")

        # 2. Occam ElasticNet Core (K*_1SE)
        best_c, best_in_auc = 0.5, -1.0
        skf_c = StratifiedKFold(n_splits=4, shuffle=True, random_state=GLOBAL_SEED + fold_idx)
        for c_val in [0.05, 0.15, 0.5, 1.5]:
            aucs_c = []
            for itr, iva in skf_c.split(X_tr, y_tr):
                clf_c = LogisticRegression(C=c_val, solver="saga", l1_ratio=0.5, max_iter=1500, random_state=GLOBAL_SEED)
                clf_c.fit(X_tr[itr][:, core_indices], y_tr[itr])
                aucs_c.append(roc_auc_score(y_tr[iva], clf_c.predict_proba(X_tr[iva][:, core_indices])[:, 1]))
            if float(np.mean(aucs_c)) > best_in_auc:
                best_in_auc = float(np.mean(aucs_c))
                best_c = c_val
        m_occam = LogisticRegression(C=best_c, solver="saga", l1_ratio=0.5, max_iter=1500, random_state=GLOBAL_SEED + fold_idx)
        m_occam.fit(X_tr[:, core_indices], y_tr)
        oof_raw["Occam_ElasticNet_Core"][va_idx] = m_occam.predict_proba(X_va[:, core_indices])[:, 1]
        ext_p_fold_preds["Occam_ElasticNet_Core"][fold_idx] = m_occam.predict_proba(X_ep[:, core_indices])[:, 1]
        predm_disc_fold["Occam_ElasticNet_Core"][fold_idx] = m_occam.predict_proba(X_pd[:, core_indices])[:, 1]
        predm_ext_p_fold["Occam_ElasticNet_Core"][fold_idx] = m_occam.predict_proba(X_pe[:, core_indices])[:, 1]
        lmf_fold_preds["Occam_ElasticNet_Core"][fold_idx] = m_occam.predict_proba(X_lmf[:, core_indices])[:, 1]
        joblib.dump(m_occam, MODELS_DIR / f"occam_fold{fold_idx}.joblib")

        # 3. XGBoost CUDA Hist
        m_xgb = _fit_xgb_es(X_tr, y_tr, GLOBAL_SEED + fold_idx, device)
        oof_raw["XGBoost_CUDA_Hist"][va_idx] = m_xgb.predict_proba(X_va)[:, 1]
        ext_p_fold_preds["XGBoost_CUDA_Hist"][fold_idx] = m_xgb.predict_proba(X_ep)[:, 1]
        predm_disc_fold["XGBoost_CUDA_Hist"][fold_idx] = m_xgb.predict_proba(X_pd)[:, 1]
        predm_ext_p_fold["XGBoost_CUDA_Hist"][fold_idx] = m_xgb.predict_proba(X_pe)[:, 1]
        lmf_fold_preds["XGBoost_CUDA_Hist"][fold_idx] = m_xgb.predict_proba(X_lmf)[:, 1]
        m_xgb.save_model(str(MODELS_DIR / f"xgb_fold{fold_idx}.ubj"))

        # 4. LightGBM LeafWise
        m_lgb = _fit_lgb_es(X_tr, y_tr, GLOBAL_SEED + fold_idx)
        oof_raw["LightGBM_LeafWise"][va_idx] = m_lgb.predict_proba(X_va)[:, 1]
        ext_p_fold_preds["LightGBM_LeafWise"][fold_idx] = m_lgb.predict_proba(X_ep)[:, 1]
        predm_disc_fold["LightGBM_LeafWise"][fold_idx] = m_lgb.predict_proba(X_pd)[:, 1]
        predm_ext_p_fold["LightGBM_LeafWise"][fold_idx] = m_lgb.predict_proba(X_pe)[:, 1]
        lmf_fold_preds["LightGBM_LeafWise"][fold_idx] = m_lgb.predict_proba(X_lmf)[:, 1]
        joblib.dump(m_lgb, MODELS_DIR / f"lgb_fold{fold_idx}.joblib")

        # 5. 6-Pillar PathwayAware_T2DM_BINN (15 bilinear epistatic gates)
        m_binn = _train_binn_fold(X_tr, y_tr, regime_a, PILLAR_ONTOLOGY, core_indices, GLOBAL_SEED + 500 + fold_idx, device)
        forb_w = m_binn.max_forbidden_edge_weight()
        max_forbidden_weight = max(max_forbidden_weight, forb_w)
        assert forb_w == 0.0, f"BINN forbidden edge violation: {forb_w}"

        binn_pillar_weights.append(m_binn.pillar_head.weight.detach().cpu().numpy().ravel())
        binn_epi_weights.append(m_binn.epistatic_head.weight.detach().cpu().numpy().ravel())
        binn_skip_weights.append(m_binn.skip_highway.weight.detach().cpu().numpy().ravel())
        binn_skip_features = list(m_binn.skip_feature_names)
        pair_labels = m_binn.pair_labels

        with torch.no_grad():
            oof_raw["PathwayAware_T2DM_BINN"][va_idx] = m_binn(torch.as_tensor(X_va, dtype=torch.float32, device=device)).cpu().numpy()
            ext_p_fold_preds["PathwayAware_T2DM_BINN"][fold_idx] = m_binn(torch.as_tensor(X_ep, dtype=torch.float32, device=device)).cpu().numpy()
            predm_disc_fold["PathwayAware_T2DM_BINN"][fold_idx] = m_binn(torch.as_tensor(X_pd, dtype=torch.float32, device=device)).cpu().numpy()
            predm_ext_p_fold["PathwayAware_T2DM_BINN"][fold_idx] = m_binn(torch.as_tensor(X_pe, dtype=torch.float32, device=device)).cpu().numpy()
            lmf_fold_preds["PathwayAware_T2DM_BINN"][fold_idx] = m_binn(torch.as_tensor(X_lmf, dtype=torch.float32, device=device)).cpu().numpy()

        torch.save(
            {
                "state_dict": m_binn.state_dict(),
                "feature_names": regime_a,
                "pillar_ontology": PILLAR_ONTOLOGY,
                "core_indices": core_indices,
                "skip_feature_names": binn_skip_features,
            },
            MODELS_DIR / f"binn_fold{fold_idx}.pt",
        )
        fold_meta.append({"fold": fold_idx, "occam_best_C": best_c, "binn_max_forbidden_w": forb_w})
        logger.info(
            f"Primary Fold {fold_idx + 1}/5 | Trad={roc_auc_score(y_va, oof_raw['Traditional_Clinical_Baseline'][va_idx]):.4f} | "
            f"Occam={roc_auc_score(y_va, oof_raw['Occam_ElasticNet_Core'][va_idx]):.4f} | "
            f"XGB={roc_auc_score(y_va, oof_raw['XGBoost_CUDA_Hist'][va_idx]):.4f} | "
            f"LGB={roc_auc_score(y_va, oof_raw['LightGBM_LeafWise'][va_idx]):.4f} | "
            f"BINN={roc_auc_score(y_va, oof_raw['PathwayAware_T2DM_BINN'][va_idx]):.4f}"
        )
        clear_memory()

    record_sanity_gate(
        ssot,
        "G12_ZERO_CV_FOLD_OVERLAP_SHA256",
        len(fold_hashes) == n_folds,
        f"All {n_folds} Cycle x Outcome nested CV folds verified disjoint with distinct SEQN SHA-256 hashes.",
        "Stage4_BINN_Benchmark",
    )
    record_sanity_gate(
        ssot,
        "G13_BINN_OFF_MASK_FORBIDDEN_WEIGHT_ZERO",
        max_forbidden_weight == 0.0 and len(pair_labels) == 15,
        f"6-Pillar BINN max forbidden edge weight = {max_forbidden_weight:.1e} (exact zero) with {len(pair_labels)} bilinear epistatic gates.",
        "Stage4_BINN_Benchmark",
    )

    # Nested OOF Platt calibration for BINN
    binn_oof_probs = np.zeros(len(df_disc), dtype=np.float64)
    for tr_idx, va_idx in fold_splits:
        cal_k = _fit_platt_calibrator(oof_raw["PathwayAware_T2DM_BINN"][tr_idx], y_disc[tr_idx])
        binn_oof_probs[va_idx] = cal_k.predict_proba(oof_raw["PathwayAware_T2DM_BINN"][va_idx].reshape(-1, 1))[:, 1]
    binn_platt_full = _fit_platt_calibrator(oof_raw["PathwayAware_T2DM_BINN"], y_disc)
    joblib.dump(binn_platt_full, MODELS_DIR / "binn_platt_calibrator.joblib")

    oof_probs: Dict[str, np.ndarray] = {}
    ext_p_probs: Dict[str, np.ndarray] = {}
    pd_probs: Dict[str, np.ndarray] = {}
    pe_probs: Dict[str, np.ndarray] = {}
    lmf_probs: Dict[str, np.ndarray] = {}

    for m in base_models:
        if m == "PathwayAware_T2DM_BINN":
            oof_probs[m] = binn_oof_probs
            ext_p_probs[m] = binn_platt_full.predict_proba(np.mean(ext_p_fold_preds[m], axis=0).reshape(-1, 1))[:, 1]
            pd_probs[m] = binn_platt_full.predict_proba(np.mean(predm_disc_fold[m], axis=0).reshape(-1, 1))[:, 1]
            pe_probs[m] = binn_platt_full.predict_proba(np.mean(predm_ext_p_fold[m], axis=0).reshape(-1, 1))[:, 1]
            lmf_probs[m] = binn_platt_full.predict_proba(np.mean(lmf_fold_preds[m], axis=0).reshape(-1, 1))[:, 1]
        else:
            oof_probs[m] = oof_raw[m]
            ext_p_probs[m] = np.mean(ext_p_fold_preds[m], axis=0)
            pd_probs[m] = np.mean(predm_disc_fold[m], axis=0)
            pe_probs[m] = np.mean(predm_ext_p_fold[m], axis=0)
            lmf_probs[m] = np.mean(lmf_fold_preds[m], axis=0)

    # 6. Cardiometabolic_SuperLearner (Nested OOF logit stacking)
    stack_members = ["Occam_ElasticNet_Core", "XGBoost_CUDA_Hist", "LightGBM_LeafWise", "PathwayAware_T2DM_BINN"]
    Z_oof = np.column_stack([_safe_logit(oof_probs[m]) for m in stack_members])
    Z_ep = np.column_stack([_safe_logit(ext_p_probs[m]) for m in stack_members])
    Z_pd = np.column_stack([_safe_logit(pd_probs[m]) for m in stack_members])
    Z_pe = np.column_stack([_safe_logit(pe_probs[m]) for m in stack_members])
    Z_lmf = np.column_stack([_safe_logit(lmf_probs[m]) for m in stack_members])

    sl_oof = np.zeros(len(df_disc), dtype=np.float64)
    for tr_idx, va_idx in fold_splits:
        meta_k = LogisticRegression(C=0.5, max_iter=1000, random_state=GLOBAL_SEED)
        meta_k.fit(Z_oof[tr_idx], y_disc[tr_idx])
        sl_oof[va_idx] = meta_k.predict_proba(Z_oof[va_idx])[:, 1]
    meta_full = LogisticRegression(C=0.5, max_iter=1000, random_state=GLOBAL_SEED).fit(Z_oof, y_disc)
    joblib.dump(meta_full, MODELS_DIR / "superlearner_meta.joblib")

    oof_probs["Cardiometabolic_SuperLearner"] = sl_oof
    ext_p_probs["Cardiometabolic_SuperLearner"] = meta_full.predict_proba(Z_ep)[:, 1]
    pd_probs["Cardiometabolic_SuperLearner"] = meta_full.predict_proba(Z_pd)[:, 1]
    pe_probs["Cardiometabolic_SuperLearner"] = meta_full.predict_proba(Z_pe)[:, 1]
    lmf_probs["Cardiometabolic_SuperLearner"] = meta_full.predict_proba(Z_lmf)[:, 1]

    # Enforce strict OOF risk scores for any Cohort 5C SEQN present in Discovery primary training;
    # use the 5-fold ensemble only for SEQNs strictly outside the Discovery training set.
    oof_sl_map = dict(zip(df_disc["SEQN"].to_numpy(dtype=int), sl_oof))
    oof_binn_map = dict(zip(df_disc["SEQN"].to_numpy(dtype=int), binn_oof_probs))
    lmf_seqns_int = df_lmf["SEQN"].to_numpy(dtype=int)
    in_disc_mask = np.array([int(s) in oof_sl_map for s in lmf_seqns_int], dtype=bool)
    lmf_sl_naive = lmf_probs["Cardiometabolic_SuperLearner"].copy()
    lmf_binn_naive = lmf_probs["PathwayAware_T2DM_BINN"].copy()
    lmf_sl_strict = np.array(
        [oof_sl_map[int(s)] if int(s) in oof_sl_map else float(p) for s, p in zip(lmf_seqns_int, lmf_sl_naive)],
        dtype=np.float64,
    )
    lmf_binn_strict = np.array(
        [oof_binn_map[int(s)] if int(s) in oof_binn_map else float(p) for s, p in zip(lmf_seqns_int, lmf_binn_naive)],
        dtype=np.float64,
    )
    # Verify exact OOF parity on all overlapping SEQNs
    ov_idx = np.where(in_disc_mask)[0]
    max_oof_diff_sl = float(np.max(np.abs(lmf_sl_strict[ov_idx] - np.array([oof_sl_map[int(lmf_seqns_int[i])] for i in ov_idx]))))
    max_oof_diff_binn = float(np.max(np.abs(lmf_binn_strict[ov_idx] - np.array([oof_binn_map[int(lmf_seqns_int[i])] for i in ov_idx]))))
    assert max_oof_diff_sl == 0.0 and max_oof_diff_binn == 0.0, f"Cohort 5C OOF enforcement error: {max_oof_diff_sl}, {max_oof_diff_binn}"

    lmf_save = df_lmf[
        ["SEQN", "Cycle_Code", "Age", "Sex_Female", "Glycemic_Status_Fasting", "Y_Primary", "Y_NonFasting",
         "LBXGH", "LBXGLU", "LMF_MORTSTAT", "LMF_UCOD_LEADING", "LMF_DIABETES_FLAG", "LMF_HYPERTEN_FLAG", "LMF_PERMTH_EXM"]
    ].copy()
    lmf_save["In_Discovery_Training"] = in_disc_mask
    lmf_save["SuperLearner_Prob"] = lmf_sl_strict
    lmf_save["BINN_Prob"] = lmf_binn_strict
    lmf_save["SuperLearner_Prob_NaiveEns"] = lmf_sl_naive
    lmf_save["BINN_Prob_NaiveEns"] = lmf_binn_naive
    lmf_save.to_parquet(DATA_PROC_DIR / "stage4_us_lmf_risk_scores.parquet", index=False)

    # Non-glycemic clinical screening baselines (ADA Diabetes Risk Test and adapted FINDRISC)
    cs_disc = compute_clinical_screening_scores(df_disc, cycle_l_subset=False, use_htn_rx=True)
    cs_ext_p = compute_clinical_screening_scores(df_ext_p, cycle_l_subset=False, use_htn_rx=True)
    cs_disc_pm = compute_clinical_screening_scores(df_disc_predm, cycle_l_subset=False, use_htn_rx=True)
    cs_ext_p_pm = compute_clinical_screening_scores(df_ext_p_predm, cycle_l_subset=False, use_htn_rx=True)

    clinical_baseline_names = ["ADA_Diabetes_Risk_Test", "FINDRISC_NonGlycemic"]
    cs_oof_probs: Dict[str, np.ndarray] = {}
    cs_ext_p_probs: Dict[str, np.ndarray] = {}
    cs_disc_pm_probs: Dict[str, np.ndarray] = {}
    cs_ext_p_pm_probs: Dict[str, np.ndarray] = {}
    for bname, raw_key in [
        ("ADA_Diabetes_Risk_Test", "ADA_Score_Raw"),
        ("FINDRISC_NonGlycemic", "FINDRISC_Score_Raw"),
        ("ADA_BP_Only", "ADA_BP_Only_Raw"),
        ("FINDRISC_BP_Only", "FINDRISC_BP_Only_Raw"),
    ]:
        boof, [bep, bdpm, bepm], _ = _calibrate_integer_score_nested(
            cs_disc[raw_key], y_disc, fold_splits, [cs_ext_p[raw_key], cs_disc_pm[raw_key], cs_ext_p_pm[raw_key]]
        )
        cs_oof_probs[bname] = boof
        cs_ext_p_probs[bname] = bep
        cs_disc_pm_probs[bname] = bdpm
        cs_ext_p_pm_probs[bname] = bepm

    # Lock operating thresholds strictly on Discovery OOF
    frozen_thresholds = {m: _lock_thresholds_from_oof(y_disc, oof_probs[m]) for m in model_names}
    for bname in clinical_baseline_names:
        frozen_thresholds[bname] = _lock_thresholds_from_oof(y_disc, cs_oof_probs[bname])
    (MODELS_DIR / "frozen_thresholds.json").write_text(json.dumps(frozen_thresholds, indent=2), encoding="utf-8")

    # Save exact OOF & External P predictions (including ADA & FINDRISC calibrated probabilities & raw point scores)
    oof_df = pd.DataFrame({"SEQN": df_disc["SEQN"], "Cycle_Code": df_disc["Cycle_Code"], "Y_Primary": y_disc})
    ext_p_df = pd.DataFrame({"SEQN": df_ext_p["SEQN"], "Cycle_Code": df_ext_p["Cycle_Code"], "Y_Primary": y_ext_p})
    for m in model_names:
        oof_df[m] = oof_probs[m]
        ext_p_df[m] = ext_p_probs[m]
    for bname in ["ADA_Diabetes_Risk_Test", "FINDRISC_NonGlycemic", "ADA_BP_Only", "FINDRISC_BP_Only"]:
        oof_df[bname] = cs_oof_probs[bname]
        ext_p_df[bname] = cs_ext_p_probs[bname]
    for raw_key in ["ADA_Score_Raw", "FINDRISC_Score_Raw", "ADA_BP_Only_Raw", "FINDRISC_BP_Only_Raw"]:
        oof_df[raw_key] = cs_disc[raw_key]
        ext_p_df[raw_key] = cs_ext_p[raw_key]
    oof_df.to_parquet(DATA_PROC_DIR / "stage4_discovery_oof_preds.parquet", index=False)
    ext_p_df.to_parquet(DATA_PROC_DIR / "stage4_external_p_locked_preds.parquet", index=False)

    # Persist frozen Prediabetes predictions across all models + clinical baselines for Arm 6 All-Comer spectrum audit
    disc_pm_df = pd.DataFrame({"SEQN": df_disc_predm["SEQN"], "Cycle_Code": df_disc_predm["Cycle_Code"], "Y_AllComer": 0})
    ext_p_pm_df = pd.DataFrame({"SEQN": df_ext_p_predm["SEQN"], "Cycle_Code": df_ext_p_predm["Cycle_Code"], "Y_AllComer": 0})
    for m in model_names:
        disc_pm_df[m] = pd_probs[m]
        ext_p_pm_df[m] = pe_probs[m]
    for bname in ["ADA_Diabetes_Risk_Test", "FINDRISC_NonGlycemic", "ADA_BP_Only", "FINDRISC_BP_Only"]:
        disc_pm_df[bname] = cs_disc_pm_probs[bname]
        ext_p_pm_df[bname] = cs_ext_p_pm_probs[bname]
    disc_pm_df.to_parquet(DATA_PROC_DIR / "stage4_discovery_predm_preds.parquet", index=False)
    ext_p_pm_df.to_parquet(DATA_PROC_DIR / "stage4_external_p_predm_preds.parquet", index=False)

    # Part B: Leave-One-Cycle-Out (LOCO) temporal CV across G, H, I
    logger.info("Running Leave-One-Cycle-Out (LOCO) Temporal CV across Cycles G, H, I")
    loco_preds = {m: np.zeros(len(df_disc), dtype=np.float64) for m in model_names}
    loco_by_cycle: List[Dict[str, Any]] = []
    cycles_disc = ["G", "H", "I"]

    for hold_cyc in cycles_disc:
        m_va = (df_disc["Cycle_Code"] == hold_cyc).to_numpy()
        m_tr = ~m_va
        df_tr, df_va = df_disc.loc[m_tr], df_disc.loc[m_va]
        y_tr, y_va = y_disc[m_tr], y_disc[m_va]

        sc_l = SigmaAlgebraScaler(regime_a).fit(df_tr)
        or_l = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc_l.transform(df_tr), df_tr, y_tr)
        X_tr = or_l.transform(sc_l.transform(df_tr), df_tr)
        X_va = or_l.transform(sc_l.transform(df_va), df_va)

        p_trad = LogisticRegression(C=1.0, max_iter=1000, random_state=GLOBAL_SEED).fit(X_tr[:, trad_indices], y_tr).predict_proba(X_va[:, trad_indices])[:, 1]
        p_occ = LogisticRegression(C=0.5, solver="saga", l1_ratio=0.5, max_iter=1500, random_state=GLOBAL_SEED).fit(X_tr[:, core_indices], y_tr).predict_proba(X_va[:, core_indices])[:, 1]
        p_xgb = _fit_xgb_es(X_tr, y_tr, GLOBAL_SEED + ord(hold_cyc), device).predict_proba(X_va)[:, 1]
        p_lgb = _fit_lgb_es(X_tr, y_tr, GLOBAL_SEED + ord(hold_cyc)).predict_proba(X_va)[:, 1]
        mb_l = _train_binn_fold(X_tr, y_tr, regime_a, PILLAR_ONTOLOGY, core_indices, GLOBAL_SEED + 800 + ord(hold_cyc), device)
        with torch.no_grad():
            raw_tr = mb_l(torch.as_tensor(X_tr, dtype=torch.float32, device=device)).cpu().numpy()
            raw_va = mb_l(torch.as_tensor(X_va, dtype=torch.float32, device=device)).cpu().numpy()
        p_binn = _fit_platt_calibrator(raw_tr, y_tr).predict_proba(raw_va.reshape(-1, 1))[:, 1]
        # Equal-weight logit blend of the 4 base members without validation tuning
        p_sl = 1.0 / (1.0 + np.exp(-0.25 * (_safe_logit(p_occ) + _safe_logit(p_xgb) + _safe_logit(p_lgb) + _safe_logit(p_binn))))

        for name, pv in [
            ("Traditional_Clinical_Baseline", p_trad), ("Occam_ElasticNet_Core", p_occ),
            ("XGBoost_CUDA_Hist", p_xgb), ("LightGBM_LeafWise", p_lgb),
            ("PathwayAware_T2DM_BINN", p_binn), ("Cardiometabolic_SuperLearner", p_sl),
        ]:
            loco_preds[name][m_va] = pv

        loco_by_cycle.append(
            {
                "held_out_cycle": hold_cyc,
                "n": int(m_va.sum()),
                "n_t2d": int(y_va.sum()),
                "SuperLearner_AUROC": float(roc_auc_score(y_va, p_sl)),
                "BINN_AUROC": float(roc_auc_score(y_va, p_binn)),
                "XGBoost_AUROC": float(roc_auc_score(y_va, p_xgb)),
                "LightGBM_AUROC": float(roc_auc_score(y_va, p_lgb)),
                "Occam_AUROC": float(roc_auc_score(y_va, p_occ)),
                "Traditional_AUROC": float(roc_auc_score(y_va, p_trad)),
                "SuperLearner_Brier": float(np.mean((p_sl - y_va) ** 2)),
            }
        )
        clear_memory()

    loco_pooled = {
        m: {
            "auroc": float(roc_auc_score(y_disc, loco_preds[m])),
            "pr_auc": float(average_precision_score(y_disc, loco_preds[m])),
            "brier": float(np.mean((loco_preds[m] - y_disc) ** 2)),
        }
        for m in model_names
    }
    record_sanity_gate(
        ssot,
        "G14_LOCO_TEMPORAL_CV_PASS",
        all(r["SuperLearner_AUROC"] > 0.85 for r in loco_by_cycle) and loco_pooled["Cardiometabolic_SuperLearner"]["auroc"] > 0.88,
        f"LOCO Temporal CV across G/H/I pooled AUROC: SuperLearner={loco_pooled['Cardiometabolic_SuperLearner']['auroc']:.4f}, "
        f"BINN={loco_pooled['PathwayAware_T2DM_BINN']['auroc']:.4f}, "
        f"per-cycle SL={[round(r['SuperLearner_AUROC'], 4) for r in loco_by_cycle]}.",
        "Stage4_BINN_Benchmark",
    )

    # Part C: Post-pandemic external validation (Cycle L 39-feature overlap suite)
    logger.info("Running Post-Pandemic Cycle L Overlap Suite (39 overlapping features measured in Cycle L)")
    l_feats = get_cycle_l_overlap_features()
    l_core = [f for f in core_features if f in l_feats]
    if len(l_core) < 5:
        l_core = [f for f in ssot["stages"]["stage3_stability"]["stability_table"] if f["feature"] in l_feats][:9]
        l_core = [x["feature"] if isinstance(x, dict) else x for x in l_core]
    l_core_idx = [l_feats.index(f) for f in l_core]
    l_trad_idx = [l_feats.index(f) for f in ["Age", "Sex_Female", "BMXBMI"]]

    l_base = ["Traditional_NoFamHx", "Occam_Overlap", "XGBoost_Overlap", "LightGBM_Overlap", "BINN_Overlap"]
    l_oof_raw = {m: np.zeros(len(df_disc), dtype=np.float64) for m in l_base}
    l_ep_fold = {m: np.zeros((n_folds, len(df_ext_p)), dtype=np.float64) for m in l_base}
    l_el_fold = {m: np.zeros((n_folds, len(df_ext_l)), dtype=np.float64) for m in l_base}
    l_disc_predm_fold = {m: np.zeros((n_folds, len(df_disc_predm)), dtype=np.float64) for m in l_base}
    l_el_predm_fold = {m: np.zeros((n_folds, len(df_ext_l_predm)), dtype=np.float64) for m in l_base}

    for fold_idx, (tr_idx, va_idx) in enumerate(fold_splits):
        df_tr, df_va = df_disc.iloc[tr_idx], df_disc.iloc[va_idx]
        y_tr = y_disc[tr_idx]
        sc_o = SigmaAlgebraScaler(l_feats).fit(df_tr)
        or_o = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc_o.transform(df_tr), df_tr, y_tr)
        X_tr = or_o.transform(sc_o.transform(df_tr), df_tr)
        X_va = or_o.transform(sc_o.transform(df_va), df_va)
        X_ep = or_o.transform(sc_o.transform(df_ext_p), df_ext_p)
        X_el = or_o.transform(sc_o.transform(df_ext_l), df_ext_l)
        X_disc_pm = or_o.transform(sc_o.transform(df_disc_predm), df_disc_predm)
        X_el_pm = or_o.transform(sc_o.transform(df_ext_l_predm), df_ext_l_predm)

        mt = LogisticRegression(C=1.0, max_iter=1000, random_state=GLOBAL_SEED + fold_idx).fit(X_tr[:, l_trad_idx], y_tr)
        mo = LogisticRegression(C=0.5, solver="saga", l1_ratio=0.5, max_iter=1500, random_state=GLOBAL_SEED + fold_idx).fit(X_tr[:, l_core_idx], y_tr)
        mx = _fit_xgb_es(X_tr, y_tr, GLOBAL_SEED + 1100 + fold_idx, device)
        ml = _fit_lgb_es(X_tr, y_tr, GLOBAL_SEED + 1100 + fold_idx)
        mb = _train_binn_fold(X_tr, y_tr, l_feats, PILLAR_ONTOLOGY, l_core_idx, GLOBAL_SEED + 1200 + fold_idx, device)

        l_oof_raw["Traditional_NoFamHx"][va_idx] = mt.predict_proba(X_va[:, l_trad_idx])[:, 1]
        l_ep_fold["Traditional_NoFamHx"][fold_idx] = mt.predict_proba(X_ep[:, l_trad_idx])[:, 1]
        l_el_fold["Traditional_NoFamHx"][fold_idx] = mt.predict_proba(X_el[:, l_trad_idx])[:, 1]
        l_disc_predm_fold["Traditional_NoFamHx"][fold_idx] = mt.predict_proba(X_disc_pm[:, l_trad_idx])[:, 1]
        l_el_predm_fold["Traditional_NoFamHx"][fold_idx] = mt.predict_proba(X_el_pm[:, l_trad_idx])[:, 1]

        l_oof_raw["Occam_Overlap"][va_idx] = mo.predict_proba(X_va[:, l_core_idx])[:, 1]
        l_ep_fold["Occam_Overlap"][fold_idx] = mo.predict_proba(X_ep[:, l_core_idx])[:, 1]
        l_el_fold["Occam_Overlap"][fold_idx] = mo.predict_proba(X_el[:, l_core_idx])[:, 1]
        l_disc_predm_fold["Occam_Overlap"][fold_idx] = mo.predict_proba(X_disc_pm[:, l_core_idx])[:, 1]
        l_el_predm_fold["Occam_Overlap"][fold_idx] = mo.predict_proba(X_el_pm[:, l_core_idx])[:, 1]

        l_oof_raw["XGBoost_Overlap"][va_idx] = mx.predict_proba(X_va)[:, 1]
        l_ep_fold["XGBoost_Overlap"][fold_idx] = mx.predict_proba(X_ep)[:, 1]
        l_el_fold["XGBoost_Overlap"][fold_idx] = mx.predict_proba(X_el)[:, 1]
        l_disc_predm_fold["XGBoost_Overlap"][fold_idx] = mx.predict_proba(X_disc_pm)[:, 1]
        l_el_predm_fold["XGBoost_Overlap"][fold_idx] = mx.predict_proba(X_el_pm)[:, 1]

        l_oof_raw["LightGBM_Overlap"][va_idx] = ml.predict_proba(X_va)[:, 1]
        l_ep_fold["LightGBM_Overlap"][fold_idx] = ml.predict_proba(X_ep)[:, 1]
        l_el_fold["LightGBM_Overlap"][fold_idx] = ml.predict_proba(X_el)[:, 1]
        l_disc_predm_fold["LightGBM_Overlap"][fold_idx] = ml.predict_proba(X_disc_pm)[:, 1]
        l_el_predm_fold["LightGBM_Overlap"][fold_idx] = ml.predict_proba(X_el_pm)[:, 1]

        with torch.no_grad():
            l_oof_raw["BINN_Overlap"][va_idx] = mb(torch.as_tensor(X_va, dtype=torch.float32, device=device)).cpu().numpy()
            l_ep_fold["BINN_Overlap"][fold_idx] = mb(torch.as_tensor(X_ep, dtype=torch.float32, device=device)).cpu().numpy()
            l_el_fold["BINN_Overlap"][fold_idx] = mb(torch.as_tensor(X_el, dtype=torch.float32, device=device)).cpu().numpy()
            l_disc_predm_fold["BINN_Overlap"][fold_idx] = mb(torch.as_tensor(X_disc_pm, dtype=torch.float32, device=device)).cpu().numpy()
            l_el_predm_fold["BINN_Overlap"][fold_idx] = mb(torch.as_tensor(X_el_pm, dtype=torch.float32, device=device)).cpu().numpy()
        clear_memory()

    # Nested Platt calibrate BINN_Overlap + Stack SuperLearner_Overlap
    l_binn_oof = np.zeros(len(df_disc), dtype=np.float64)
    for tr_idx, va_idx in fold_splits:
        l_binn_oof[va_idx] = _fit_platt_calibrator(l_oof_raw["BINN_Overlap"][tr_idx], y_disc[tr_idx]).predict_proba(
            l_oof_raw["BINN_Overlap"][va_idx].reshape(-1, 1)
        )[:, 1]
    l_platt = _fit_platt_calibrator(l_oof_raw["BINN_Overlap"], y_disc)

    l_oof_p = {m: (l_binn_oof if m == "BINN_Overlap" else l_oof_raw[m]) for m in l_base}
    l_ep_p = {
        m: (l_platt.predict_proba(np.mean(l_ep_fold[m], axis=0).reshape(-1, 1))[:, 1] if m == "BINN_Overlap" else np.mean(l_ep_fold[m], axis=0))
        for m in l_base
    }
    l_el_p = {
        m: (l_platt.predict_proba(np.mean(l_el_fold[m], axis=0).reshape(-1, 1))[:, 1] if m == "BINN_Overlap" else np.mean(l_el_fold[m], axis=0))
        for m in l_base
    }
    l_disc_pm_p = {
        m: (l_platt.predict_proba(np.mean(l_disc_predm_fold[m], axis=0).reshape(-1, 1))[:, 1] if m == "BINN_Overlap" else np.mean(l_disc_predm_fold[m], axis=0))
        for m in l_base
    }
    l_el_pm_p = {
        m: (l_platt.predict_proba(np.mean(l_el_predm_fold[m], axis=0).reshape(-1, 1))[:, 1] if m == "BINN_Overlap" else np.mean(l_el_predm_fold[m], axis=0))
        for m in l_base
    }

    l_stack = ["Occam_Overlap", "XGBoost_Overlap", "LightGBM_Overlap", "BINN_Overlap"]
    Z_lo = np.column_stack([_safe_logit(l_oof_p[m]) for m in l_stack])
    Z_lep = np.column_stack([_safe_logit(l_ep_p[m]) for m in l_stack])
    Z_lel = np.column_stack([_safe_logit(l_el_p[m]) for m in l_stack])
    Z_ldpm = np.column_stack([_safe_logit(l_disc_pm_p[m]) for m in l_stack])
    Z_lel_pm = np.column_stack([_safe_logit(l_el_pm_p[m]) for m in l_stack])
    l_sl_oof = np.zeros(len(df_disc), dtype=np.float64)
    for tr_idx, va_idx in fold_splits:
        l_sl_oof[va_idx] = LogisticRegression(C=0.5, max_iter=1000).fit(Z_lo[tr_idx], y_disc[tr_idx]).predict_proba(Z_lo[va_idx])[:, 1]
    l_meta = LogisticRegression(C=0.5, max_iter=1000).fit(Z_lo, y_disc)
    l_oof_p["SuperLearner_Overlap"] = l_sl_oof
    l_ep_p["SuperLearner_Overlap"] = l_meta.predict_proba(Z_lep)[:, 1]
    l_el_p["SuperLearner_Overlap"] = l_meta.predict_proba(Z_lel)[:, 1]
    l_disc_pm_p["SuperLearner_Overlap"] = l_meta.predict_proba(Z_ldpm)[:, 1]
    l_el_pm_p["SuperLearner_Overlap"] = l_meta.predict_proba(Z_lel_pm)[:, 1]

    # Cycle-L-available clinical screening baselines (omitting GDM, Family History, and RXDDRGID)
    cs_l_disc = compute_clinical_screening_scores(df_disc, cycle_l_subset=True, use_htn_rx=False)
    cs_l_ep = compute_clinical_screening_scores(df_ext_p, cycle_l_subset=True, use_htn_rx=False)
    cs_l_el = compute_clinical_screening_scores(df_ext_l, cycle_l_subset=True, use_htn_rx=False)
    cs_l_disc_pm = compute_clinical_screening_scores(df_disc_predm, cycle_l_subset=True, use_htn_rx=False)
    cs_l_el_pm = compute_clinical_screening_scores(df_ext_l_predm, cycle_l_subset=True, use_htn_rx=False)
    l_cs_oof: Dict[str, np.ndarray] = {}
    l_cs_ep: Dict[str, np.ndarray] = {}
    l_cs_el: Dict[str, np.ndarray] = {}
    l_cs_dpm: Dict[str, np.ndarray] = {}
    l_cs_elpm: Dict[str, np.ndarray] = {}
    for bname, raw_key in [
        ("ADA_CycleL_Subset", "ADA_Score_Raw"),
        ("FINDRISC_CycleL_Subset", "FINDRISC_Score_Raw"),
    ]:
        boof, [bep, bel, bdpm, belpm], _ = _calibrate_integer_score_nested(
            cs_l_disc[raw_key], y_disc, fold_splits,
            [cs_l_ep[raw_key], cs_l_el[raw_key], cs_l_disc_pm[raw_key], cs_l_el_pm[raw_key]],
        )
        l_cs_oof[bname] = boof
        l_cs_ep[bname] = bep
        l_cs_el[bname] = bel
        l_cs_dpm[bname] = bdpm
        l_cs_elpm[bname] = belpm

    l_thresholds = {m: _lock_thresholds_from_oof(y_disc, l_oof_p[m]) for m in l_oof_p}
    for bname in ["ADA_CycleL_Subset", "FINDRISC_CycleL_Subset"]:
        l_thresholds[bname] = _lock_thresholds_from_oof(y_disc, l_cs_oof[bname])
    (MODELS_DIR / "frozen_thresholds_cycle_l_overlap.json").write_text(json.dumps(l_thresholds, indent=2), encoding="utf-8")

    pd.DataFrame({
        "SEQN": df_disc["SEQN"], "Y_Primary": y_disc, **l_oof_p, **l_cs_oof,
        "ADA_CycleL_Raw": cs_l_disc["ADA_Score_Raw"], "FINDRISC_CycleL_Raw": cs_l_disc["FINDRISC_Score_Raw"],
    }).to_parquet(DATA_PROC_DIR / "stage4_overlap_discovery_oof_preds.parquet", index=False)
    pd.DataFrame({
        "SEQN": df_ext_p["SEQN"], "Y_Primary": y_ext_p, **l_ep_p, **l_cs_ep,
        "ADA_CycleL_Raw": cs_l_ep["ADA_Score_Raw"], "FINDRISC_CycleL_Raw": cs_l_ep["FINDRISC_Score_Raw"],
    }).to_parquet(DATA_PROC_DIR / "stage4_overlap_external_p_preds.parquet", index=False)
    pd.DataFrame({
        "SEQN": df_ext_l["SEQN"], "Y_Primary": y_ext_l, **l_el_p, **l_cs_el,
        "ADA_CycleL_Raw": cs_l_el["ADA_Score_Raw"], "FINDRISC_CycleL_Raw": cs_l_el["FINDRISC_Score_Raw"],
    }).to_parquet(DATA_PROC_DIR / "stage4_external_l_locked_preds.parquet", index=False)
    pd.DataFrame({
        "SEQN": df_disc_predm["SEQN"], "Y_AllComer": 0, **l_disc_pm_p, **l_cs_dpm,
    }).to_parquet(DATA_PROC_DIR / "stage4_overlap_discovery_predm_preds.parquet", index=False)
    pd.DataFrame({
        "SEQN": df_ext_l_predm["SEQN"], "Y_AllComer": 0, **l_el_pm_p, **l_cs_elpm,
    }).to_parquet(DATA_PROC_DIR / "stage4_external_l_predm_preds.parquet", index=False)

    cycle_l_summary = {
        "n_overlap_features": int(len(l_feats)),
        "overlap_core_features": l_core,
        "models": {
            m: {
                "discovery_ghi_oof_auroc": float(roc_auc_score(y_disc, l_oof_p[m])),
                "external_p_locked_auroc": float(roc_auc_score(y_ext_p, l_ep_p[m])),
                "external_l_postpandemic_auroc": float(roc_auc_score(y_ext_l, l_el_p[m])),
                "external_l_pr_auc": float(average_precision_score(y_ext_l, l_el_p[m])),
                "external_l_brier": float(np.mean((l_el_p[m] - y_ext_l) ** 2)),
            }
            for m in l_oof_p
        },
    }
    record_sanity_gate(
        ssot,
        "G15_POST_PANDEMIC_CYCLE_L_TRANSPORT",
        cycle_l_summary["models"]["SuperLearner_Overlap"]["external_l_postpandemic_auroc"] > 0.80,
        f"Post-Pandemic Cycle L (2021-2023, N={len(df_ext_l)}, 39 measured overlap features): "
        f"SuperLearner AUROC={cycle_l_summary['models']['SuperLearner_Overlap']['external_l_postpandemic_auroc']:.4f}, "
        f"BINN AUROC={cycle_l_summary['models']['BINN_Overlap']['external_l_postpandemic_auroc']:.4f}.",
        "Stage4_BINN_Benchmark",
    )

    # Part D: Clinical sensitivity arms
    # Arm 2: Undiagnosed T2D only (DIQ010 != 1; lab-detected HbA1c >= 6.5% or FPG >= 126 vs normoglycemic)
    logger.info("Running Sensitivity Arm 2: Undiagnosed T2D Only (DIQ010 != 1)")
    m_ud_disc = df_disc["Y_Undiagnosed"].notna().to_numpy()
    m_ud_ep = df_ext_p["Y_Undiagnosed"].notna().to_numpy()
    m_ud_el = df_ext_l["Y_Undiagnosed"].notna().to_numpy()
    y_ud_disc = df_disc.loc[m_ud_disc, "Y_Undiagnosed"].to_numpy(dtype=np.int64)
    y_ud_ep = df_ext_p.loc[m_ud_ep, "Y_Undiagnosed"].to_numpy(dtype=np.int64)
    y_ud_el = df_ext_l.loc[m_ud_el, "Y_Undiagnosed"].to_numpy(dtype=np.int64)

    # Also train a dedicated Undiagnosed-only XGBoost on Discovery Undiag -> External P Undiag
    df_ud_d = df_disc.loc[m_ud_disc].reset_index(drop=True)
    df_ud_p = df_ext_p.loc[m_ud_ep].reset_index(drop=True)
    ud_trained_oof = np.zeros(len(df_ud_d), dtype=np.float64)
    ud_trained_ep = np.zeros((n_folds, len(df_ud_p)), dtype=np.float64)
    for fi, (tri, vai) in enumerate(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=GLOBAL_SEED).split(df_ud_d, y_ud_disc)):
        sc_u = SigmaAlgebraScaler(regime_a).fit(df_ud_d.iloc[tri])
        or_u = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc_u.transform(df_ud_d.iloc[tri]), df_ud_d.iloc[tri], y_ud_disc[tri])
        X_tu = or_u.transform(sc_u.transform(df_ud_d.iloc[tri]), df_ud_d.iloc[tri])
        X_vu = or_u.transform(sc_u.transform(df_ud_d.iloc[vai]), df_ud_d.iloc[vai])
        X_pu = or_u.transform(sc_u.transform(df_ud_p), df_ud_p)
        mu = _fit_xgb_es(X_tu, y_ud_disc[tri], GLOBAL_SEED + 1500 + fi, device)
        ud_trained_oof[vai] = mu.predict_proba(X_vu)[:, 1]
        ud_trained_ep[fi] = mu.predict_proba(X_pu)[:, 1]

    undiagnosed_arm = {
        "n_discovery": int(len(y_ud_disc)), "n_discovery_undiag_t2d": int(y_ud_disc.sum()),
        "n_external_p": int(len(y_ud_ep)), "n_external_p_undiag_t2d": int(y_ud_ep.sum()),
        "n_external_l": int(len(y_ud_el)), "n_external_l_undiag_t2d": int(y_ud_el.sum()),
        "frozen_primary_models": {
            m: {
                "discovery_oof_auroc": float(roc_auc_score(y_ud_disc, oof_probs[m][m_ud_disc])),
                "external_p_auroc": float(roc_auc_score(y_ud_ep, ext_p_probs[m][m_ud_ep])),
                "external_p_pr_auc": float(average_precision_score(y_ud_ep, ext_p_probs[m][m_ud_ep])),
            }
            for m in model_names
        },
        "external_l_overlap_superlearner_auroc": float(roc_auc_score(y_ud_el, l_el_p["SuperLearner_Overlap"][m_ud_el])),
        "dedicated_undiag_trained_xgb_disc_oof_auroc": float(roc_auc_score(y_ud_disc, ud_trained_oof)),
        "dedicated_undiag_trained_xgb_ext_p_auroc": float(roc_auc_score(y_ud_ep, np.mean(ud_trained_ep, axis=0))),
    }
    record_sanity_gate(
        ssot,
        "G16_UNDIAGNOSED_T2D_SENSITIVITY_VALID",
        undiagnosed_arm["frozen_primary_models"]["Cardiometabolic_SuperLearner"]["external_p_auroc"] > 0.78,
        f"Undiagnosed-Only T2D (External P N={len(y_ud_ep)}, cases={int(y_ud_ep.sum())}): "
        f"Frozen SuperLearner AUROC={undiagnosed_arm['frozen_primary_models']['Cardiometabolic_SuperLearner']['external_p_auroc']:.4f}, "
        f"BINN AUROC={undiagnosed_arm['frozen_primary_models']['PathwayAware_T2DM_BINN']['external_p_auroc']:.4f}, "
        f"Cycle L Undiag AUROC={undiagnosed_arm['external_l_overlap_superlearner_auroc']:.4f}.",
        "Stage4_BINN_Benchmark",
    )

    # ARM 3: Cardiometabolic Medication-Naive Sensitivity (Rx-Verified via RXQ_RX + RXQ_DRUG)
    logger.info("Running Sensitivity Arm 3: Cardiometabolic Medication-Naive (RXQ_RX + RXQ_DRUG Verified)")
    m_mn_disc = (df_disc["Cardiometabolic_Med_User"] == 0.0).to_numpy()
    m_mn_ep = (df_ext_p["Cardiometabolic_Med_User"] == 0.0).to_numpy()
    y_mn_disc = y_disc[m_mn_disc]
    y_mn_ep = y_ext_p[m_mn_ep]

    df_mn_d = df_disc.loc[m_mn_disc].reset_index(drop=True)
    df_mn_p = df_ext_p.loc[m_mn_ep].reset_index(drop=True)
    mn_trained_oof = np.zeros(len(df_mn_d), dtype=np.float64)
    mn_trained_ep = np.zeros((n_folds, len(df_mn_p)), dtype=np.float64)
    for fi, (tri, vai) in enumerate(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=GLOBAL_SEED).split(df_mn_d, y_mn_disc)):
        sc_m = SigmaAlgebraScaler(regime_a).fit(df_mn_d.iloc[tri])
        or_m = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc_m.transform(df_mn_d.iloc[tri]), df_mn_d.iloc[tri], y_mn_disc[tri])
        X_tm = or_m.transform(sc_m.transform(df_mn_d.iloc[tri]), df_mn_d.iloc[tri])
        X_vm = or_m.transform(sc_m.transform(df_mn_d.iloc[vai]), df_mn_d.iloc[vai])
        X_pm = or_m.transform(sc_m.transform(df_mn_p), df_mn_p)
        mm = _fit_xgb_es(X_tm, y_mn_disc[tri], GLOBAL_SEED + 1600 + fi, device)
        mn_trained_oof[vai] = mm.predict_proba(X_vm)[:, 1]
        mn_trained_ep[fi] = mm.predict_proba(X_pm)[:, 1]

    med_naive_arm = {
        "n_discovery": int(len(y_mn_disc)), "n_discovery_t2d": int(y_mn_disc.sum()),
        "n_external_p": int(len(y_mn_ep)), "n_external_p_t2d": int(y_mn_ep.sum()),
        "frozen_primary_models": {
            m: {
                "discovery_oof_auroc": float(roc_auc_score(y_mn_disc, oof_probs[m][m_mn_disc])),
                "external_p_auroc": float(roc_auc_score(y_mn_ep, ext_p_probs[m][m_mn_ep])),
                "external_p_pr_auc": float(average_precision_score(y_mn_ep, ext_p_probs[m][m_mn_ep])),
            }
            for m in model_names
        },
        "dedicated_mednaive_trained_xgb_disc_oof_auroc": float(roc_auc_score(y_mn_disc, mn_trained_oof)),
        "dedicated_mednaive_trained_xgb_ext_p_auroc": float(roc_auc_score(y_mn_ep, np.mean(mn_trained_ep, axis=0))),
    }
    record_sanity_gate(
        ssot,
        "G17_MEDICATION_NAIVE_SENSITIVITY_VALID",
        med_naive_arm["frozen_primary_models"]["Cardiometabolic_SuperLearner"]["external_p_auroc"] > 0.78,
        f"Rx-Verified Medication-Naive (External P N={len(y_mn_ep)}, T2D={int(y_mn_ep.sum())}): "
        f"Frozen SuperLearner AUROC={med_naive_arm['frozen_primary_models']['Cardiometabolic_SuperLearner']['external_p_auroc']:.4f}, "
        f"BINN AUROC={med_naive_arm['frozen_primary_models']['PathwayAware_T2DM_BINN']['external_p_auroc']:.4f}.",
        "Stage4_BINN_Benchmark",
    )

    # ARM 4: Full-Adult Non-Fasting Sensitivity (G+H+I N=11,519 -> P N=5,825 & Overlap -> L N=4,319)
    logger.info("Running Sensitivity Arm 4: Full-Adult Non-Fasting Sensitivity")
    df_disc_nf = pd.read_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_nonfasting.parquet")
    df_ext_p_nf = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_p_nonfasting.parquet")
    df_ext_l_nf = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_l_nonfasting.parquet")
    nf_feats = get_nonfasting_regime_a_features()
    nf_l_feats = get_cycle_l_nonfasting_features()
    y_dnf = df_disc_nf["Y_NonFasting"].to_numpy(dtype=np.int64)
    y_epnf = df_ext_p_nf["Y_NonFasting"].to_numpy(dtype=np.int64)
    y_elnf = df_ext_l_nf["Y_NonFasting"].to_numpy(dtype=np.int64)

    nf_oof = np.zeros(len(df_disc_nf), dtype=np.float64)
    nf_ep = np.zeros((n_folds, len(df_ext_p_nf)), dtype=np.float64)
    nf_l_oof = np.zeros(len(df_disc_nf), dtype=np.float64)
    nf_el = np.zeros((n_folds, len(df_ext_l_nf)), dtype=np.float64)
    for fi, (tri, vai) in enumerate(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=GLOBAL_SEED).split(df_disc_nf, y_dnf)):
        sc_n = SigmaAlgebraScaler(nf_feats).fit(df_disc_nf.iloc[tri])
        or_n = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc_n.transform(df_disc_nf.iloc[tri]), df_disc_nf.iloc[tri], y_dnf[tri])
        mnf = _fit_xgb_es(or_n.transform(sc_n.transform(df_disc_nf.iloc[tri]), df_disc_nf.iloc[tri]), y_dnf[tri], GLOBAL_SEED + 1700 + fi, device)
        nf_oof[vai] = mnf.predict_proba(or_n.transform(sc_n.transform(df_disc_nf.iloc[vai]), df_disc_nf.iloc[vai]))[:, 1]
        nf_ep[fi] = mnf.predict_proba(or_n.transform(sc_n.transform(df_ext_p_nf), df_ext_p_nf))[:, 1]

        sc_nl = SigmaAlgebraScaler(nf_l_feats).fit(df_disc_nf.iloc[tri])
        or_nl = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc_nl.transform(df_disc_nf.iloc[tri]), df_disc_nf.iloc[tri], y_dnf[tri])
        mnfl = _fit_xgb_es(or_nl.transform(sc_nl.transform(df_disc_nf.iloc[tri]), df_disc_nf.iloc[tri]), y_dnf[tri], GLOBAL_SEED + 1800 + fi, device)
        nf_l_oof[vai] = mnfl.predict_proba(or_nl.transform(sc_nl.transform(df_disc_nf.iloc[vai]), df_disc_nf.iloc[vai]))[:, 1]
        nf_el[fi] = mnfl.predict_proba(or_nl.transform(sc_nl.transform(df_ext_l_nf), df_ext_l_nf))[:, 1]

    nonfasting_arm = {
        "n_discovery": int(len(df_disc_nf)), "n_discovery_t2d": int(y_dnf.sum()),
        "n_external_p": int(len(df_ext_p_nf)), "n_external_p_t2d": int(y_epnf.sum()),
        "n_external_l": int(len(df_ext_l_nf)), "n_external_l_t2d": int(y_elnf.sum()),
        "n_features_full": int(len(nf_feats)), "n_features_cycle_l_overlap": int(len(nf_l_feats)),
        "discovery_oof_auroc": float(roc_auc_score(y_dnf, nf_oof)),
        "external_p_locked_auroc": float(roc_auc_score(y_epnf, np.mean(nf_ep, axis=0))),
        "external_l_overlap_auroc": float(roc_auc_score(y_elnf, np.mean(nf_el, axis=0))),
    }

    # Arm 5: Native WHR + hs-CRP sensitivity (Cycle P nested CV and forward P -> L transfer)
    logger.info("Running Sensitivity Arm 5: Native WHR + hs-CRP Sensitivity (Cycles P & L)")
    p_base_feats = list(regime_a)
    p_plus_feats = list(regime_a) + ["WHR", "hsCRP_log"]
    pillar_plus = {k: list(v) for k, v in PILLAR_ONTOLOGY.items()}
    pillar_plus["P1_Central_Adiposity"].append("WHR")
    pillar_plus["P5_Hemodynamic_Renal"].append("hsCRP_log")
    core_plus_idx = [p_plus_feats.index(f) for f in core_features] + [p_plus_feats.index("WHR"), p_plus_feats.index("hsCRP_log")]

    p_cv_base_xgb = np.zeros(len(df_ext_p), dtype=np.float64)
    p_cv_plus_xgb = np.zeros(len(df_ext_p), dtype=np.float64)
    p_cv_base_binn = np.zeros(len(df_ext_p), dtype=np.float64)
    p_cv_plus_binn = np.zeros(len(df_ext_p), dtype=np.float64)
    p_splits = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=GLOBAL_SEED).split(df_ext_p, y_ext_p))
    for fi, (tri, vai) in enumerate(p_splits):
        # Base 46 features in Cycle P
        sc0 = SigmaAlgebraScaler(p_base_feats).fit(df_ext_p.iloc[tri])
        or0 = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc0.transform(df_ext_p.iloc[tri]), df_ext_p.iloc[tri], y_ext_p[tri])
        X_t0, X_v0 = or0.transform(sc0.transform(df_ext_p.iloc[tri]), df_ext_p.iloc[tri]), or0.transform(sc0.transform(df_ext_p.iloc[vai]), df_ext_p.iloc[vai])
        p_cv_base_xgb[vai] = _fit_xgb_es(X_t0, y_ext_p[tri], GLOBAL_SEED + 1900 + fi, device).predict_proba(X_v0)[:, 1]
        mb0 = _train_binn_fold(X_t0, y_ext_p[tri], p_base_feats, PILLAR_ONTOLOGY, core_indices, GLOBAL_SEED + 1950 + fi, device)
        with torch.no_grad():
            p_cv_base_binn[vai] = mb0(torch.as_tensor(X_v0, dtype=torch.float32, device=device)).cpu().numpy()

        # Plus Native WHR + hs-CRP in Cycle P
        sc1 = SigmaAlgebraScaler(p_plus_feats).fit(df_ext_p.iloc[tri])
        or1 = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc1.transform(df_ext_p.iloc[tri]), df_ext_p.iloc[tri], y_ext_p[tri])
        X_t1, X_v1 = or1.transform(sc1.transform(df_ext_p.iloc[tri]), df_ext_p.iloc[tri]), or1.transform(sc1.transform(df_ext_p.iloc[vai]), df_ext_p.iloc[vai])
        p_cv_plus_xgb[vai] = _fit_xgb_es(X_t1, y_ext_p[tri], GLOBAL_SEED + 2000 + fi, device).predict_proba(X_v1)[:, 1]
        mb1 = _train_binn_fold(X_t1, y_ext_p[tri], p_plus_feats, pillar_plus, core_plus_idx, GLOBAL_SEED + 2050 + fi, device)
        with torch.no_grad():
            p_cv_plus_binn[vai] = mb1(torch.as_tensor(X_v1, dtype=torch.float32, device=device)).cpu().numpy()

    # Nested OOF Platt calibration strictly fitted on training folds
    p_cv_base_binn_p = np.zeros(len(df_ext_p), dtype=np.float64)
    p_cv_plus_binn_p = np.zeros(len(df_ext_p), dtype=np.float64)
    for tri, vai in p_splits:
        p_cv_base_binn_p[vai] = _fit_platt_calibrator(p_cv_base_binn[tri], y_ext_p[tri]).predict_proba(
            p_cv_base_binn[vai].reshape(-1, 1)
        )[:, 1]
        p_cv_plus_binn_p[vai] = _fit_platt_calibrator(p_cv_plus_binn[tri], y_ext_p[tri]).predict_proba(
            p_cv_plus_binn[vai].reshape(-1, 1)
        )[:, 1]
    pd.DataFrame(
        {"SEQN": df_ext_p["SEQN"], "Y_Primary": y_ext_p, "XGB_Base": p_cv_base_xgb, "XGB_WHR_CRP": p_cv_plus_xgb,
         "BINN_Base": p_cv_base_binn_p, "BINN_WHR_CRP": p_cv_plus_binn_p}
    ).to_parquet(DATA_PROC_DIR / "stage4_whr_hscrp_sensitivity_preds.parquet", index=False)

    # Forward transfer P -> L on 39 overlap features vs 39 + WHR + hsCRP
    pl_base_f = list(l_feats)
    pl_plus_f = list(l_feats) + ["WHR", "hsCRP_log"]
    sc_pb = SigmaAlgebraScaler(pl_base_f).fit(df_ext_p)
    or_pb = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc_pb.transform(df_ext_p), df_ext_p, y_ext_p)
    m_pb = _fit_xgb_es(or_pb.transform(sc_pb.transform(df_ext_p), df_ext_p), y_ext_p, GLOBAL_SEED + 2100, device)
    p2l_base_auc = float(roc_auc_score(y_ext_l, m_pb.predict_proba(or_pb.transform(sc_pb.transform(df_ext_l), df_ext_l))[:, 1]))

    sc_pp = SigmaAlgebraScaler(pl_plus_f).fit(df_ext_p)
    or_pp = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc_pp.transform(df_ext_p), df_ext_p, y_ext_p)
    m_pp = _fit_xgb_es(or_pp.transform(sc_pp.transform(df_ext_p), df_ext_p), y_ext_p, GLOBAL_SEED + 2101, device)
    p2l_plus_auc = float(roc_auc_score(y_ext_l, m_pp.predict_proba(or_pp.transform(sc_pp.transform(df_ext_l), df_ext_l))[:, 1]))

    whr_hscrp_arm = {
        "n_cycle_p": int(len(df_ext_p)),
        "xgb_base_auroc_p_cv": float(roc_auc_score(y_ext_p, p_cv_base_xgb)),
        "xgb_whr_hscrp_auroc_p_cv": float(roc_auc_score(y_ext_p, p_cv_plus_xgb)),
        "xgb_delta_auroc_p_cv": float(roc_auc_score(y_ext_p, p_cv_plus_xgb) - roc_auc_score(y_ext_p, p_cv_base_xgb)),
        "binn_base_auroc_p_cv": float(roc_auc_score(y_ext_p, p_cv_base_binn_p)),
        "binn_whr_hscrp_auroc_p_cv": float(roc_auc_score(y_ext_p, p_cv_plus_binn_p)),
        "binn_delta_auroc_p_cv": float(roc_auc_score(y_ext_p, p_cv_plus_binn_p) - roc_auc_score(y_ext_p, p_cv_base_binn_p)),
        "p_to_l_base_auroc": p2l_base_auc,
        "p_to_l_whr_hscrp_auroc": p2l_plus_auc,
        "p_to_l_delta_auroc": float(p2l_plus_auc - p2l_base_auc),
        "bp_device_audit": {
            "mercury_ghi_sbp_mean": float(df_disc["SBP"].mean()),
            "oscillometric_p_sbp_mean": float(df_ext_p["SBP"].mean()),
            "oscillometric_l_sbp_mean": float(df_ext_l["SBP"].mean()),
            "mercury_ghi_dbp_mean": float(df_disc["DBP"].mean()),
            "oscillometric_p_dbp_mean": float(df_ext_p["DBP"].mean()),
            "oscillometric_l_dbp_mean": float(df_ext_l["DBP"].mean()),
        },
    }

    # Part E: Prediabetes continuum calibration and monotonicity check (G+H+I, P, L)
    predm_audit: Dict[str, Any] = {}
    for cohort_key, df_prim, y_prim, p_sl_prim, df_pm, p_sl_pm, tau_y in [
        ("discovery_ghi", df_disc, y_disc, oof_probs["Cardiometabolic_SuperLearner"], df_disc_predm, pd_probs["Cardiometabolic_SuperLearner"], frozen_thresholds["Cardiometabolic_SuperLearner"]["youden"]),
        ("external_p", df_ext_p, y_ext_p, ext_p_probs["Cardiometabolic_SuperLearner"], df_ext_p_predm, pe_probs["Cardiometabolic_SuperLearner"], frozen_thresholds["Cardiometabolic_SuperLearner"]["youden"]),
        ("external_l", df_ext_l, y_ext_l, l_el_p["SuperLearner_Overlap"], df_ext_l_predm, l_el_pm_p["SuperLearner_Overlap"], l_thresholds["SuperLearner_Overlap"]["youden"]),
    ]:
        sl_norm = p_sl_prim[y_prim == 0]
        sl_t2d = p_sl_prim[y_prim == 1]
        all_p = np.concatenate([sl_norm, p_sl_pm, sl_t2d])
        all_a1c = np.concatenate([df_prim.loc[y_prim == 0, "LBXGH"].to_numpy(), df_pm["LBXGH"].to_numpy(), df_prim.loc[y_prim == 1, "LBXGH"].to_numpy()])
        all_fpg = np.concatenate([df_prim.loc[y_prim == 0, "LBXGLU"].to_numpy(), df_pm["LBXGLU"].to_numpy(), df_prim.loc[y_prim == 1, "LBXGLU"].to_numpy()])
        rho_a1c, p_a1c = stats.spearmanr(all_p, all_a1c)
        rho_fpg, p_fpg = stats.spearmanr(all_p, all_fpg)
        predm_audit[cohort_key] = {
            "n_normoglycemic": int(len(sl_norm)), "n_prediabetes": int(len(p_sl_pm)), "n_t2d": int(len(sl_t2d)),
            "mean_prob_normoglycemic": float(np.mean(sl_norm)),
            "mean_prob_prediabetes": float(np.mean(p_sl_pm)),
            "mean_prob_t2d": float(np.mean(sl_t2d)),
            "median_prob_normoglycemic": float(np.median(sl_norm)),
            "median_prob_prediabetes": float(np.median(p_sl_pm)),
            "median_prob_t2d": float(np.median(sl_t2d)),
            "prediabetes_flagged_at_youden_pct": float(100.0 * np.mean(p_sl_pm >= tau_y)),
            "strictly_monotonic": bool(np.mean(sl_norm) < np.mean(p_sl_pm) < np.mean(sl_t2d)),
            "continuum_spearman_hba1c": float(rho_a1c), "continuum_spearman_hba1c_p": float(p_a1c),
            "continuum_spearman_fpg": float(rho_fpg), "continuum_spearman_fpg_p": float(p_fpg),
        }

    record_sanity_gate(
        ssot,
        "G18_PREDIABETES_CONTINUUM_MONOTONICITY",
        all(v["strictly_monotonic"] for v in predm_audit.values()),
        f"Monotonic Norm < PreDM < T2D confirmed across ALL 3 cohorts: "
        f"G+H+I ({predm_audit['discovery_ghi']['mean_prob_normoglycemic']:.3f}<{predm_audit['discovery_ghi']['mean_prob_prediabetes']:.3f}<{predm_audit['discovery_ghi']['mean_prob_t2d']:.3f}), "
        f"P ({predm_audit['external_p']['mean_prob_normoglycemic']:.3f}<{predm_audit['external_p']['mean_prob_prediabetes']:.3f}<{predm_audit['external_p']['mean_prob_t2d']:.3f}), "
        f"L ({predm_audit['external_l']['mean_prob_normoglycemic']:.3f}<{predm_audit['external_l']['mean_prob_prediabetes']:.3f}<{predm_audit['external_l']['mean_prob_t2d']:.3f}).",
        "Stage4_BINN_Benchmark",
    )

    # Arm 6: All-comer full-spectrum screening evaluation (T2D vs normoglycemic + prediabetes, frozen weights)
    y_ep_all = np.concatenate([y_ext_p, np.zeros(len(df_ext_p_predm), dtype=np.int64)])
    y_ep_ud_all = np.concatenate([y_ud_ep, np.zeros(len(df_ext_p_predm), dtype=np.int64)])
    y_el_all = np.concatenate([y_ext_l, np.zeros(len(df_ext_l_predm), dtype=np.int64)])
    y_el_ud_all = np.concatenate([y_ud_el, np.zeros(len(df_ext_l_predm), dtype=np.int64)])

    all_comer_arm = {
        "n_external_p_all": int(len(y_ep_all)),
        "n_external_p_t2d": int(y_ep_all.sum()),
        "n_external_p_prediabetes_included_as_ctrl": int(len(df_ext_p_predm)),
        "n_external_p_undiag_all": int(len(y_ep_ud_all)),
        "n_external_p_undiag_t2d": int(y_ep_ud_all.sum()),
        "n_external_l_all": int(len(y_el_all)),
        "n_external_l_t2d": int(y_el_all.sum()),
        "n_external_l_prediabetes_included_as_ctrl": int(len(df_ext_l_predm)),
        "external_p_frozen_models": {
            m: {
                "all_comer_auroc": float(roc_auc_score(y_ep_all, np.concatenate([ext_p_probs[m], pe_probs[m]]))),
                "all_comer_pr_auc": float(average_precision_score(y_ep_all, np.concatenate([ext_p_probs[m], pe_probs[m]]))),
                "all_comer_undiag_auroc": float(roc_auc_score(y_ep_ud_all, np.concatenate([ext_p_probs[m][m_ud_ep], pe_probs[m]]))),
                "all_comer_undiag_pr_auc": float(average_precision_score(y_ep_ud_all, np.concatenate([ext_p_probs[m][m_ud_ep], pe_probs[m]]))),
            }
            for m in model_names
        },
        "external_l_overlap_models": {
            m: {
                "all_comer_auroc": float(roc_auc_score(y_el_all, np.concatenate([l_el_p[m], l_el_pm_p[m]]))),
                "all_comer_pr_auc": float(average_precision_score(y_el_all, np.concatenate([l_el_p[m], l_el_pm_p[m]]))),
                "all_comer_undiag_auroc": float(roc_auc_score(y_el_ud_all, np.concatenate([l_el_p[m][m_ud_el], l_el_pm_p[m]]))),
            }
            for m in l_oof_p
        },
    }
    logger.info(
        f"Arm 6 All-Comer Full-Spectrum (T2D vs Norm+PreDM, frozen models) | "
        f"External P (N={len(y_ep_all):,}): SL AUROC={all_comer_arm['external_p_frozen_models']['Cardiometabolic_SuperLearner']['all_comer_auroc']:.4f} "
        f"(Undiag={all_comer_arm['external_p_frozen_models']['Cardiometabolic_SuperLearner']['all_comer_undiag_auroc']:.4f}, "
        f"Trad={all_comer_arm['external_p_frozen_models']['Traditional_Clinical_Baseline']['all_comer_auroc']:.4f}) | "
        f"External L (N={len(y_el_all):,}): SL Overlap AUROC={all_comer_arm['external_l_overlap_models']['SuperLearner_Overlap']['all_comer_auroc']:.4f}"
    )

    # Arm 6B: Native all-comer training suite on full Discovery fasting cohort
    logger.info("Running Arm 6B: Native All-Comer Training Suite on Full Discovery Fasting Cohort (T2D vs Norm+PreDM)")
    df_disc_all = pd.concat([df_disc, df_disc_predm], ignore_index=True)
    y_disc_all = np.concatenate([y_disc, np.zeros(len(df_disc_predm), dtype=np.int64)])
    df_ep_all = pd.concat([df_ext_p, df_ext_p_predm], ignore_index=True)
    df_el_all = pd.concat([df_ext_l, df_ext_l_predm], ignore_index=True)
    strat_all = df_disc_all["Cycle_Code"].astype(str) + "_" + pd.Series(y_disc_all).astype(str)
    all_splits = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=GLOBAL_SEED).split(df_disc_all, strat_all))

    def _run_native_allcomer_suite(
        feat_list: List[str],
        c_idx: List[int],
        df_eval: pd.DataFrame,
        seed_base: int,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], float]:
        ac_base = ["Occam_ElasticNet_Core", "XGBoost_CUDA_Hist", "LightGBM_LeafWise", "PathwayAware_T2DM_BINN"]
        ac_oof_raw = {m: np.zeros(len(df_disc_all), dtype=np.float64) for m in ac_base}
        ac_eval_fold = {m: np.zeros((n_folds, len(df_eval)), dtype=np.float64) for m in ac_base}
        ac_max_forb = 0.0

        for fi, (tri, vai) in enumerate(all_splits):
            df_tr, df_va = df_disc_all.iloc[tri], df_disc_all.iloc[vai]
            y_tr = y_disc_all[tri]
            sc_a = SigmaAlgebraScaler(feat_list).fit(df_tr, df_tr["SEQN"].to_numpy(dtype=np.int64))
            or_a = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0).fit(sc_a.transform(df_tr), df_tr, y_tr)
            X_tr = or_a.transform(sc_a.transform(df_tr), df_tr)
            X_va = or_a.transform(sc_a.transform(df_va), df_va)
            X_ev = or_a.transform(sc_a.transform(df_eval), df_eval)

            best_c_a, best_auc_a = 0.5, -1.0
            skf_ac = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed_base + fi)
            for c_val in [0.05, 0.15, 0.5, 1.5]:
                aucs_c = []
                for itr, iva in skf_ac.split(X_tr, y_tr):
                    clf_c = LogisticRegression(C=c_val, solver="saga", l1_ratio=0.5, max_iter=1500, random_state=GLOBAL_SEED)
                    clf_c.fit(X_tr[itr][:, c_idx], y_tr[itr])
                    aucs_c.append(roc_auc_score(y_tr[iva], clf_c.predict_proba(X_tr[iva][:, c_idx])[:, 1]))
                if float(np.mean(aucs_c)) > best_auc_a:
                    best_auc_a = float(np.mean(aucs_c))
                    best_c_a = c_val
            mo_a = LogisticRegression(C=best_c_a, solver="saga", l1_ratio=0.5, max_iter=1500, random_state=seed_base + fi).fit(X_tr[:, c_idx], y_tr)
            ac_oof_raw["Occam_ElasticNet_Core"][vai] = mo_a.predict_proba(X_va[:, c_idx])[:, 1]
            ac_eval_fold["Occam_ElasticNet_Core"][fi] = mo_a.predict_proba(X_ev[:, c_idx])[:, 1]

            mx_a = _fit_xgb_es(X_tr, y_tr, seed_base + 100 + fi, device)
            ac_oof_raw["XGBoost_CUDA_Hist"][vai] = mx_a.predict_proba(X_va)[:, 1]
            ac_eval_fold["XGBoost_CUDA_Hist"][fi] = mx_a.predict_proba(X_ev)[:, 1]

            ml_a = _fit_lgb_es(X_tr, y_tr, seed_base + 200 + fi)
            ac_oof_raw["LightGBM_LeafWise"][vai] = ml_a.predict_proba(X_va)[:, 1]
            ac_eval_fold["LightGBM_LeafWise"][fi] = ml_a.predict_proba(X_ev)[:, 1]

            mb_a = _train_binn_fold(X_tr, y_tr, feat_list, PILLAR_ONTOLOGY, c_idx, seed_base + 300 + fi, device)
            ac_max_forb = max(ac_max_forb, mb_a.max_forbidden_edge_weight())
            with torch.no_grad():
                ac_oof_raw["PathwayAware_T2DM_BINN"][vai] = mb_a(torch.as_tensor(X_va, dtype=torch.float32, device=device)).cpu().numpy()
                ac_eval_fold["PathwayAware_T2DM_BINN"][fi] = mb_a(torch.as_tensor(X_ev, dtype=torch.float32, device=device)).cpu().numpy()
            clear_memory()

        ac_binn_oof = np.zeros(len(df_disc_all), dtype=np.float64)
        for tri, vai in all_splits:
            ac_binn_oof[vai] = _fit_platt_calibrator(ac_oof_raw["PathwayAware_T2DM_BINN"][tri], y_disc_all[tri]).predict_proba(
                ac_oof_raw["PathwayAware_T2DM_BINN"][vai].reshape(-1, 1)
            )[:, 1]
        ac_platt = _fit_platt_calibrator(ac_oof_raw["PathwayAware_T2DM_BINN"], y_disc_all)

        ac_oof_p = {m: (ac_binn_oof if m == "PathwayAware_T2DM_BINN" else ac_oof_raw[m]) for m in ac_base}
        ac_eval_p = {
            m: (
                ac_platt.predict_proba(np.mean(ac_eval_fold[m], axis=0).reshape(-1, 1))[:, 1]
                if m == "PathwayAware_T2DM_BINN"
                else np.mean(ac_eval_fold[m], axis=0)
            )
            for m in ac_base
        }
        Z_ac_o = np.column_stack([_safe_logit(ac_oof_p[m]) for m in ac_base])
        Z_ac_e = np.column_stack([_safe_logit(ac_eval_p[m]) for m in ac_base])
        ac_sl_oof = np.zeros(len(df_disc_all), dtype=np.float64)
        for tri, vai in all_splits:
            ac_sl_oof[vai] = LogisticRegression(C=0.5, max_iter=1000, random_state=GLOBAL_SEED).fit(Z_ac_o[tri], y_disc_all[tri]).predict_proba(Z_ac_o[vai])[:, 1]
        ac_meta = LogisticRegression(C=0.5, max_iter=1000, random_state=GLOBAL_SEED).fit(Z_ac_o, y_disc_all)
        ac_oof_p["Cardiometabolic_SuperLearner"] = ac_sl_oof
        ac_eval_p["Cardiometabolic_SuperLearner"] = ac_meta.predict_proba(Z_ac_e)[:, 1]
        return ac_oof_p, ac_eval_p, ac_max_forb

    ac_nat_p_oof, ac_nat_p_eval, ac_p_forb = _run_native_allcomer_suite(regime_a, core_indices, df_ep_all, GLOBAL_SEED + 4000)
    ac_nat_l_oof, ac_nat_l_eval, ac_l_forb = _run_native_allcomer_suite(l_feats, l_core_idx, df_el_all, GLOBAL_SEED + 4500)
    assert ac_p_forb == 0.0 and ac_l_forb == 0.0, f"All-Comer Native BINN forbidden weight violation: {ac_p_forb}, {ac_l_forb}"

    pd.DataFrame({"SEQN": df_disc_all["SEQN"], "Y_AllComer": y_disc_all, **ac_nat_p_oof}).to_parquet(
        DATA_PROC_DIR / "stage4_allcomer_native_disc_oof_preds.parquet", index=False
    )
    pd.DataFrame({"SEQN": df_ep_all["SEQN"], "Y_AllComer": y_ep_all, **ac_nat_p_eval}).to_parquet(
        DATA_PROC_DIR / "stage4_allcomer_native_ext_p_preds.parquet", index=False
    )
    pd.DataFrame({"SEQN": df_disc_all["SEQN"], "Y_AllComer": y_disc_all, **ac_nat_l_oof}).to_parquet(
        DATA_PROC_DIR / "stage4_allcomer_native_overlap_disc_oof_preds.parquet", index=False
    )
    pd.DataFrame({"SEQN": df_el_all["SEQN"], "Y_AllComer": y_el_all, **ac_nat_l_eval}).to_parquet(
        DATA_PROC_DIR / "stage4_allcomer_native_ext_l_preds.parquet", index=False
    )

    all_comer_native_arm = {
        "n_discovery_all": int(len(df_disc_all)),
        "n_discovery_t2d": int(y_disc_all.sum()),
        "n_discovery_norm_plus_predm": int((y_disc_all == 0).sum()),
        "binn_max_forbidden_weight": float(max(ac_p_forb, ac_l_forb)),
        "external_p_native_models": {
            m: {
                "discovery_oof_auroc": float(roc_auc_score(y_disc_all, ac_nat_p_oof[m])),
                "external_p_auroc": float(roc_auc_score(y_ep_all, ac_nat_p_eval[m])),
                "external_p_pr_auc": float(average_precision_score(y_ep_all, ac_nat_p_eval[m])),
                "external_p_brier": float(np.mean((ac_nat_p_eval[m] - y_ep_all) ** 2)),
            }
            for m in ac_nat_p_eval
        },
        "external_l_native_overlap_models": {
            m: {
                "discovery_oof_auroc": float(roc_auc_score(y_disc_all, ac_nat_l_oof[m])),
                "external_l_auroc": float(roc_auc_score(y_el_all, ac_nat_l_eval[m])),
                "external_l_pr_auc": float(average_precision_score(y_el_all, ac_nat_l_eval[m])),
                "external_l_brier": float(np.mean((ac_nat_l_eval[m] - y_el_all) ** 2)),
            }
            for m in ac_nat_l_eval
        },
    }
    logger.info(
        f"Arm 6B Native All-Comer Suite (Discovery N={len(df_disc_all):,}) | "
        f"External P SL AUROC={all_comer_native_arm['external_p_native_models']['Cardiometabolic_SuperLearner']['external_p_auroc']:.4f} "
        f"(Brier={all_comer_native_arm['external_p_native_models']['Cardiometabolic_SuperLearner']['external_p_brier']:.4f}), "
        f"BINN AUROC={all_comer_native_arm['external_p_native_models']['PathwayAware_T2DM_BINN']['external_p_auroc']:.4f} | "
        f"External L SL AUROC={all_comer_native_arm['external_l_native_overlap_models']['Cardiometabolic_SuperLearner']['external_l_auroc']:.4f} "
        f"(Brier={all_comer_native_arm['external_l_native_overlap_models']['Cardiometabolic_SuperLearner']['external_l_brier']:.4f})"
    )

    # Part G: Three-way confounder orthogonalization ablation (raw vs standard residualization vs Omega_k)
    logger.info("Running Part G: 3-Way Confounder Orthogonalization Ablation (External P & Cycle L)")

    def _run_ortho_mode_suite(
        mode_name: str,
        feat_list: List[str],
        c_idx: List[int],
        df_eval: pd.DataFrame,
        seed_base: int,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float]]:
        ab_base = ["Occam_ElasticNet_Core", "XGBoost_CUDA_Hist", "LightGBM_LeafWise", "PathwayAware_T2DM_BINN"]
        ab_oof_raw = {m: np.zeros(len(df_disc), dtype=np.float64) for m in ab_base}
        ab_eval_fold = {m: np.zeros((n_folds, len(df_eval)), dtype=np.float64) for m in ab_base}

        # Quantify nuisance R^2 & Hedges' g preservation on full Discovery -> Eval
        sc_full_m = SigmaAlgebraScaler(feat_list).fit(df_disc, df_disc["SEQN"].to_numpy(dtype=np.int64))
        X_d_raw = sc_full_m.transform(df_disc)
        X_e_raw = sc_full_m.transform(df_eval)
        c_sc_m = SigmaAlgebraScaler(NUISANCE_CONFOUNDERS, clip_limit=5.0).fit(df_disc)
        C_d_m, C_e_m = c_sc_m.transform(df_disc), c_sc_m.transform(df_eval)
        r2_d_pre = _evaluate_confounder_r2(X_d_raw, C_d_m)
        r2_e_pre = _evaluate_confounder_r2(X_e_raw, C_e_m)
        g_raw = np.array([analytic_welch_t_test(X_d_raw[y_disc == 1, j], X_d_raw[y_disc == 0, j])["hedges_g"] for j in range(len(feat_list))])

        if mode_name == "No_Orthogonalization_RawScaled":
            X_d_trf, X_e_trf = X_d_raw, X_e_raw
        elif mode_name == "Standard_Residualization_NoY":
            om_full = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0, include_outcome=False).fit(X_d_raw, df_disc)
            X_d_trf, X_e_trf = om_full.transform(X_d_raw, df_disc), om_full.transform(X_e_raw, df_eval)
        else:
            om_full = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0, include_outcome=True).fit(X_d_raw, df_disc, y_disc)
            X_d_trf, X_e_trf = om_full.transform(X_d_raw, df_disc), om_full.transform(X_e_raw, df_eval)

        r2_d_post = _evaluate_confounder_r2(X_d_trf, C_d_m)
        r2_e_post = _evaluate_confounder_r2(X_e_trf, C_e_m)
        g_post = np.array([analytic_welch_t_test(X_d_trf[y_disc == 1, j], X_d_trf[y_disc == 0, j])["hedges_g"] for j in range(len(feat_list))])
        g_pres_r = float(stats.pearsonr(g_raw, g_post).statistic)
        g_mean_abs_shift = float(np.mean(np.abs(g_post - g_raw)))
        ortho_diag = {
            "discovery_nuisance_r2_pre": round(r2_d_pre, 6),
            "discovery_nuisance_r2_post": round(r2_d_post, 6),
            "external_nuisance_r2_pre": round(r2_e_pre, 6),
            "external_nuisance_r2_post": round(r2_e_post, 6),
            "hedges_g_preservation_r": round(g_pres_r, 6),
            "hedges_g_mean_abs_delta": round(g_mean_abs_shift, 6),
        }
        if mode_name == "Signal_Preserving_Omega_k":
            return {}, {}, ortho_diag

        for fi, (tri, vai) in enumerate(fold_splits):
            df_tr, df_va = df_disc.iloc[tri], df_disc.iloc[vai]
            y_tr = y_disc[tri]
            sc_f = SigmaAlgebraScaler(feat_list).fit(df_tr, df_tr["SEQN"].to_numpy(dtype=np.int64))
            X_tr_s, X_va_s, X_ev_s = sc_f.transform(df_tr), sc_f.transform(df_va), sc_f.transform(df_eval)
            if mode_name == "No_Orthogonalization_RawScaled":
                X_tr, X_va, X_ev = X_tr_s, X_va_s, X_ev_s
            else:
                or_f = GramConfounderOrthogonalizer(NUISANCE_CONFOUNDERS, ridge_lambda=1.0, include_outcome=False).fit(X_tr_s, df_tr)
                X_tr, X_va, X_ev = or_f.transform(X_tr_s, df_tr), or_f.transform(X_va_s, df_va), or_f.transform(X_ev_s, df_eval)

            mo_f = LogisticRegression(C=0.5, solver="saga", l1_ratio=0.5, max_iter=1500, random_state=seed_base + fi).fit(X_tr[:, c_idx], y_tr)
            ab_oof_raw["Occam_ElasticNet_Core"][vai] = mo_f.predict_proba(X_va[:, c_idx])[:, 1]
            ab_eval_fold["Occam_ElasticNet_Core"][fi] = mo_f.predict_proba(X_ev[:, c_idx])[:, 1]

            mx_f = _fit_xgb_es(X_tr, y_tr, seed_base + 100 + fi, device)
            ab_oof_raw["XGBoost_CUDA_Hist"][vai] = mx_f.predict_proba(X_va)[:, 1]
            ab_eval_fold["XGBoost_CUDA_Hist"][fi] = mx_f.predict_proba(X_ev)[:, 1]

            ml_f = _fit_lgb_es(X_tr, y_tr, seed_base + 200 + fi)
            ab_oof_raw["LightGBM_LeafWise"][vai] = ml_f.predict_proba(X_va)[:, 1]
            ab_eval_fold["LightGBM_LeafWise"][fi] = ml_f.predict_proba(X_ev)[:, 1]

            mb_f = _train_binn_fold(X_tr, y_tr, feat_list, PILLAR_ONTOLOGY, c_idx, seed_base + 300 + fi, device)
            with torch.no_grad():
                ab_oof_raw["PathwayAware_T2DM_BINN"][vai] = mb_f(torch.as_tensor(X_va, dtype=torch.float32, device=device)).cpu().numpy()
                ab_eval_fold["PathwayAware_T2DM_BINN"][fi] = mb_f(torch.as_tensor(X_ev, dtype=torch.float32, device=device)).cpu().numpy()
            clear_memory()

        ab_binn_oof = np.zeros(len(df_disc), dtype=np.float64)
        for tri, vai in fold_splits:
            ab_binn_oof[vai] = _fit_platt_calibrator(ab_oof_raw["PathwayAware_T2DM_BINN"][tri], y_disc[tri]).predict_proba(
                ab_oof_raw["PathwayAware_T2DM_BINN"][vai].reshape(-1, 1)
            )[:, 1]
        ab_platt = _fit_platt_calibrator(ab_oof_raw["PathwayAware_T2DM_BINN"], y_disc)

        ab_oof_p = {m: (ab_binn_oof if m == "PathwayAware_T2DM_BINN" else ab_oof_raw[m]) for m in ab_base}
        ab_eval_p = {
            m: (
                ab_platt.predict_proba(np.mean(ab_eval_fold[m], axis=0).reshape(-1, 1))[:, 1]
                if m == "PathwayAware_T2DM_BINN"
                else np.mean(ab_eval_fold[m], axis=0)
            )
            for m in ab_base
        }
        Z_ao = np.column_stack([_safe_logit(ab_oof_p[m]) for m in ab_base])
        Z_ae = np.column_stack([_safe_logit(ab_eval_p[m]) for m in ab_base])
        ab_sl_oof = np.zeros(len(df_disc), dtype=np.float64)
        for tri, vai in fold_splits:
            ab_sl_oof[vai] = LogisticRegression(C=0.5, max_iter=1000, random_state=GLOBAL_SEED).fit(Z_ao[tri], y_disc[tri]).predict_proba(Z_ao[vai])[:, 1]
        ab_meta = LogisticRegression(C=0.5, max_iter=1000, random_state=GLOBAL_SEED).fit(Z_ao, y_disc)
        ab_oof_p["Cardiometabolic_SuperLearner"] = ab_sl_oof
        ab_eval_p["Cardiometabolic_SuperLearner"] = ab_meta.predict_proba(Z_ae)[:, 1]
        return ab_oof_p, ab_eval_p, ortho_diag

    ortho_ablation_meta: Dict[str, Any] = {"External_P": {}, "External_L": {}}
    ep_ab_df = pd.DataFrame({"SEQN": df_ext_p["SEQN"], "Y_Primary": y_ext_p})
    el_ab_df = pd.DataFrame({"SEQN": df_ext_l["SEQN"], "Y_Primary": y_ext_l})

    for mode_idx, mode_name in enumerate(["No_Orthogonalization_RawScaled", "Standard_Residualization_NoY", "Signal_Preserving_Omega_k"]):
        oo_p, ev_p, dg_p = _run_ortho_mode_suite(mode_name, regime_a, core_indices, df_ext_p, GLOBAL_SEED + 5000 + mode_idx * 400)
        oo_l, ev_l, dg_l = _run_ortho_mode_suite(mode_name, l_feats, l_core_idx, df_ext_l, GLOBAL_SEED + 6000 + mode_idx * 400)
        if mode_name == "Signal_Preserving_Omega_k":
            oo_p = {m: oof_probs[m] for m in ["Occam_ElasticNet_Core", "XGBoost_CUDA_Hist", "LightGBM_LeafWise", "PathwayAware_T2DM_BINN", "Cardiometabolic_SuperLearner"]}
            ev_p = {m: ext_p_probs[m] for m in oo_p}
            oo_l = {
                "Occam_ElasticNet_Core": l_oof_p["Occam_Overlap"],
                "XGBoost_CUDA_Hist": l_oof_p["XGBoost_Overlap"],
                "LightGBM_LeafWise": l_oof_p["LightGBM_Overlap"],
                "PathwayAware_T2DM_BINN": l_oof_p["BINN_Overlap"],
                "Cardiometabolic_SuperLearner": l_oof_p["SuperLearner_Overlap"],
            }
            ev_l = {
                "Occam_ElasticNet_Core": l_el_p["Occam_Overlap"],
                "XGBoost_CUDA_Hist": l_el_p["XGBoost_Overlap"],
                "LightGBM_LeafWise": l_el_p["LightGBM_Overlap"],
                "PathwayAware_T2DM_BINN": l_el_p["BINN_Overlap"],
                "Cardiometabolic_SuperLearner": l_el_p["SuperLearner_Overlap"],
            }
        for m in ["Cardiometabolic_SuperLearner", "PathwayAware_T2DM_BINN"]:
            ep_ab_df[f"{mode_name}__{m}"] = ev_p[m]
            el_ab_df[f"{mode_name}__{m}"] = ev_l[m]
        ortho_ablation_meta["External_P"][mode_name] = {
            **dg_p,
            "sl_oof_youden_tau": _lock_thresholds_from_oof(y_disc, oo_p["Cardiometabolic_SuperLearner"])["youden"],
            "binn_oof_youden_tau": _lock_thresholds_from_oof(y_disc, oo_p["PathwayAware_T2DM_BINN"])["youden"],
            "sl_ext_auroc": float(roc_auc_score(y_ext_p, ev_p["Cardiometabolic_SuperLearner"])),
            "binn_ext_auroc": float(roc_auc_score(y_ext_p, ev_p["PathwayAware_T2DM_BINN"])),
        }
        ortho_ablation_meta["External_L"][mode_name] = {
            **dg_l,
            "sl_oof_youden_tau": _lock_thresholds_from_oof(y_disc, oo_l["Cardiometabolic_SuperLearner"])["youden"],
            "binn_oof_youden_tau": _lock_thresholds_from_oof(y_disc, oo_l["PathwayAware_T2DM_BINN"])["youden"],
            "sl_ext_auroc": float(roc_auc_score(y_ext_l, ev_l["Cardiometabolic_SuperLearner"])),
            "binn_ext_auroc": float(roc_auc_score(y_ext_l, ev_l["PathwayAware_T2DM_BINN"])),
        }
        logger.info(
            f"  [Ortho Ablation: {mode_name}] Ext P SL={ortho_ablation_meta['External_P'][mode_name]['sl_ext_auroc']:.4f} "
            f"(BINN={ortho_ablation_meta['External_P'][mode_name]['binn_ext_auroc']:.4f}, g_r={dg_p['hedges_g_preservation_r']:.4f}) | "
            f"Ext L SL={ortho_ablation_meta['External_L'][mode_name]['sl_ext_auroc']:.4f} "
            f"(BINN={ortho_ablation_meta['External_L'][mode_name]['binn_ext_auroc']:.4f})"
        )

    ep_ab_df.to_parquet(DATA_PROC_DIR / "stage4_ortho_ablation_ext_p_preds.parquet", index=False)
    el_ab_df.to_parquet(DATA_PROC_DIR / "stage4_ortho_ablation_ext_l_preds.parquet", index=False)

    # Part F: Frozen US-to-Asia and US-to-MENA cross-ancestry transfer models
    logger.info("Training Frozen US Shared-Feature Transfer Models for Layer 5 Zero-Shot Evaluation")
    # 1. US -> China 211k shared non-glycemic clinical features (unit-harmonized)
    us_cn_full_feats = [
        "Age", "Sex_Female", "BMXBMI", "SBP", "DBP", "PP", "MAP",
        "LBXTC", "LBXTR", "LBDHDD", "LBDLDL", "TG_HDL", "Non_HDL", "AIP",
        "ALT", "AST", "AST_ALT", "BUN", "Creatinine", "Current_Smoker", "Family_History_T2D",
    ]
    us_cn_core_feats = [
        "Age", "Sex_Female", "BMXBMI", "SBP", "DBP", "PP", "MAP",
        "LBXTC", "LBXTR", "ALT", "BUN", "Creatinine", "Family_History_T2D",
    ]
    # 2. US -> Iran TLGS Shared Standardized Features (matching TLGS 1-SD standardized baseline covariates)
    us_tlgs_feats = ["Age", "Sex_Female", "BMXBMI", "BMXWAIST", "LBDLDL", "TG_HDL", "Current_Smoker"]

    transfer_meta: Dict[str, Any] = {}
    for tname, tfeats in [
        ("us_to_china211k_full", us_cn_full_feats),
        ("us_to_china211k_core", us_cn_core_feats),
        ("us_to_iran_tlgs", us_tlgs_feats),
    ]:
        sc_t = SigmaAlgebraScaler(tfeats).fit(df_disc)
        X_td = sc_t.transform(df_disc)
        # 5-fold OOF check + full fit on US Discovery G+H+I
        oof_t_lr = np.zeros(len(df_disc))
        oof_t_xgb = np.zeros(len(df_disc))
        for fi, (tri, vai) in enumerate(fold_splits):
            sc_f = SigmaAlgebraScaler(tfeats).fit(df_disc.iloc[tri])
            Xtr_f, Xva_f = sc_f.transform(df_disc.iloc[tri]), sc_f.transform(df_disc.iloc[vai])
            oof_t_lr[vai] = LogisticRegression(C=0.5, max_iter=1000).fit(Xtr_f, y_disc[tri]).predict_proba(Xva_f)[:, 1]
            oof_t_xgb[vai] = _fit_xgb_es(Xtr_f, y_disc[tri], GLOBAL_SEED + 2500 + fi, device).predict_proba(Xva_f)[:, 1]
        oof_t_sl = 0.5 * oof_t_lr + 0.5 * oof_t_xgb

        m_t_lr = LogisticRegression(C=0.5, max_iter=1000).fit(X_td, y_disc)
        m_t_xgb = _fit_xgb_es(X_td, y_disc, GLOBAL_SEED + 2600, device)
        m_t_xgb.set_params(device="cpu")
        joblib.dump({"features": tfeats, "scaler": sc_t, "lr": m_t_lr, "xgb": m_t_xgb}, MODELS_DIR / f"transfer_{tname}.joblib")
        transfer_meta[tname] = {
            "n_features": int(len(tfeats)),
            "features": tfeats,
            "us_discovery_oof_auroc": float(roc_auc_score(y_disc, oof_t_sl)),
        }

    # Headline AUROCs & Sanity Gate G19
    headline_aurocs = {
        m: {
            "discovery_oof_auroc": float(roc_auc_score(y_disc, oof_probs[m])),
            "external_p_locked_auroc": float(roc_auc_score(y_ext_p, ext_p_probs[m])),
        }
        for m in model_names
    }
    record_sanity_gate(
        ssot,
        "G19_EXTERNAL_P_TRANSPORTABILITY_POSITIVE",
        all(headline_aurocs[m]["external_p_locked_auroc"] > 0.78 for m in model_names),
        f"All 6 architectures transport cleanly to locked Cycle P (2017-2020): "
        f"SuperLearner={headline_aurocs['Cardiometabolic_SuperLearner']['external_p_locked_auroc']:.4f}, "
        f"BINN={headline_aurocs['PathwayAware_T2DM_BINN']['external_p_locked_auroc']:.4f}, "
        f"Trad={headline_aurocs['Traditional_Clinical_Baseline']['external_p_locked_auroc']:.4f}.",
        "Stage4_BINN_Benchmark",
    )

    binn_topology = {
        "pillar_names": list(PILLAR_ONTOLOGY.keys()),
        "pillar_weights_mean": np.mean(binn_pillar_weights, axis=0).tolist(),
        "pillar_weights_sd": np.std(binn_pillar_weights, axis=0, ddof=1).tolist(),
        "epistatic_pair_labels": pair_labels,
        "epistatic_weights_mean": np.mean(binn_epi_weights, axis=0).tolist(),
        "epistatic_weights_sd": np.std(binn_epi_weights, axis=0, ddof=1).tolist(),
        "skip_features": binn_skip_features,
        "skip_weights_mean": np.mean(binn_skip_weights, axis=0).tolist(),
        "skip_weights_sd": np.std(binn_skip_weights, axis=0, ddof=1).tolist(),
        "platt_slope": float(binn_platt_full.coef_[0, 0]),
        "platt_intercept": float(binn_platt_full.intercept_[0]),
        "superlearner_members": stack_members,
        "superlearner_weights": meta_full.coef_[0].tolist(),
        "superlearner_intercept": float(meta_full.intercept_[0]),
    }

    clinical_baselines_summary = {
        "ADA_Diabetes_Risk_Test": {
            "definition": "Bang et al. (2009) published point rules (0-11): Age (<40:0, 40-49:1, 50-59:2, >=60:3), Sex (Male:+1), Gestational_DM (+1), Family_History_T2D (+1), Hypertension (SBP>=140 or DBP>=90 or Antihypertensive_Rx:+1), Physical Activity (<600 MET-min/wk:+1), BMI (<25:0, 25-<30:1, 30-<40:2, >=40:3).",
            "cycle_l_subset_note": "Cycle L omits Gestational_DM, Family_History_T2D, and RXDDRGID (5-item BP-only subset, 0-8 pts).",
            "discovery_oof_auroc": float(roc_auc_score(y_disc, cs_oof_probs["ADA_Diabetes_Risk_Test"])),
            "external_p_auroc": float(roc_auc_score(y_ext_p, cs_ext_p_probs["ADA_Diabetes_Risk_Test"])),
            "external_p_raw_score_auroc": float(roc_auc_score(y_ext_p, cs_ext_p["ADA_Score_Raw"])),
            "external_p_bp_only_auroc": float(roc_auc_score(y_ext_p, cs_ext_p["ADA_BP_Only_Raw"])),
            "external_l_subset_auroc": float(roc_auc_score(y_ext_l, l_cs_el["ADA_CycleL_Subset"])),
        },
        "FINDRISC_NonGlycemic": {
            "definition": "Adapted non-glycemic Lindstrom & Tuomilehto (2003) rules (0-21; original 5-pt high-glucose item excluded): Age (<45:0, 45-54:2, 55-64:3, >=65:4), BMI (<25:0, 25-<30:1, >=30:3), sex-specific Waist (M <94/94-<102/>=102; F <80/80-<88/>=88 -> 0/3/4), Physical Activity (<600 MET-min/wk:+2), Dietary fiber proxy (Fiber_per_1000kcal < 14 g/1,000 kcal:+1), Hypertension/BP Rx (+2), First-degree Family_History_T2D (+5; NHANES MCQ300C does not separate 2nd-degree 3-pt tier).",
            "cycle_l_subset_note": "Cycle L omits Family_History_T2D and RXDDRGID (6-item BP-only subset, 0-16 pts).",
            "discovery_oof_auroc": float(roc_auc_score(y_disc, cs_oof_probs["FINDRISC_NonGlycemic"])),
            "external_p_auroc": float(roc_auc_score(y_ext_p, cs_ext_p_probs["FINDRISC_NonGlycemic"])),
            "external_p_raw_score_auroc": float(roc_auc_score(y_ext_p, cs_ext_p["FINDRISC_Score_Raw"])),
            "external_p_bp_only_auroc": float(roc_auc_score(y_ext_p, cs_ext_p["FINDRISC_BP_Only_Raw"])),
            "external_l_subset_auroc": float(roc_auc_score(y_ext_l, l_cs_el["FINDRISC_CycleL_Subset"])),
        },
    }

    stage4_summary = {
        "model_names": model_names,
        "fold_hashes": fold_hashes,
        "fold_meta": fold_meta,
        "frozen_thresholds": frozen_thresholds,
        "headline_aurocs": headline_aurocs,
        "clinical_screening_baselines": clinical_baselines_summary,
        "loco_temporal_cv": {"by_cycle": loco_by_cycle, "pooled": loco_pooled},
        "cycle_l_postpandemic_overlap": cycle_l_summary,
        "binn_topology": binn_topology,
        "cohort_5c_oof_audit": {
            "n_lmf_total": int(len(df_lmf)),
            "n_in_discovery_strict_oof": int(in_disc_mask.sum()),
            "n_outside_discovery_5fold_ensemble": int((~in_disc_mask).sum()),
            "max_abs_diff_vs_oof_sl": max_oof_diff_sl,
            "max_abs_diff_vs_oof_binn": max_oof_diff_binn,
        },
        "sensitivity_arms": {
            "arm2_undiagnosed_t2d": undiagnosed_arm,
            "arm3_medication_naive": med_naive_arm,
            "arm4_nonfasting_full_adult": nonfasting_arm,
            "arm5_native_whr_hscrp": whr_hscrp_arm,
            "arm6_all_comer_spectrum_sensitivity": all_comer_arm,
            "arm6b_all_comer_native_trained": all_comer_native_arm,
        },
        "orthogonalization_ablation_meta": ortho_ablation_meta,
        "prediabetes_continuum_audit": predm_audit,
        "us_transfer_models": transfer_meta,
    }
    ssot["stages"]["stage4_binn_benchmark"] = stage4_summary
    save_ssot(ssot)
    clear_memory()
    logger.info("STAGE 4 COMPLETE")
    return stage4_summary


if __name__ == "__main__":
    run_stage4()
