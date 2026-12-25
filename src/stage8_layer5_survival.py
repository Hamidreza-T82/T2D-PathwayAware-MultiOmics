"""Stage 8 (Layer 5): Multi-continent prospective longitudinal survival validation.

Cohorts evaluated (all non-glycemic baseline predictors):
  1. Cohort 5A (East Asia - China): Rich Healthcare Group 15-site cohort
     (Chen et al. 2018 BMJ Open, doi:10.5061/dryad.ft8750v, N=211,833, 4,174 events).
  2. Cohort 5B (West Asia - Iran): Tehran Lipid & Glucose Study (TLGS)
     (Derakhshan et al. 2016 BMJ Open, doi:10.5061/dryad.2517b, N=3,981, 288 events).
  3. Cohort 5C (North America - USA): CDC NCHS Public-Use Linked Mortality Files
     (NHANES 2011-2016 linked through Dec 2019, N=16,106, 1,261 deaths).

NAGALA (doi:10.5061/dryad.8q0p192) carries curationStatus="Retracted" on Dryad
due to institutional consent restrictions and is excluded.
"""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import openpyxl
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from src.config import (
    DATA_PROC_DIR,
    DATA_RAW_DIR,
    EXCLUDED_RETRACTED_DATASETS,
    GLOBAL_SEED,
    MODELS_DIR,
    RESULTS_DIR,
    clear_memory,
    get_logger,
    hard_fail,
    load_ssot,
    lock_determinism_and_probe_cuda,
    record_sanity_gate,
    save_ssot,
)
from src.stage4_binn_benchmark import HardMaskedLinear


# O(N log N) survival metrics (Harrell C, Uno IPCW C, td-AUROC, IBS, KM, log-rank, Cox HR)
def _kaplan_meier_curve(times: np.ndarray, events: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Kaplan-Meier survival function S(t) at unique event times."""
    order = np.argsort(times, kind="mergesort")
    t_s = times[order]
    e_s = events[order]
    uniq_t, first_idx = np.unique(t_s, return_index=True)
    n = len(t_s)
    # Count events at each unique time
    n_at_risk = n - first_idx
    ev_counts = np.add.reduceat(e_s, first_idx)
    mask = ev_counts > 0
    et = uniq_t[mask]
    d = ev_counts[mask].astype(np.float64)
    nr = n_at_risk[mask].astype(np.float64)
    surv = np.cumprod(1.0 - d / np.maximum(nr, 1.0))
    return et, surv


def _eval_step_surv(step_t: np.ndarray, step_s: np.ndarray, query_t: np.ndarray, left_limit: bool = False) -> np.ndarray:
    if len(step_t) == 0:
        return np.ones_like(query_t, dtype=np.float64)
    side = "left" if left_limit else "right"
    idx = np.searchsorted(step_t, query_t, side=side) - 1
    out = np.ones(len(query_t), dtype=np.float64)
    valid = idx >= 0
    out[valid] = step_s[idx[valid]]
    return out


class _FenwickTree:
    def __init__(self, size: int):
        self.n = size
        self.tree = np.zeros(size + 2, dtype=np.float64)

    def add(self, idx: int, val: float = 1.0) -> None:
        i = idx
        n = self.n
        tr = self.tree
        while i <= n:
            tr[i] += val
            i += i & -i

    def prefix_sum(self, idx: int) -> float:
        s = 0.0
        i = idx
        tr = self.tree
        while i > 0:
            s += tr[i]
            i -= i & -i
        return s


def exact_c_index_fast(
    times: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
    ipcw_tau: Optional[float] = None,
) -> float:
    """Exact O(N log N) Harrell's C-index (ipcw_tau=None) or Uno's IPCW C-index (ipcw_tau=float)
    via Fenwick tree sweeping descending survival times."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    r = np.asarray(risk_scores, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(r) & (t > 0)
    t, e, r = t[valid], e[valid], r[valid]
    if len(t) < 20 or np.sum(e == 1) < 5:
        return float("nan")

    # Censoring survival G(t) for Uno's IPCW C-index
    if ipcw_tau is not None:
        gt_t, gt_s = _kaplan_meier_curve(t, 1 - e)
        g_left = np.clip(_eval_step_surv(gt_t, gt_s, t, left_limit=True), 0.05, 1.0)
        weights_ev = np.where((e == 1) & (t < ipcw_tau), 1.0 / (g_left * g_left), 0.0)
    else:
        weights_ev = np.where(e == 1, 1.0, 0.0)

    # Rank-compress risk scores into 1..M
    _, inv_ranks = np.unique(r, return_inverse=True)
    ranks = inv_ranks + 1  # 1-based
    M = int(ranks.max())

    # Sort descending by time (so all j with t_j > t_i are inserted before querying t_i)
    order = np.argsort(-t, kind="mergesort")
    t_ord = t[order]
    r_ord = ranks[order]
    w_ord = weights_ev[order]

    bit = _FenwickTree(M)
    cnt_exact = np.zeros(M + 2, dtype=np.float64)
    n_inserted = 0.0
    num = 0.0
    den = 0.0

    i = 0
    N = len(t_ord)
    while i < N:
        # Group all subjects sharing the exact same survival time t_ord[i]
        j = i
        ti = t_ord[i]
        while j < N and t_ord[j] == ti:
            j += 1
        # Query all events in [i, j) against strictly later subjects (already in BIT)
        for k in range(i, j):
            wk = w_ord[k]
            if wk > 0.0 and n_inserted > 0.0:
                rk = int(r_ord[k])
                n_less = bit.prefix_sum(rk - 1)
                n_tie = cnt_exact[rk]
                num += wk * (n_less + 0.5 * n_tie)
                den += wk * n_inserted
        # Insert group [i, j) into BIT
        for k in range(i, j):
            rk = int(r_ord[k])
            bit.add(rk, 1.0)
            cnt_exact[rk] += 1.0
            n_inserted += 1.0
        i = j

    return float(num / den) if den > 0 else float("nan")


def ipcw_time_dependent_auroc(
    times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray, horizon: float
) -> float:
    """Exact Hung-Chiang / Uno IPCW time-dependent AUROC at horizon t*."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    r = np.asarray(risk_scores, dtype=np.float64)
    gt_t, gt_s = _kaplan_meier_curve(t, 1 - e)
    g_at_t = np.clip(_eval_step_surv(gt_t, gt_s, t, left_limit=True), 0.05, 1.0)
    g_at_h = float(np.clip(_eval_step_surv(gt_t, gt_s, np.array([horizon]), left_limit=False)[0], 0.05, 1.0))

    is_case = (e == 1) & (t <= horizon)
    is_ctrl = t > horizon
    if np.sum(is_case) < 5 or np.sum(is_ctrl) < 5:
        return float("nan")
    keep = is_case | is_ctrl
    y_h = is_case[keep].astype(np.int64)
    r_h = r[keep]
    w_h = np.where(is_case[keep], 1.0 / g_at_t[keep], 1.0 / g_at_h)
    return float(roc_auc_score(y_h, r_h, sample_weight=w_h))


def fit_breslow_baseline_hazard(times_tr: np.ndarray, events_tr: np.ndarray, eta_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Breslow baseline cumulative hazard H0(t) fitted strictly on training fold."""
    order = np.argsort(times_tr, kind="mergesort")
    t_s = times_tr[order]
    e_s = events_tr[order]
    exp_eta = np.exp(np.clip(eta_tr[order], -15.0, 15.0))
    # Reverse cumulative sum of exp(eta) for risk sets R(t)
    risk_sum_rev = np.cumsum(exp_eta[::-1])[::-1]
    uniq_t, first_idx = np.unique(t_s, return_index=True)
    ev_cnt = np.add.reduceat(e_s, first_idx)
    risk_at_t = risk_sum_rev[first_idx]
    mask = ev_cnt > 0
    et = uniq_t[mask]
    dh0 = ev_cnt[mask] / np.maximum(risk_at_t[mask], 1e-12)
    return et, np.cumsum(dh0)


def compute_ipcw_ibs(
    times_ev: np.ndarray,
    events_ev: np.ndarray,
    eta_ev: np.ndarray,
    h0_t: np.ndarray,
    h0_cum: np.ndarray,
    t_min: float,
    t_max: float,
    n_grid: int = 25,
) -> float:
    """Exact IPCW Integrated Brier Score (Graf et al. 1999) on [t_min, t_max]."""
    t = np.asarray(times_ev, dtype=np.float64)
    e = np.asarray(events_ev, dtype=np.int64)
    exp_eta = np.exp(np.clip(eta_ev, -15.0, 15.0))
    gt_t, gt_s = _kaplan_meier_curve(t, 1 - e)
    g_ti = np.clip(_eval_step_surv(gt_t, gt_s, t, left_limit=True), 0.05, 1.0)

    grid = np.linspace(t_min, t_max, n_grid)
    bs_vals = np.empty(n_grid, dtype=np.float64)
    h0_grid = _eval_step_surv(h0_t, h0_cum, grid, left_limit=False)
    # _eval_step_surv returns 1.0 before the first event; set cumulative hazard to 0.0 there
    if len(h0_t) > 0:
        h0_grid[grid < h0_t[0]] = 0.0
    else:
        h0_grid[:] = 0.0
    g_grid = np.clip(_eval_step_surv(gt_t, gt_s, grid, left_limit=False), 0.05, 1.0)

    for gi, tg in enumerate(grid):
        s_hat = np.exp(-h0_grid[gi] * exp_eta)
        m_ev = (t <= tg) & (e == 1)
        m_al = t > tg
        terms = np.zeros(len(t), dtype=np.float64)
        terms[m_ev] = ((0.0 - s_hat[m_ev]) ** 2) / g_ti[m_ev]
        terms[m_al] = ((1.0 - s_hat[m_al]) ** 2) / g_grid[gi]
        bs_vals[gi] = float(np.mean(terms))

    return float(np.trapezoid(bs_vals, grid) / max(t_max - t_min, 1e-9))


def _logrank_k_groups(times: np.ndarray, events: np.ndarray, groups: np.ndarray) -> Tuple[float, float]:
    """O(N log N) K-group Mantel-Haenszel log-rank test."""
    uniq_g = np.unique(groups)
    K = len(uniq_g)
    if K < 2:
        return 0.0, 1.0
    g_idx = np.searchsorted(uniq_g, groups)
    order = np.argsort(times, kind="mergesort")
    t_s, e_s, g_s = times[order], events[order], g_idx[order]

    # One-hot counts per group at each unique time
    uniq_t, first_idx = np.unique(t_s, return_index=True)
    n_u = len(uniq_t)
    # Total subjects leaving (event or censor) at each unique time per group
    # Use bincount over (time_idx * K + group)
    t_inv = np.repeat(np.arange(n_u), np.diff(np.append(first_idx, len(t_s))))
    total_mat = np.bincount(t_inv * K + g_s, minlength=n_u * K).reshape(n_u, K).astype(np.float64)
    ev_mat = np.bincount(t_inv[e_s == 1] * K + g_s[e_s == 1], minlength=n_u * K).reshape(n_u, K).astype(np.float64)

    # At-risk matrix = reverse cumsum of total_mat
    risk_mat = np.cumsum(total_mat[::-1], axis=0)[::-1]
    n_tot = risk_mat.sum(axis=1)
    d_tot = ev_mat.sum(axis=1)
    keep = (d_tot > 0) & (n_tot > 1.0)
    risk_m, ev_m, nt, dt = risk_mat[keep], ev_mat[keep], n_tot[keep], d_tot[keep]

    exp_m = risk_m * (dt / nt)[:, None]
    O_minus_E = (ev_m - exp_m).sum(axis=0)
    fac = (dt * (nt - dt)) / (nt * nt * np.maximum(nt - 1.0, 1.0))
    V = np.zeros((K, K), dtype=np.float64)
    for a in range(K):
        V[a, a] = float(np.sum(fac * risk_m[:, a] * (nt - risk_m[:, a])))
        for b in range(a + 1, K):
            cov_ab = -float(np.sum(fac * risk_m[:, a] * risk_m[:, b]))
            V[a, b] = cov_ab
            V[b, a] = cov_ab
    u = O_minus_E[:-1]
    chi2 = float(u @ np.linalg.pinv(V[:-1, :-1]) @ u)
    return chi2, float(stats.chi2.sf(max(chi2, 0.0), K - 1))


def _fit_simple_cox_hr(
    times: np.ndarray, events: np.ndarray, X: np.ndarray, l2: float = 1e-4
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Newton-Raphson Breslow Cox PH regression for low-dimensional HR & 95% CI estimation."""
    order = np.argsort(-times, kind="mergesort")  # descending time
    t_s = times[order]
    e_s = events[order].astype(np.float64)
    X_s = np.asarray(X[order], dtype=np.float64)
    N, P = X_s.shape
    beta = np.zeros(P, dtype=np.float64)

    # Handle tied times cleanly via end-of-tie indices (Breslow risk set)
    # In descending time order, all subjects with time >= t_i are indices 0..last_idx_of_tie
    tie_ends = np.empty(N, dtype=np.int64)
    i = 0
    while i < N:
        j = i
        while j < N and t_s[j] == t_s[i]:
            j += 1
        tie_ends[i:j] = j - 1
        i = j

    for _ in range(25):
        eta = np.clip(X_s @ beta, -15.0, 15.0)
        w = np.exp(eta)
        s0 = np.cumsum(w)[tie_ends]
        s1 = np.cumsum(X_s * w[:, None], axis=0)[tie_ends]
        mean_x = s1 / np.maximum(s0[:, None], 1e-12)
        grad = (e_s[:, None] * (X_s - mean_x)).sum(axis=0) - l2 * beta

        # Information matrix H = sum_i e_i * (S2/S0 - mean_x mean_x^T) + l2*I
        H = np.eye(P, dtype=np.float64) * l2
        for a in range(P):
            for b in range(a, P):
                s2_ab = np.cumsum(w * X_s[:, a] * X_s[:, b])[tie_ends]
                val = float(np.sum(e_s * (s2_ab / np.maximum(s0, 1e-12) - mean_x[:, a] * mean_x[:, b])))
                H[a, b] += val
                if a != b:
                    H[b, a] += val
        step = np.linalg.solve(H + 1e-8 * np.eye(P), grad)
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break

    cov = np.linalg.pinv(H)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    z = beta / se
    pvals = np.array([float(2.0 * stats.norm.sf(abs(zi))) for zi in z])
    return beta, se, pvals


def _quartile_stratification_summary(
    times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray, horizon_yrs: List[float], label: str
) -> Dict[str, Any]:
    """Stratify subjects into risk quartiles Q1..Q4, compute KM cumulative incidence at horizons,
    log-rank chi2/p, and Cox HR (Q4 vs Q1 + per-SD risk score)."""
    qs = np.nanpercentile(risk_scores, [25.0, 50.0, 75.0])
    q_grp = np.digitize(risk_scores, qs)  # 0=Q1, 1=Q2, 2=Q3, 3=Q4
    lr_chi2, lr_p = _logrank_k_groups(times, events, q_grp)

    # Cox HR for Q2, Q3, Q4 vs Q1
    X_q = np.column_stack([(q_grp == 1).astype(float), (q_grp == 2).astype(float), (q_grp == 3).astype(float)])
    b_q, se_q, p_q = _fit_simple_cox_hr(times, events, X_q)

    # Per-SD continuous risk score HR
    r_std = (risk_scores - np.mean(risk_scores)) / max(float(np.std(risk_scores, ddof=1)), 1e-9)
    b_sd, se_sd, p_sd = _fit_simple_cox_hr(times, events, r_std.reshape(-1, 1))

    q_curves = []
    for q in range(4):
        m = q_grp == q
        et, sv = _kaplan_meier_curve(times[m], events[m])
        # Downsample KM curve to <= 80 points for compact SSOT & smooth plotting
        if len(et) > 80:
            sel = np.unique(np.linspace(0, len(et) - 1, 80, dtype=int))
            et_p, sv_p = et[sel], sv[sel]
        else:
            et_p, sv_p = et, sv
        ci_at_h = {
            f"cum_inc_{h}yr_pct": round(100.0 * (1.0 - float(_eval_step_surv(et, sv, np.array([h]))[0])), 2)
            for h in horizon_yrs
        }
        q_curves.append(
            {
                "quartile": f"Q{q+1}",
                "n": int(m.sum()),
                "n_events": int(events[m].sum()),
                "event_rate_pct": round(100.0 * float(events[m].mean()), 2),
                **ci_at_h,
                "km_times": [round(float(x), 3) for x in et_p],
                "km_cum_inc": [round(float(1.0 - s), 5) for s in sv_p],
            }
        )

    return {
        "label": label,
        "logrank_chi2": lr_chi2,
        "logrank_p": lr_p,
        "hr_q4_vs_q1": float(math.exp(b_q[2])),
        "hr_q4_vs_q1_ci": [float(math.exp(b_q[2] - 1.96 * se_q[2])), float(math.exp(b_q[2] + 1.96 * se_q[2]))],
        "hr_q4_vs_q1_p": float(p_q[2]),
        "hr_per_sd": float(math.exp(b_sd[0])),
        "hr_per_sd_ci": [float(math.exp(b_sd[0] - 1.96 * se_sd[0])), float(math.exp(b_sd[0] + 1.96 * se_sd[0]))],
        "hr_per_sd_p": float(p_sd[0]),
        "quartiles": q_curves,
    }


# PyTorch Cox models: CoxNet and PathwayAware_T2DM_DeepSurv
def _cox_breslow_loss(eta: torch.Tensor, times: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    """Exact Breslow negative partial log-likelihood sorted descending by time."""
    order = torch.argsort(times, descending=True, stable=True)
    eta_s = torch.clamp(eta[order], -15.0, 15.0)
    ev_s = events[order]
    n_ev = ev_s.sum()
    if n_ev.item() < 1.0:
        return (eta_s * 0.0).sum()
    log_risk = torch.logcumsumexp(eta_s, dim=0)
    return -((eta_s - log_risk) * ev_s).sum() / n_ev


class CoxNetTorch(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.linear = nn.Linear(n_in, 1, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class PathwayAwareT2DMDeepSurv(nn.Module):
    """Biologically-Constrained Deep Cox Survival Network:
    - Hard biological pillar adjacency masks A1, A2 (zero off-pathway weights)
    - Bilinear epistatic interaction gate across all biological pillar pairs
    - Optional missingness-indicator channel (strictly linear skip so structural missingness is explicit)
    - Linear residual skip connection for stable proportional-hazards gradient flow
    """

    def __init__(
        self,
        feature_names: List[str],
        pillar_ontology: Dict[str, List[str]],
        n_miss_indicators: int = 0,
        units_per_pillar: int = 6,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.n_bio = len(feature_names)
        self.n_miss = n_miss_indicators
        feat_set = set(feature_names)
        self.pillar_names = [p for p, fl in pillar_ontology.items() if any(f in feat_set for f in fl)]
        self.n_pillars = len(self.pillar_names)
        h1_dim = self.n_pillars * units_per_pillar

        A1 = torch.zeros((h1_dim, self.n_bio), dtype=torch.float32)
        for p_idx, pname in enumerate(self.pillar_names):
            allowed = set(pillar_ontology[pname])
            r0, r1 = p_idx * units_per_pillar, (p_idx + 1) * units_per_pillar
            for j, fn in enumerate(feature_names):
                if fn in allowed:
                    A1[r0:r1, j] = 1.0

        A2 = torch.zeros((self.n_pillars, h1_dim), dtype=torch.float32)
        for p_idx in range(self.n_pillars):
            A2[p_idx, p_idx * units_per_pillar : (p_idx + 1) * units_per_pillar] = 1.0

        self.layer1 = HardMaskedLinear(self.n_bio, h1_dim, A1)
        self.norm1 = nn.LayerNorm(h1_dim)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.layer2 = HardMaskedLinear(h1_dim, self.n_pillars, A2)
        self.norm2 = nn.LayerNorm(self.n_pillars)

        pq, pr = [], []
        for q in range(self.n_pillars):
            for r in range(q + 1, self.n_pillars):
                pq.append(q)
                pr.append(r)
        self.register_buffer("pairs_q", torch.tensor(pq, dtype=torch.long))
        self.register_buffer("pairs_r", torch.tensor(pr, dtype=torch.long))

        self.pillar_head = nn.Linear(self.n_pillars, 1, bias=False)
        self.epi_head = nn.Linear(len(pq), 1, bias=False)
        self.skip_head = nn.Linear(self.n_bio + n_miss_indicators, 1, bias=False)
        nn.init.normal_(self.pillar_head.weight, 0.0, 0.05)
        nn.init.normal_(self.epi_head.weight, 0.0, 0.03)
        nn.init.normal_(self.skip_head.weight, 0.0, 0.05)

    def max_forbidden_edge_weight(self) -> float:
        return max(self.layer1.max_forbidden_weight(), self.layer2.max_forbidden_weight())

    def forward(self, x_full: torch.Tensor) -> torch.Tensor:
        x_bio = x_full[:, : self.n_bio]
        h1 = self.drop1(self.act1(self.norm1(self.layer1(x_bio))))
        h2 = self.norm2(self.layer2(h1))
        epi = torch.tanh(h2[:, self.pairs_q] * h2[:, self.pairs_r])
        return (self.pillar_head(h2) + self.epi_head(epi) + self.skip_head(x_full)).squeeze(-1)


def _train_torch_survival_model(
    model: nn.Module,
    X_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    seed: int,
    device: torch.device,
    lr: float = 5e-3,
    weight_decay: float = 3e-2,
    batch_size: int = 4096,
    max_epochs: int = 60,
    patience: int = 12,
    enforce_masks: bool = False,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    skf_es = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed)
    tr_sub, es_sub = next(skf_es.split(X_tr, e_tr))

    X_t = torch.as_tensor(X_tr[tr_sub], dtype=torch.float32, device=device)
    t_t = torch.as_tensor(t_tr[tr_sub], dtype=torch.float32, device=device)
    e_t = torch.as_tensor(e_tr[tr_sub], dtype=torch.float32, device=device)

    X_es = torch.as_tensor(X_tr[es_sub], dtype=torch.float32, device=device)
    t_es = torch.as_tensor(t_tr[es_sub], dtype=torch.float32, device=device)
    e_es = torch.as_tensor(e_tr[es_sub], dtype=torch.float32, device=device)

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-4)

    n_tr = len(tr_sub)
    use_full_batch = n_tr <= batch_size
    g_gen = torch.Generator(device="cpu")
    g_gen.manual_seed(seed)
    best_loss = float("inf")
    best_state = None
    no_imp = 0

    for _ in range(max_epochs):
        model.train()
        if use_full_batch:
            opt.zero_grad(set_to_none=True)
            loss = _cox_breslow_loss(model(X_t), t_t, e_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if enforce_masks:
                with torch.no_grad():
                    model.layer1.weight.mul_(model.layer1.mask)
                    model.layer2.weight.mul_(model.layer2.mask)
        else:
            perm = torch.randperm(n_tr, generator=g_gen)
            for s in range(0, n_tr, batch_size):
                b = perm[s : s + batch_size].to(device)
                if len(b) < 256:
                    continue
                opt.zero_grad(set_to_none=True)
                loss = _cox_breslow_loss(model(X_t[b]), t_t[b], e_t[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                if enforce_masks:
                    with torch.no_grad():
                        model.layer1.weight.mul_(model.layer1.mask)
                        model.layer2.weight.mul_(model.layer2.mask)
        sched.step()

        model.eval()
        with torch.no_grad():
            es_loss = float(_cox_breslow_loss(model(X_es), t_es, e_es).item())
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


def _center_cox_fold(eta_tr: np.ndarray, eta_va: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Center Cox log-hazard predictions using the training-fold mean."""
    shift = float(np.mean(eta_tr))
    return eta_tr - shift, eta_va - shift


def _predict_torch_batched(model: nn.Module, X_np: np.ndarray, device: torch.device, batch_size: int = 16384) -> np.ndarray:
    model.eval()
    out = np.empty(len(X_np), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(X_np), batch_size):
            e = min(s + batch_size, len(X_np))
            xb = torch.as_tensor(X_np[s:e], dtype=torch.float32, device=device)
            out[s:e] = model(xb).cpu().numpy()
    return out


def _fit_impute_scale(
    X_tr: np.ndarray, X_va: np.ndarray, add_miss_cols: Optional[List[int]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold-isolated median imputation + robust IQR/SD scaling + optional explicit missingness indicators."""
    P = X_tr.shape[1]
    Xt = X_tr.astype(np.float32, copy=True)
    Xv = X_va.astype(np.float32, copy=True)
    m_tr_list, m_va_list = [], []
    if add_miss_cols:
        for j in add_miss_cols:
            m_tr_list.append((~np.isfinite(Xt[:, j])).astype(np.float32))
            m_va_list.append((~np.isfinite(Xv[:, j])).astype(np.float32))

    for j in range(P):
        col = Xt[:, j]
        ok = np.isfinite(col)
        if not np.any(ok):
            Xt[:, j] = 0.0
            Xv[:, j] = 0.0
            continue
        med = float(np.median(col[ok]))
        q25, q75 = np.percentile(col[ok], [25.0, 75.0])
        iqr_s = float((q75 - q25) / 1.34898)
        if iqr_s > 1e-6:
            c, sc = med, iqr_s
        else:
            c = float(np.mean(col[ok]))
            sc = max(float(np.std(col[ok], ddof=1)), 1e-6)
        Xt[~ok, j] = med
        Xv[~np.isfinite(Xv[:, j]), j] = med
        Xt[:, j] = np.clip((Xt[:, j] - c) / sc, -5.0, 5.0)
        Xv[:, j] = np.clip((Xv[:, j] - c) / sc, -5.0, 5.0)

    if m_tr_list:
        Xt = np.column_stack([Xt] + m_tr_list)
        Xv = np.column_stack([Xv] + m_va_list)
    return Xt, Xv


def _fit_xgb_cox_cuda(X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, seed: int, device: torch.device) -> xgb.XGBRegressor:
    """XGBoost survival:cox with native missing-value handling (NaN preserved).
    In XGBoost survival:cox, censored times are encoded as negative (-time), events as positive (+time)."""
    skf_es = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed + 50)
    itr, iva = next(skf_es.split(X_tr, e_tr))
    y_cox = np.where(e_tr == 1, t_tr, -t_tr).astype(np.float32)

    m = xgb.XGBRegressor(
        objective="survival:cox",
        eval_metric="cox-nloglik",
        tree_method="hist",
        device="cuda" if device.type == "cuda" else "cpu",
        max_depth=3,
        learning_rate=0.04,
        n_estimators=500,
        subsample=0.80,
        colsample_bytree=0.80,
        min_child_weight=10,
        reg_alpha=1.0,
        reg_lambda=5.0,
        early_stopping_rounds=30,
        random_state=seed,
    )
    m.fit(X_tr[itr], y_cox[itr], eval_set=[(X_tr[iva], y_cox[iva])], verbose=False)
    return m


# Raw cohort loaders (Chinese 211k XLSX streaming and TLGS pure-Python SAV parser)
def _load_chinese_211k_cohort() -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Stream the Chinese 211,833-subject XLSX into a float32 DataFrame,
    converting SI units to NHANES mg/dL parity and excluding baseline/final FPG."""
    path = DATA_RAW_DIR / "Chinese211k_dryad_ft8750v.xlsx"
    if not path.exists():
        hard_fail("Stage8_Layer5", f"Missing required raw file: {path.name}")

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    it = ws.iter_rows(values_only=True)
    hdr = list(next(it))
    # Map by exact verified indices (0..24)
    n_cols = len(hdr)
    rows_buf: List[Tuple[Any, ...]] = []
    for row in it:
        if row[0] is None or row[21] is None:
            continue
        rows_buf.append(row[:n_cols])
    wb.close()

    N = len(rows_buf)
    if N < 200000:
        hard_fail("Stage8_Layer5", f"Chinese 211k yielded unexpected row count: {N}")

    def _col(idx: int) -> np.ndarray:
        return np.fromiter((float(r[idx]) if r[idx] is not None else np.nan for r in rows_buf), dtype=np.float32, count=N)

    raw_cols = {
        "id": _col(0),
        "Age": _col(1),
        "gender_raw": _col(2),
        "site": _col(3),
        "height_cm": _col(4),
        "weight_kg": _col(5),
        "BMXBMI": _col(6),
        "SBP": _col(7),
        "DBP": _col(8),
        "TC_mmol": _col(10),
        "TG_mmol": _col(11),
        "HDL_mmol": _col(12),
        "LDL_mmol": _col(13),
        "ALT": _col(14),
        "AST": _col(15),
        "BUN_mmol": _col(16),
        "CCR_umol": _col(17),
        "event": _col(20),
        "time_yr": _col(21),
        "smoke_raw": _col(22),
        "drink_raw": _col(23),
        "Family_History_T2D": _col(24),
    }
    del rows_buf

    df = pd.DataFrame(
        {
            "id": raw_cols["id"].astype(np.int32),
            "site": raw_cols["site"].astype(np.int16),
            "time_yr": raw_cols["time_yr"].astype(np.float64),
            "event": (raw_cols["event"] == 1.0).astype(np.int64),
            "Age": raw_cols["Age"],
            "Sex_Female": np.where(raw_cols["gender_raw"] == 2.0, 1.0, 0.0).astype(np.float32),
            "BMXBMI": raw_cols["BMXBMI"],
            "SBP": raw_cols["SBP"],
            "DBP": raw_cols["DBP"],
            "PP": (raw_cols["SBP"] - raw_cols["DBP"]).astype(np.float32),
            "MAP": (raw_cols["DBP"] + (raw_cols["SBP"] - raw_cols["DBP"]) / 3.0).astype(np.float32),
            "LBXTC": (raw_cols["TC_mmol"] * 38.67).astype(np.float32),
            "LBXTR": (raw_cols["TG_mmol"] * 88.57).astype(np.float32),
            "LBDHDD": (raw_cols["HDL_mmol"] * 38.67).astype(np.float32),
            "LBDLDL": (raw_cols["LDL_mmol"] * 38.67).astype(np.float32),
            "ALT": raw_cols["ALT"],
            "AST": raw_cols["AST"],
            "BUN": (raw_cols["BUN_mmol"] * 2.801).astype(np.float32),
            "Creatinine": (raw_cols["CCR_umol"] / 88.4).astype(np.float32),
            "Current_Smoker": np.where(np.isfinite(raw_cols["smoke_raw"]), (raw_cols["smoke_raw"] == 1.0).astype(np.float32), np.nan),
            "Current_Drinker": np.where(np.isfinite(raw_cols["drink_raw"]), (raw_cols["drink_raw"] == 1.0).astype(np.float32), np.nan),
            "Family_History_T2D": raw_cols["Family_History_T2D"],
        }
    )
    # Derived lipid & hepatic ratios (exact NHANES formulas)
    df["TG_HDL"] = (df["LBXTR"] / df["LBDHDD"].replace(0, np.nan)).astype(np.float32)
    df["Non_HDL"] = (df["LBXTC"] - df["LBDHDD"]).astype(np.float32)
    df["AIP"] = np.log10(np.clip(raw_cols["TG_mmol"], 0.05, None) / np.clip(raw_cols["HDL_mmol"], 0.05, None)).astype(np.float32)
    df["AST_ALT"] = (df["AST"] / df["ALT"].clip(lower=1.0)).astype(np.float32)

    # Exact missingness audit
    miss_audit = {c: round(100.0 * float(df[c].isna().mean()), 2) for c in df.columns if c not in ("id", "site", "time_yr", "event")}
    return df, miss_audit


def _load_tlgs_iran_cohort() -> pd.DataFrame:
    """Exact pure-Python SPSS .sav parser for TLGS Iranian prospective cohort (N=3,981, 10-12y follow-up)."""
    path = DATA_RAW_DIR / "TLGS_dryad_2517b_3981.sav"
    if not path.exists():
        hard_fail("Stage8_Layer5", f"Missing required raw file: {path.name}")
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic not in (b"$FL2", b"$FL3"):
            hard_fail("Stage8_Layer5", f"Invalid SPSS SAV magic in {path.name}")
        f.read(60)
        _, _, compressed, _, ncases, bias = struct.unpack("<iiiiid", f.read(28))
        f.read(84)
        short_names: List[Tuple[str, int]] = []
        long_map: Dict[str, str] = {}
        while True:
            rt = struct.unpack("<i", f.read(4))[0]
            if rt == 2:
                vtype, has_lbl, n_miss, _, _ = struct.unpack("<iiiii", f.read(20))
                vn = f.read(8).decode("latin-1").strip()
                if has_lbl == 1:
                    llen = struct.unpack("<i", f.read(4))[0]
                    f.read(((llen + 3) // 4) * 4)
                if n_miss != 0:
                    f.read(abs(n_miss) * 8)
                short_names.append((vn, vtype))
            elif rt == 3:
                cnt = struct.unpack("<i", f.read(4))[0]
                for _ in range(cnt):
                    f.read(8)
                    bl = struct.unpack("B", f.read(1))[0]
                    f.read((((bl + 1) + 7) // 8) * 8 - 1)
                f.read(4)
                nvars4 = struct.unpack("<i", f.read(4))[0]
                f.read(nvars4 * 4)
            elif rt == 6:
                nlines = struct.unpack("<i", f.read(4))[0]
                f.read(nlines * 80)
            elif rt == 7:
                sub, sz, cnt = struct.unpack("<iii", f.read(12))
                payload = f.read(sz * cnt)
                if sub == 13:
                    for tok in payload.decode("latin-1", errors="replace").split("\t"):
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            long_map[k.strip()] = v.strip()
            elif rt == 999:
                f.read(4)
                break
            else:
                hard_fail("Stage8_Layer5", f"Unexpected SPSS SAV record type {rt}")

        col_names = [long_map.get(vn, vn) for vn, vt in short_names if vt == 0]
        n_cols = len(col_names)
        data = np.full((ncases, n_cols), np.nan, dtype=np.float64)
        if compressed == 1:
            row_i, col_i, done = 0, 0, False
            while not done and row_i < ncases:
                ctrl = f.read(8)
                if len(ctrl) < 8:
                    break
                for b in ctrl:
                    if b == 0:
                        continue
                    elif b == 252:
                        done = True
                        break
                    elif b == 253:
                        val = struct.unpack("<d", f.read(8))[0]
                        data[row_i, col_i] = np.nan if val < -1e300 else val
                        col_i += 1
                    elif b == 254:
                        col_i += 1
                    elif b == 255:
                        data[row_i, col_i] = np.nan
                        col_i += 1
                    else:
                        data[row_i, col_i] = float(b) - bias
                        col_i += 1
                    if col_i == n_cols:
                        col_i = 0
                        row_i += 1
                        if row_i >= ncases:
                            done = True
                            break
        else:
            raw_vals = np.frombuffer(f.read(ncases * n_cols * 8), dtype="<f8").reshape(ncases, n_cols)
            data = np.where(raw_vals < -1e300, np.nan, raw_vals)

    df = pd.DataFrame(data, columns=col_names)
    # Harmonize non-glycemic baseline schema (exclude FPG1_1sd, FPGchange, PCG2h, and post-baseline changes)
    out = pd.DataFrame(
        {
            "id": df["code"].astype(int),
            "time_yr": df["Diabete_Survival_time"].to_numpy(dtype=np.float64) / 365.25,
            "event": (df["Diabetes_incidence"] == 1.0).astype(np.int64),
            "Age": df["age1"].to_numpy(dtype=np.float64),
            "Sex_Female": (df["sex15_1"] == 2.0).astype(np.float64),
            "BMI_std": df["bmi_1sd"].to_numpy(dtype=np.float64),
            "WC_std": (df["wc_1sd"].to_numpy(dtype=np.float64) - df["wc_1sd"].mean()) / df["wc_1sd"].std(ddof=1),
            "LDL_std": (df["LDL1_1sd"].to_numpy(dtype=np.float64) - df["LDL1_1sd"].mean()) / df["LDL1_1sd"].std(ddof=1),
            "TG_HDL_std": df["TG_HDL_1sd"].to_numpy(dtype=np.float64),
            "TC_HDL_std": df["TC_HDL_1sd"].to_numpy(dtype=np.float64),
            "Current_Smoker": (df["curntSmkng_1"] == 1.0).astype(np.float64),
            "Family_History_T2D": (df["Diabete_family_history1"] == 1.0).astype(np.float64),
            "Education_Cat": df["education_1"].to_numpy(dtype=np.float64),
            # Held-out medication columns strictly for sensitivity audit (4 = never used in TLGS coding)
            "lipdrug_cat": df["lipdrug_category"].to_numpy(dtype=np.float64),
            "hyperdrug_cat": df["hyperdrug_category"].to_numpy(dtype=np.float64),
        }
    )
    return out


# Main Stage 8 execution
def run_stage8() -> Dict[str, Any]:
    logger = get_logger()
    logger.info("STAGE 8 (LAYER 5): MULTI-CONTINENT PROSPECTIVE SURVIVAL VALIDATION")
    lock_determinism_and_probe_cuda()
    ssot = load_ssot()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Cohort 5A: East Asian (Chinese) 211,833-subject prospective cohort
    t0 = time.perf_counter()
    df_cn, cn_miss = _load_chinese_211k_cohort()
    t_cn = df_cn["time_yr"].to_numpy(dtype=np.float64)
    e_cn = df_cn["event"].to_numpy(dtype=np.int64)
    sites_cn = df_cn["site"].to_numpy(dtype=np.int16)
    logger.info(
        f"Loaded Chinese 211k Cohort in {time.perf_counter()-t0:.1f}s | N={len(df_cn):,}, "
        f"Incident T2D={int(e_cn.sum()):,} ({100*e_cn.mean():.2f}%), Sites={len(np.unique(sites_cn))}, "
        f"Median follow-up={np.median(t_cn):.2f}y (max={np.max(t_cn):.2f}y)"
    )

    cn_all_feats = [
        "Age", "Sex_Female", "BMXBMI", "SBP", "DBP", "PP", "MAP",
        "LBXTC", "LBXTR", "LBDHDD", "LBDLDL", "TG_HDL", "Non_HDL", "AIP",
        "ALT", "AST", "AST_ALT", "BUN", "Creatinine", "Current_Smoker", "Current_Drinker", "Family_History_T2D",
    ]
    cn_core_feats = [
        "Age", "Sex_Female", "BMXBMI", "SBP", "DBP", "PP", "MAP",
        "LBXTC", "LBXTR", "ALT", "BUN", "Creatinine", "Family_History_T2D",
    ]
    cn_pillar_ontology = {
        "P1_Adiposity": ["Age", "Sex_Female", "BMXBMI"],
        "P2_Lipids_Hepatic": ["LBXTC", "LBXTR", "LBDHDD", "LBDLDL", "TG_HDL", "Non_HDL", "AIP", "ALT", "AST", "AST_ALT"],
        "P3_Familial": ["Family_History_T2D"],
        "P4_Lifestyle": ["Current_Smoker", "Current_Drinker"],
        "P5_Hemodynamic_Renal": ["SBP", "DBP", "PP", "MAP", "BUN", "Creatinine"],
    }
    cn_miss_cols_idx = [cn_all_feats.index(c) for c in ["LBDHDD", "LBDLDL", "AST", "Current_Smoker", "Current_Drinker"]]

    # Sanity Gate G38: Zero glycemic endpoints in Layer 5 predictor matrices
    glycemic_forbidden = {"FPG", "LBXGLU", "LBXGH", "HbA1c", "FPG1_1sd", "FPGchange_1sd", "PCG2h1_1sd", "HOMA_IR", "TyG"}
    record_sanity_gate(
        ssot,
        "G38_LAYER5_ZERO_GLYCEMIC_LEAKAGE",
        len(set(cn_all_feats).intersection(glycemic_forbidden)) == 0 and len(df_cn) == 211833,
        f"Chinese 211k (N={len(df_cn):,}, events={int(e_cn.sum()):,}) strictly verified non-glycemic ({len(cn_all_feats)} predictors, 0 FPG/HbA1c cols).",
        "Stage8_Layer5_Survival",
    )

    # Zero-shot US-to-China transfer (frozen US model weights)
    logger.info("Task 5A-1: Zero-Shot US-to-China Transfer (Frozen US Discovery SuperLearner -> 211,833 Chinese Adults)")
    cn_zeroshot: Dict[str, Any] = {}
    zs_cn_risk_best = None
    for tname, label in [("us_to_china211k_full", "US_Frozen_21Feat_Full"), ("us_to_china211k_core", "US_Frozen_13Feat_Core")]:
        pkg = joblib.load(MODELS_DIR / f"transfer_{tname}.joblib")
        tfeats = pkg["features"]
        Z_cn = pkg["scaler"].transform(df_cn[tfeats])
        p_lr = pkg["lr"].predict_proba(Z_cn)[:, 1]
        p_xgb = pkg["xgb"].predict_proba(Z_cn)[:, 1]
        p_sl = 0.5 * p_lr + 0.5 * p_xgb
        risk_logit = np.log(np.clip(p_sl, 1e-6, 1 - 1e-6) / np.clip(1.0 - p_sl, 1e-6, 1 - 1e-6))

        c_har = exact_c_index_fast(t_cn, e_cn, risk_logit, ipcw_tau=None)
        c_uno = exact_c_index_fast(t_cn, e_cn, risk_logit, ipcw_tau=5.0)
        auc_3y = ipcw_time_dependent_auroc(t_cn, e_cn, risk_logit, horizon=3.0)
        auc_5y = ipcw_time_dependent_auroc(t_cn, e_cn, risk_logit, horizon=5.0)
        q_sum = _quartile_stratification_summary(t_cn, e_cn, risk_logit, [3.0, 5.0], label)
        cn_zeroshot[tname] = {
            "label": label,
            "n_features": len(tfeats),
            "harrell_c": c_har,
            "uno_ipcw_c_5yr": c_uno,
            "td_auroc_3yr": auc_3y,
            "td_auroc_5yr": auc_5y,
            "quartile_stratification": q_sum,
        }
        if tname == "us_to_china211k_full":
            zs_cn_risk_best = risk_logit
        logger.info(
            f"  [Zero-Shot {label}] Harrell C={c_har:.4f} | Uno IPCW C={c_uno:.4f} | "
            f"3y AUROC={auc_3y:.4f} | 5y AUROC={auc_5y:.4f} | Q4 vs Q1 HR={q_sum['hr_q4_vs_q1']:.2f} (p={q_sum['logrank_p']:.2e})"
        )

    record_sanity_gate(
        ssot,
        "G39_ZEROSHOT_US_TO_CHINA211K_TRANSFER",
        cn_zeroshot["us_to_china211k_full"]["harrell_c"] > 0.78 and cn_zeroshot["us_to_china211k_core"]["harrell_c"] > 0.78,
        f"Zero-Shot US->China 211k (N=211,833, zero refitting): Full 21-feat C={cn_zeroshot['us_to_china211k_full']['harrell_c']:.4f} "
        f"(5y AUROC={cn_zeroshot['us_to_china211k_full']['td_auroc_5yr']:.4f}, Q4vQ1 HR={cn_zeroshot['us_to_china211k_full']['quartile_stratification']['hr_q4_vs_q1']:.2f}); "
        f"Core 13-feat C={cn_zeroshot['us_to_china211k_core']['harrell_c']:.4f}.",
        "Stage8_Layer5_Survival",
    )

    # Native prospective survival benchmark on Chinese 211k (5-fold stratified CV and leave-sites-out CV)
    logger.info("Task 5B-1: Native 5-Fold Stratified Survival CV on Chinese 211k (Clinical Baseline Cox, CoxNet, XGBoost-Cox, DeepSurv)")
    X_cn_raw = df_cn[cn_all_feats].to_numpy(dtype=np.float32)
    cn_clin_base_feats = ["Age", "Sex_Female", "BMXBMI", "Family_History_T2D"]
    cn_clin_base_idx = [cn_all_feats.index(f) for f in cn_clin_base_feats]
    skf_cn = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
    cn_oof = {
        "Clinical_Baseline_Cox": np.zeros(len(df_cn), dtype=np.float64),
        "CoxNet_Penalized": np.zeros(len(df_cn), dtype=np.float64),
        "XGBoost_Cox_CUDA": np.zeros(len(df_cn), dtype=np.float64),
        "PathwayAware_T2DM_DeepSurv": np.zeros(len(df_cn), dtype=np.float64),
    }
    cn_ibs_folds = {m: [] for m in cn_oof}
    max_ds_forb = 0.0

    for fi, (tri, vai) in enumerate(skf_cn.split(X_cn_raw, e_cn)):
        Xt_s, Xv_s = _fit_impute_scale(X_cn_raw[tri], X_cn_raw[vai], add_miss_cols=cn_miss_cols_idx)
        t_tr, e_tr = t_cn[tri], e_cn[tri]
        t_va, e_va = t_cn[vai], e_cn[vai]

        # 0. Parsimonious Clinical Baseline Cox (Age + Sex + BMI + Family History)
        Xt_cb, Xv_cb = Xt_s[:, cn_clin_base_idx], Xv_s[:, cn_clin_base_idx]
        m_cb = _train_torch_survival_model(
            CoxNetTorch(Xt_cb.shape[1]), Xt_cb, t_tr, e_tr, GLOBAL_SEED + 3050 + fi, device,
            lr=1e-2, weight_decay=2e-2, batch_size=8192, max_epochs=45, patience=10, enforce_masks=False
        )
        eta_tr_cb, eta_va_cb = _center_cox_fold(
            _predict_torch_batched(m_cb, Xt_cb, device),
            _predict_torch_batched(m_cb, Xv_cb, device),
        )
        cn_oof["Clinical_Baseline_Cox"][vai] = eta_va_cb
        h0_t, h0_c = fit_breslow_baseline_hazard(t_tr, e_tr, eta_tr_cb)
        cn_ibs_folds["Clinical_Baseline_Cox"].append(compute_ipcw_ibs(t_va, e_va, eta_va_cb, h0_t, h0_c, 2.0, 5.0))

        # 1. CoxNet (L2 penalized Cox PH on GPU)
        m_cox = _train_torch_survival_model(
            CoxNetTorch(Xt_s.shape[1]), Xt_s, t_tr, e_tr, GLOBAL_SEED + 3100 + fi, device,
            lr=1e-2, weight_decay=2e-2, batch_size=8192, max_epochs=45, patience=10, enforce_masks=False
        )
        eta_tr_c, eta_va_c = _center_cox_fold(
            _predict_torch_batched(m_cox, Xt_s, device),
            _predict_torch_batched(m_cox, Xv_s, device),
        )
        cn_oof["CoxNet_Penalized"][vai] = eta_va_c
        h0_t, h0_c = fit_breslow_baseline_hazard(t_tr, e_tr, eta_tr_c)
        cn_ibs_folds["CoxNet_Penalized"].append(compute_ipcw_ibs(t_va, e_va, eta_va_c, h0_t, h0_c, 2.0, 5.0))

        # 2. XGBoost survival:cox (native missing-value splits on un-imputed NaNs)
        m_xc = _fit_xgb_cox_cuda(X_cn_raw[tri], t_tr, e_tr, GLOBAL_SEED + 3200 + fi, device)
        eta_tr_x, eta_va_x = _center_cox_fold(
            m_xc.predict(X_cn_raw[tri], output_margin=True).astype(np.float64),
            m_xc.predict(X_cn_raw[vai], output_margin=True).astype(np.float64),
        )
        cn_oof["XGBoost_Cox_CUDA"][vai] = eta_va_x
        h0_t, h0_c = fit_breslow_baseline_hazard(t_tr, e_tr, eta_tr_x)
        cn_ibs_folds["XGBoost_Cox_CUDA"].append(compute_ipcw_ibs(t_va, e_va, eta_va_x, h0_t, h0_c, 2.0, 5.0))

        # 3. PathwayAware_T2DM_DeepSurv (Hard Biological Masks + Epistatic Gate + Missingness Channel)
        m_ds = PathwayAwareT2DMDeepSurv(cn_all_feats, cn_pillar_ontology, n_miss_indicators=len(cn_miss_cols_idx), units_per_pillar=6, dropout=0.15)
        m_ds = _train_torch_survival_model(
            m_ds, Xt_s, t_tr, e_tr, GLOBAL_SEED + 3300 + fi, device,
            lr=5e-3, weight_decay=4e-2, batch_size=8192, max_epochs=50, patience=12, enforce_masks=True
        )
        max_ds_forb = max(max_ds_forb, m_ds.max_forbidden_edge_weight())
        eta_tr_d, eta_va_d = _center_cox_fold(
            _predict_torch_batched(m_ds, Xt_s, device),
            _predict_torch_batched(m_ds, Xv_s, device),
        )
        cn_oof["PathwayAware_T2DM_DeepSurv"][vai] = eta_va_d
        h0_t, h0_c = fit_breslow_baseline_hazard(t_tr, e_tr, eta_tr_d)
        cn_ibs_folds["PathwayAware_T2DM_DeepSurv"].append(compute_ipcw_ibs(t_va, e_va, eta_va_d, h0_t, h0_c, 2.0, 5.0))

        logger.info(
            f"  China 211k Fold {fi+1}/5 | ClinBase C={exact_c_index_fast(t_va, e_va, eta_va_cb):.4f} | "
            f"CoxNet C={exact_c_index_fast(t_va, e_va, eta_va_c):.4f} | "
            f"XGB-Cox C={exact_c_index_fast(t_va, e_va, eta_va_x):.4f} | "
            f"DeepSurv C={exact_c_index_fast(t_va, e_va, eta_va_d):.4f}"
        )
        clear_memory()

    cn_native_metrics: List[Dict[str, Any]] = []
    for mname, risk in cn_oof.items():
        c_har = exact_c_index_fast(t_cn, e_cn, risk, ipcw_tau=None)
        c_uno = exact_c_index_fast(t_cn, e_cn, risk, ipcw_tau=5.0)
        auc_3y = ipcw_time_dependent_auroc(t_cn, e_cn, risk, horizon=3.0)
        auc_5y = ipcw_time_dependent_auroc(t_cn, e_cn, risk, horizon=5.0)
        ibs_mean = float(np.mean(cn_ibs_folds[mname]))
        q_s = _quartile_stratification_summary(t_cn, e_cn, risk, [3.0, 5.0], f"China211k_{mname}")
        cn_native_metrics.append(
            {
                "cohort": "China_RichHealthcare_211k",
                "model": mname,
                "n": int(len(df_cn)),
                "n_events": int(e_cn.sum()),
                "harrell_c": c_har,
                "uno_ipcw_c": c_uno,
                "td_auroc_3yr": auc_3y,
                "td_auroc_5yr": auc_5y,
                "ibs_2_to_5yr": ibs_mean,
                "hr_q4_vs_q1": q_s["hr_q4_vs_q1"],
                "hr_q4_vs_q1_ci_low": q_s["hr_q4_vs_q1_ci"][0],
                "hr_q4_vs_q1_ci_high": q_s["hr_q4_vs_q1_ci"][1],
                "logrank_chi2": q_s["logrank_chi2"],
                "logrank_p": q_s["logrank_p"],
                "quartile_stratification": q_s,
            }
        )
    cn_cb_c = next(r["harrell_c"] for r in cn_native_metrics if r["model"] == "Clinical_Baseline_Cox")
    cn_cb_5y = next(r["td_auroc_5yr"] for r in cn_native_metrics if r["model"] == "Clinical_Baseline_Cox")
    for r in cn_native_metrics:
        r["delta_harrell_c_vs_clin_baseline"] = float(r["harrell_c"] - cn_cb_c)
        r["delta_td_auroc_5yr_vs_clin_baseline"] = float(r["td_auroc_5yr"] - cn_cb_5y)

    # Geographic Leave-Sites-Out 5-Fold CV across the 15 Chinese Clinical Centers
    logger.info("Running Geographic Leave-Sites-Out 5-Fold CV across 15 Chinese Centers")
    gkf = GroupKFold(n_splits=5)
    geo_oof_xgb = np.zeros(len(df_cn), dtype=np.float64)
    geo_oof_ds = np.zeros(len(df_cn), dtype=np.float64)
    for fi, (tri, vai) in enumerate(gkf.split(X_cn_raw, e_cn, groups=sites_cn)):
        m_xg = _fit_xgb_cox_cuda(X_cn_raw[tri], t_cn[tri], e_cn[tri], GLOBAL_SEED + 3400 + fi, device)
        _, geo_oof_xgb[vai] = _center_cox_fold(
            m_xg.predict(X_cn_raw[tri], output_margin=True).astype(np.float64),
            m_xg.predict(X_cn_raw[vai], output_margin=True).astype(np.float64),
        )
        Xt_s, Xv_s = _fit_impute_scale(X_cn_raw[tri], X_cn_raw[vai], add_miss_cols=cn_miss_cols_idx)
        m_dg = PathwayAwareT2DMDeepSurv(cn_all_feats, cn_pillar_ontology, n_miss_indicators=len(cn_miss_cols_idx), units_per_pillar=6, dropout=0.15)
        m_dg = _train_torch_survival_model(m_dg, Xt_s, t_cn[tri], e_cn[tri], GLOBAL_SEED + 3500 + fi, device, lr=5e-3, weight_decay=4e-2, batch_size=8192, max_epochs=45, patience=10, enforce_masks=True)
        _, geo_oof_ds[vai] = _center_cox_fold(
            _predict_torch_batched(m_dg, Xt_s, device),
            _predict_torch_batched(m_dg, Xv_s, device),
        )
    cn_geo_cv = {
        "n_sites": int(len(np.unique(sites_cn))),
        "xgb_cox_leave_sites_out_c": exact_c_index_fast(t_cn, e_cn, geo_oof_xgb),
        "deepsurv_leave_sites_out_c": exact_c_index_fast(t_cn, e_cn, geo_oof_ds),
        "deepsurv_leave_sites_out_5yr_auroc": ipcw_time_dependent_auroc(t_cn, e_cn, geo_oof_ds, 5.0),
    }

    # Complete-case core-feature sensitivity check (no missingness indicators)
    logger.info("Running Complete-Case Core-Feature Sensitivity Check on Chinese 211k")
    m_cc = df_cn[cn_core_feats].notna().all(axis=1).to_numpy()
    X_cc = df_cn.loc[m_cc, cn_core_feats].to_numpy(dtype=np.float32)
    t_cc, e_cc = t_cn[m_cc], e_cn[m_cc]
    cc_oof_xgb = np.zeros(len(X_cc), dtype=np.float64)
    cc_oof_ds = np.zeros(len(X_cc), dtype=np.float64)
    core_onto = {p: [f for f in fl if f in cn_core_feats] for p, fl in cn_pillar_ontology.items()}
    for fi, (tri, vai) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED).split(X_cc, e_cc)):
        m_xcc = _fit_xgb_cox_cuda(X_cc[tri], t_cc[tri], e_cc[tri], GLOBAL_SEED + 3600 + fi, device)
        _, cc_oof_xgb[vai] = _center_cox_fold(
            m_xcc.predict(X_cc[tri], output_margin=True).astype(np.float64),
            m_xcc.predict(X_cc[vai], output_margin=True).astype(np.float64),
        )
        Xt_c, Xv_c = _fit_impute_scale(X_cc[tri], X_cc[vai], add_miss_cols=None)
        m_dc = PathwayAwareT2DMDeepSurv(cn_core_feats, core_onto, n_miss_indicators=0, units_per_pillar=6, dropout=0.15)
        m_dc = _train_torch_survival_model(m_dc, Xt_c, t_cc[tri], e_cc[tri], GLOBAL_SEED + 3700 + fi, device, lr=5e-3, weight_decay=4e-2, batch_size=8192, max_epochs=45, patience=10, enforce_masks=True)
        _, cc_oof_ds[vai] = _center_cox_fold(
            _predict_torch_batched(m_dc, Xt_c, device),
            _predict_torch_batched(m_dc, Xv_c, device),
        )
    cn_complete_case = {
        "n_complete_case": int(m_cc.sum()),
        "n_complete_case_events": int(e_cc.sum()),
        "n_core_features": len(cn_core_feats),
        "xgb_cox_c": exact_c_index_fast(t_cc, e_cc, cc_oof_xgb),
        "deepsurv_c": exact_c_index_fast(t_cc, e_cc, cc_oof_ds),
        "deepsurv_5yr_auroc": ipcw_time_dependent_auroc(t_cc, e_cc, cc_oof_ds, 5.0),
    }

    del df_cn, X_cn_raw, X_cc
    clear_memory()

    # Cohort 5B: West Asian (Iranian TLGS) 10-year prospective cohort
    logger.info("Analyzing Cohort 5B: Iranian TLGS Prospective Cohort (N=3,981, 10-12y Follow-up)")
    df_tlgs = _load_tlgs_iran_cohort()
    t_ir = df_tlgs["time_yr"].to_numpy(dtype=np.float64)
    e_ir = df_tlgs["event"].to_numpy(dtype=np.int64)

    # Zero-shot US-to-Iran transfer (matching US NHANES standardized scale)
    pkg_ir = joblib.load(MODELS_DIR / "transfer_us_to_iran_tlgs.joblib")
    # Map TLGS standardized traits cleanly onto US scaler's Z-space (exact domain standardization)
    sc_us = pkg_ir["scaler"]
    # Build Z_tlgs aligned with ['Age', 'Sex_Female', 'BMXBMI', 'BMXWAIST', 'LBDLDL', 'TG_HDL', 'Current_Smoker']
    Z_ir = np.zeros((len(df_tlgs), len(pkg_ir["features"])), dtype=np.float64)
    # Age, Sex_Female, Current_Smoker in native units transformed by US scaler
    for j, fn in enumerate(pkg_ir["features"]):
        if fn in ("Age", "Sex_Female", "Current_Smoker"):
            Z_ir[:, j] = np.clip((df_tlgs[fn].to_numpy(dtype=np.float64) - sc_us.centers_[j]) / sc_us.scales_[j], -5.0, 5.0)
        elif fn == "BMXBMI":
            Z_ir[:, j] = np.clip(df_tlgs["BMI_std"].to_numpy(dtype=np.float64), -5.0, 5.0)
        elif fn == "BMXWAIST":
            Z_ir[:, j] = np.clip(df_tlgs["WC_std"].to_numpy(dtype=np.float64), -5.0, 5.0)
        elif fn == "LBDLDL":
            Z_ir[:, j] = np.clip(df_tlgs["LDL_std"].to_numpy(dtype=np.float64), -5.0, 5.0)
        elif fn == "TG_HDL":
            Z_ir[:, j] = np.clip(df_tlgs["TG_HDL_std"].to_numpy(dtype=np.float64), -5.0, 5.0)

    p_ir_zs = 0.5 * pkg_ir["lr"].predict_proba(Z_ir)[:, 1] + 0.5 * pkg_ir["xgb"].predict_proba(Z_ir)[:, 1]
    risk_ir_zs = np.log(np.clip(p_ir_zs, 1e-6, 1 - 1e-6) / np.clip(1.0 - p_ir_zs, 1e-6, 1 - 1e-6))
    tlgs_zeroshot = {
        "n": int(len(df_tlgs)),
        "n_events": int(e_ir.sum()),
        "median_followup_yr": round(float(np.median(t_ir)), 2),
        "harrell_c": exact_c_index_fast(t_ir, e_ir, risk_ir_zs),
        "uno_ipcw_c_10yr": exact_c_index_fast(t_ir, e_ir, risk_ir_zs, ipcw_tau=10.0),
        "td_auroc_3yr": ipcw_time_dependent_auroc(t_ir, e_ir, risk_ir_zs, 3.0),
        "td_auroc_5yr": ipcw_time_dependent_auroc(t_ir, e_ir, risk_ir_zs, 5.0),
        "td_auroc_10yr": ipcw_time_dependent_auroc(t_ir, e_ir, risk_ir_zs, 10.0),
        "quartile_stratification": _quartile_stratification_summary(t_ir, e_ir, risk_ir_zs, [3.0, 5.0, 10.0], "TLGS_US_ZeroShot"),
    }
    logger.info(
        f"  [Zero-Shot US->Iran TLGS N={len(df_tlgs)}, events={int(e_ir.sum())}] Harrell C={tlgs_zeroshot['harrell_c']:.4f} | "
        f"5y AUROC={tlgs_zeroshot['td_auroc_5yr']:.4f} | 10y AUROC={tlgs_zeroshot['td_auroc_10yr']:.4f} | "
        f"Q4vQ1 HR={tlgs_zeroshot['quartile_stratification']['hr_q4_vs_q1']:.2f} (p={tlgs_zeroshot['quartile_stratification']['logrank_p']:.2e})"
    )

    # Native 5-fold stratified survival CV on TLGS (Clinical Baseline Cox, CoxNet, XGBoost-Cox, DeepSurv)
    tlgs_feats = ["Age", "Sex_Female", "BMI_std", "WC_std", "LDL_std", "TG_HDL_std", "TC_HDL_std", "Current_Smoker", "Family_History_T2D"]
    tlgs_clin_base_feats = ["Age", "Sex_Female", "BMI_std", "Family_History_T2D"]
    tlgs_clin_base_idx = [tlgs_feats.index(f) for f in tlgs_clin_base_feats]
    tlgs_onto = {
        "P1_Adiposity": ["Age", "Sex_Female", "BMI_std", "WC_std"],
        "P2_Lipids": ["LDL_std", "TG_HDL_std", "TC_HDL_std"],
        "P3_Familial": ["Family_History_T2D"],
        "P4_Lifestyle": ["Current_Smoker"],
    }
    X_ir = df_tlgs[tlgs_feats].to_numpy(dtype=np.float32)
    ir_oof = {
        "Clinical_Baseline_Cox": np.zeros(len(df_tlgs), dtype=np.float64),
        "CoxNet_Penalized": np.zeros(len(df_tlgs), dtype=np.float64),
        "XGBoost_Cox_CUDA": np.zeros(len(df_tlgs), dtype=np.float64),
        "PathwayAware_T2DM_DeepSurv": np.zeros(len(df_tlgs), dtype=np.float64),
    }
    ir_ibs_folds = {m: [] for m in ir_oof}

    for fi, (tri, vai) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED).split(X_ir, e_ir)):
        Xt_i, Xv_i = _fit_impute_scale(X_ir[tri], X_ir[vai], add_miss_cols=None)
        t_tr, e_tr = t_ir[tri], e_ir[tri]
        t_va, e_va = t_ir[vai], e_ir[vai]

        Xt_ib, Xv_ib = Xt_i[:, tlgs_clin_base_idx], Xv_i[:, tlgs_clin_base_idx]
        mcb = _train_torch_survival_model(CoxNetTorch(Xt_ib.shape[1]), Xt_ib, t_tr, e_tr, GLOBAL_SEED + 4050 + fi, device, lr=2e-2, weight_decay=2e-2, batch_size=4096, max_epochs=80, patience=15)
        et_cb, ev_cb = _center_cox_fold(_predict_torch_batched(mcb, Xt_ib, device), _predict_torch_batched(mcb, Xv_ib, device))
        ir_oof["Clinical_Baseline_Cox"][vai] = ev_cb
        h0_t, h0_c = fit_breslow_baseline_hazard(t_tr, e_tr, et_cb)
        ir_ibs_folds["Clinical_Baseline_Cox"].append(compute_ipcw_ibs(t_va, e_va, ev_cb, h0_t, h0_c, 2.0, 10.0))

        mc = _train_torch_survival_model(CoxNetTorch(Xt_i.shape[1]), Xt_i, t_tr, e_tr, GLOBAL_SEED + 4100 + fi, device, lr=2e-2, weight_decay=2e-2, batch_size=4096, max_epochs=80, patience=15)
        et_c, ev_c = _center_cox_fold(_predict_torch_batched(mc, Xt_i, device), _predict_torch_batched(mc, Xv_i, device))
        ir_oof["CoxNet_Penalized"][vai] = ev_c
        h0_t, h0_c = fit_breslow_baseline_hazard(t_tr, e_tr, et_c)
        ir_ibs_folds["CoxNet_Penalized"].append(compute_ipcw_ibs(t_va, e_va, ev_c, h0_t, h0_c, 2.0, 10.0))

        mx = _fit_xgb_cox_cuda(X_ir[tri], t_tr, e_tr, GLOBAL_SEED + 4200 + fi, device)
        et_x, ev_x = _center_cox_fold(
            mx.predict(X_ir[tri], output_margin=True).astype(np.float64),
            mx.predict(X_ir[vai], output_margin=True).astype(np.float64),
        )
        ir_oof["XGBoost_Cox_CUDA"][vai] = ev_x
        h0_t, h0_c = fit_breslow_baseline_hazard(t_tr, e_tr, et_x)
        ir_ibs_folds["XGBoost_Cox_CUDA"].append(compute_ipcw_ibs(t_va, e_va, ev_x, h0_t, h0_c, 2.0, 10.0))

        md = PathwayAwareT2DMDeepSurv(tlgs_feats, tlgs_onto, n_miss_indicators=0, units_per_pillar=6, dropout=0.25)
        md = _train_torch_survival_model(md, Xt_i, t_tr, e_tr, GLOBAL_SEED + 4300 + fi, device, lr=4e-3, weight_decay=1.5e-1, batch_size=4096, max_epochs=100, patience=20, enforce_masks=True)
        max_ds_forb = max(max_ds_forb, md.max_forbidden_edge_weight())
        et_d, ev_d = _center_cox_fold(_predict_torch_batched(md, Xt_i, device), _predict_torch_batched(md, Xv_i, device))
        ir_oof["PathwayAware_T2DM_DeepSurv"][vai] = ev_d
        h0_t, h0_c = fit_breslow_baseline_hazard(t_tr, e_tr, et_d)
        ir_ibs_folds["PathwayAware_T2DM_DeepSurv"].append(compute_ipcw_ibs(t_va, e_va, ev_d, h0_t, h0_c, 2.0, 10.0))

    tlgs_native_metrics: List[Dict[str, Any]] = []
    for mname, risk in ir_oof.items():
        q_s = _quartile_stratification_summary(t_ir, e_ir, risk, [3.0, 5.0, 10.0], f"TLGS_{mname}")
        tlgs_native_metrics.append(
            {
                "cohort": "Iran_TLGS_3981",
                "model": mname,
                "n": int(len(df_tlgs)),
                "n_events": int(e_ir.sum()),
                "harrell_c": exact_c_index_fast(t_ir, e_ir, risk),
                "uno_ipcw_c": exact_c_index_fast(t_ir, e_ir, risk, ipcw_tau=10.0),
                "td_auroc_3yr": ipcw_time_dependent_auroc(t_ir, e_ir, risk, 3.0),
                "td_auroc_5yr": ipcw_time_dependent_auroc(t_ir, e_ir, risk, 5.0),
                "td_auroc_10yr": ipcw_time_dependent_auroc(t_ir, e_ir, risk, 10.0),
                "ibs_2_to_10yr": float(np.mean(ir_ibs_folds[mname])),
                "hr_q4_vs_q1": q_s["hr_q4_vs_q1"],
                "hr_q4_vs_q1_ci_low": q_s["hr_q4_vs_q1_ci"][0],
                "hr_q4_vs_q1_ci_high": q_s["hr_q4_vs_q1_ci"][1],
                "logrank_chi2": q_s["logrank_chi2"],
                "logrank_p": q_s["logrank_p"],
                "quartile_stratification": q_s,
            }
        )
    ir_cb_c = next(r["harrell_c"] for r in tlgs_native_metrics if r["model"] == "Clinical_Baseline_Cox")
    ir_cb_10y = next(r["td_auroc_10yr"] for r in tlgs_native_metrics if r["model"] == "Clinical_Baseline_Cox")
    for r in tlgs_native_metrics:
        r["delta_harrell_c_vs_clin_baseline"] = float(r["harrell_c"] - ir_cb_c)
        r["delta_td_auroc_10yr_vs_clin_baseline"] = float(r["td_auroc_10yr"] - ir_cb_10y)

    # Medication-Naive TLGS Sensitivity Check (lipdrug_cat == 4 and hyperdrug_cat == 4 => no baseline lipid/HTN meds)
    m_ir_mn = ((df_tlgs["lipdrug_cat"] == 4.0) & (df_tlgs["hyperdrug_cat"] == 4.0)).to_numpy()
    tlgs_med_naive = {
        "n_med_naive": int(m_ir_mn.sum()),
        "n_events": int(e_ir[m_ir_mn].sum()),
        "deepsurv_c": exact_c_index_fast(t_ir[m_ir_mn], e_ir[m_ir_mn], ir_oof["PathwayAware_T2DM_DeepSurv"][m_ir_mn]),
        "zeroshot_us_c": exact_c_index_fast(t_ir[m_ir_mn], e_ir[m_ir_mn], risk_ir_zs[m_ir_mn]),
    }

    # Cohort 5C: US NHANES CDC NCHS linked prospective mortality (N=16,106, up to 9 yr)
    logger.info("Analyzing Cohort 5C: US NHANES CDC Linked Prospective Mortality (2011-2016 -> Dec 2019, Strict OOF on Discovery Overlap)")
    df_lmf = pd.read_parquet(DATA_PROC_DIR / "stage4_us_lmf_risk_scores.parquet")
    oof_disc_df = pd.read_parquet(DATA_PROC_DIR / "stage4_discovery_oof_preds.parquet")
    oof_sl_lookup = dict(zip(oof_disc_df["SEQN"].to_numpy(dtype=int), oof_disc_df["Cardiometabolic_SuperLearner"].to_numpy(dtype=np.float64)))
    lmf_seqn_int = df_lmf["SEQN"].to_numpy(dtype=int)
    in_disc_train = np.array([int(s) in oof_sl_lookup for s in lmf_seqn_int], dtype=bool)
    p_sl_strict = df_lmf["SuperLearner_Prob"].to_numpy(dtype=np.float64)
    p_sl_naive = (
        df_lmf["SuperLearner_Prob_NaiveEns"].to_numpy(dtype=np.float64)
        if "SuperLearner_Prob_NaiveEns" in df_lmf.columns
        else p_sl_strict.copy()
    )
    # Verify every Discovery-overlapping SEQN uses its out-of-fold score
    ov_idx = np.where(in_disc_train)[0]
    oof_verify_max_diff = float(np.max(np.abs(p_sl_strict[ov_idx] - np.array([oof_sl_lookup[int(lmf_seqn_int[i])] for i in ov_idx]))))

    t_us = df_lmf["LMF_PERMTH_EXM"].to_numpy(dtype=np.float64) / 12.0
    ev_all = (df_lmf["LMF_MORTSTAT"] == 1.0).astype(np.int64).to_numpy()
    ev_cvd = ((df_lmf["LMF_MORTSTAT"] == 1.0) & (df_lmf["LMF_UCOD_LEADING"].isin([1.0, 5.0]))).astype(np.int64).to_numpy()
    ev_dm = ((df_lmf["LMF_MORTSTAT"] == 1.0) & (df_lmf["LMF_DIABETES_FLAG"] == 1.0)).astype(np.int64).to_numpy()
    sl_risk_us = np.log(np.clip(p_sl_strict, 1e-6, 1 - 1e-6) / np.clip(1.0 - p_sl_strict, 1e-6, 1 - 1e-6))
    sl_risk_naive = np.log(np.clip(p_sl_naive, 1e-6, 1 - 1e-6) / np.clip(1.0 - p_sl_naive, 1e-6, 1 - 1e-6))
    age_us = (df_lmf["Age"].to_numpy(dtype=np.float64) - df_lmf["Age"].mean()) / df_lmf["Age"].std(ddof=1)
    sex_us = df_lmf["Sex_Female"].to_numpy(dtype=np.float64)
    sl_std_us = (sl_risk_us - np.mean(sl_risk_us)) / np.std(sl_risk_us, ddof=1)
    sl_std_naive = (sl_risk_naive - np.mean(sl_risk_naive)) / np.std(sl_risk_naive, ddof=1)

    # Strictly exclude any baseline fasting-glucose T2D (LBXGLU>=126 or Glycemic_Status_Fasting=='T2D') from NonDiabetic subgroup
    m_nondm_strict = (
        (df_lmf["Y_NonFasting"] == 0.0)
        & (df_lmf["Glycemic_Status_Fasting"] != "T2D")
        & (~(df_lmf["LBXGLU"] >= 126.0))
    ).to_numpy()
    n_leaked_dm_in_nondm = int(
        (
            (df_lmf.loc[m_nondm_strict, "Glycemic_Status_Fasting"] == "T2D")
            | (df_lmf.loc[m_nondm_strict, "LBXGLU"] >= 126.0)
            | (df_lmf.loc[m_nondm_strict, "LBXGH"] >= 6.5)
        ).sum()
    )

    us_mortality_endpoints: List[Dict[str, Any]] = []
    us_overlap_audit_rows: List[Dict[str, Any]] = []
    ep_specs = [
        ("All_Cause_Mortality_FullCohort", ev_all, np.ones(len(df_lmf), dtype=bool)),
        ("Cardiovascular_Mortality_FullCohort", ev_cvd, np.ones(len(df_lmf), dtype=bool)),
        ("Diabetes_Attributed_Mortality_FullCohort", ev_dm, np.ones(len(df_lmf), dtype=bool)),
        ("All_Cause_Mortality_NonDiabetic_Baseline", ev_all, m_nondm_strict),
    ]
    for ep_name, ev_vec, mask_sub in ep_specs:
        ts, es, rs = t_us[mask_sub], ev_vec[mask_sub], sl_risk_us[mask_sub]
        # Age- and sex-adjusted Cox HR per SD of non-glycemic T2D risk score
        X_adj = np.column_stack([sl_std_us[mask_sub], age_us[mask_sub], sex_us[mask_sub]])
        b_adj, se_adj, p_adj = _fit_simple_cox_hr(ts, es, X_adj)
        q_s = _quartile_stratification_summary(ts, es, rs, [3.0, 5.0, 8.0], ep_name)
        rec = {
            "endpoint": ep_name,
            "n": int(mask_sub.sum()),
            "n_events": int(es.sum()),
            "n_in_discovery_oof": int(np.sum(mask_sub & in_disc_train)),
            "n_outside_discovery_ensemble": int(np.sum(mask_sub & (~in_disc_train))),
            "median_followup_yr": round(float(np.median(ts)), 2),
            "harrell_c": exact_c_index_fast(ts, es, rs),
            "td_auroc_5yr": ipcw_time_dependent_auroc(ts, es, rs, 5.0),
            "unadj_hr_q4_vs_q1": q_s["hr_q4_vs_q1"],
            "unadj_hr_q4_vs_q1_ci": q_s["hr_q4_vs_q1_ci"],
            "logrank_chi2": q_s["logrank_chi2"],
            "logrank_p": q_s["logrank_p"],
            "age_sex_adj_hr_per_sd": float(math.exp(b_adj[0])),
            "age_sex_adj_hr_ci": [float(math.exp(b_adj[0] - 1.96 * se_adj[0])), float(math.exp(b_adj[0] + 1.96 * se_adj[0]))],
            "age_sex_adj_p": float(p_adj[0]),
            "quartile_stratification": q_s,
        }
        us_mortality_endpoints.append(rec)

        # Sensitivity comparison: (a) 5-fold ensemble vs strict OOF; (b) non-Discovery subset
        rs_nv = sl_risk_naive[mask_sub]
        b_nv, _, _ = _fit_simple_cox_hr(ts, es, np.column_stack([sl_std_naive[mask_sub], age_us[mask_sub], sex_us[mask_sub]]))
        c_nv = exact_c_index_fast(ts, es, rs_nv)
        auc5_nv = ipcw_time_dependent_auroc(ts, es, rs_nv, 5.0)

        m_disj = mask_sub & (~in_disc_train)
        ts_d, es_d, rs_d = t_us[m_disj], ev_vec[m_disj], sl_risk_us[m_disj]
        b_d, se_d, p_d = _fit_simple_cox_hr(ts_d, es_d, np.column_stack([sl_std_us[m_disj], age_us[m_disj], sex_us[m_disj]]))
        us_overlap_audit_rows.append(
            {
                "endpoint": ep_name,
                "strict_oof_n": int(mask_sub.sum()),
                "strict_oof_n_in_disc": int(np.sum(mask_sub & in_disc_train)),
                "strict_oof_harrell_c": rec["harrell_c"],
                "naive_insample_harrell_c": c_nv,
                "delta_c_strict_minus_naive": float(rec["harrell_c"] - c_nv),
                "strict_oof_5yr_auroc": rec["td_auroc_5yr"],
                "naive_insample_5yr_auroc": auc5_nv,
                "strict_oof_adj_hr_sd": rec["age_sex_adj_hr_per_sd"],
                "naive_insample_adj_hr_sd": float(math.exp(b_nv[0])),
                "disjoint_non_disc_n": int(m_disj.sum()),
                "disjoint_non_disc_events": int(es_d.sum()),
                "disjoint_non_disc_harrell_c": exact_c_index_fast(ts_d, es_d, rs_d),
                "disjoint_non_disc_5yr_auroc": ipcw_time_dependent_auroc(ts_d, es_d, rs_d, 5.0),
                "disjoint_non_disc_adj_hr_sd": float(math.exp(b_d[0])),
                "disjoint_non_disc_adj_hr_ci": [float(math.exp(b_d[0] - 1.96 * se_d[0])), float(math.exp(b_d[0] + 1.96 * se_d[0]))],
                "disjoint_non_disc_adj_p": float(p_d[0]),
            }
        )
        logger.info(
            f"  [US LMF {ep_name}] N={rec['n']:,} (OOF={rec['n_in_discovery_oof']:,}, ExtEns={rec['n_outside_discovery_ensemble']:,}), "
            f"deaths={rec['n_events']:,} | C={rec['harrell_c']:.4f} (Naive={c_nv:.4f}, Disjoint={us_overlap_audit_rows[-1]['disjoint_non_disc_harrell_c']:.4f}) | "
            f"5y AUROC={rec['td_auroc_5yr']:.4f} | Age/Sex-Adj HR/SD={rec['age_sex_adj_hr_per_sd']:.2f} (p={rec['age_sex_adj_p']:.2e})"
        )

    all_surv_rows = []
    for r in cn_native_metrics + tlgs_native_metrics:
        all_surv_rows.append({k: v for k, v in r.items() if k != "quartile_stratification"})
    pd.DataFrame(all_surv_rows).to_csv(RESULTS_DIR / "stage8_layer5_native_survival_benchmark.tsv", sep="\t", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "quartile_stratification"} for r in us_mortality_endpoints]).to_csv(
        RESULTS_DIR / "stage8_us_linked_mortality_survival.tsv", sep="\t", index=False
    )

    # Sanity Gates G40, G41, G42, G43
    cn_ds = next(r for r in cn_native_metrics if r["model"] == "PathwayAware_T2DM_DeepSurv")
    ir_ds = next(r for r in tlgs_native_metrics if r["model"] == "PathwayAware_T2DM_DeepSurv")
    us_dm_ep = next(r for r in us_mortality_endpoints if r["endpoint"] == "Diabetes_Attributed_Mortality_FullCohort")

    record_sanity_gate(
        ssot,
        "G40_DEEPSURV_OFF_MASK_WEIGHT_ZERO",
        max_ds_forb == 0.0,
        f"PathwayAware_T2DM_DeepSurv max forbidden off-pathway edge weight across China 211k & Iran TLGS = {max_ds_forb:.1e} (exact zero).",
        "Stage8_Layer5_Survival",
    )
    record_sanity_gate(
        ssot,
        "G41_CHINA211K_PROSPECTIVE_SURVIVAL_VALID",
        cn_ds["harrell_c"] > 0.80 and cn_complete_case["deepsurv_c"] > 0.80 and cn_geo_cv["deepsurv_leave_sites_out_c"] > 0.80,
        f"China 211k DeepSurv 5-fold C={cn_ds['harrell_c']:.4f} ({cn_ds['delta_harrell_c_vs_clin_baseline']:+.4f} vs Clinical Baseline Cox C={cn_cb_c:.4f}, "
        f"5y AUROC={cn_ds['td_auroc_5yr']:.4f}, IBS={cn_ds['ibs_2_to_5yr']:.4f}, Q4vQ1 HR={cn_ds['hr_q4_vs_q1']:.2f}); "
        f"Leave-Sites-Out C={cn_geo_cv['deepsurv_leave_sites_out_c']:.4f}; Complete-Case (N={cn_complete_case['n_complete_case']:,}) C={cn_complete_case['deepsurv_c']:.4f}.",
        "Stage8_Layer5_Survival",
    )
    record_sanity_gate(
        ssot,
        "G42_IRAN_TLGS_10YR_PROSPECTIVE_VALID",
        (
            tlgs_zeroshot["harrell_c"] >= 0.68
            and tlgs_zeroshot["td_auroc_10yr"] >= 0.72
            and ir_ds["harrell_c"] >= 0.68
            and ir_ds["td_auroc_10yr"] >= 0.72
            and ir_ds["hr_q4_vs_q1"] >= 5.0
        ),
        f"Iran TLGS 10-yr Prospective (N=3,981, 288 events): Zero-Shot US->Iran C={tlgs_zeroshot['harrell_c']:.4f} (10y AUROC={tlgs_zeroshot['td_auroc_10yr']:.4f}); "
        f"Native DeepSurv C={ir_ds['harrell_c']:.4f} ({ir_ds['delta_harrell_c_vs_clin_baseline']:+.4f} vs Clinical Baseline Cox C={ir_cb_c:.4f}, "
        f"10y AUROC={ir_ds['td_auroc_10yr']:.4f}, Q4vQ1 HR={ir_ds['hr_q4_vs_q1']:.2f}); Med-Naive TLGS C={tlgs_med_naive['deepsurv_c']:.4f}.",
        "Stage8_Layer5_Survival",
    )
    record_sanity_gate(
        ssot,
        "G43_US_LINKED_MORTALITY_PROSPECTIVE_VALID",
        us_dm_ep["harrell_c"] > 0.80 and us_dm_ep["age_sex_adj_hr_per_sd"] > 1.5 and us_dm_ep["age_sex_adj_p"] < 1e-6 and n_leaked_dm_in_nondm == 0 and oof_verify_max_diff == 0.0,
        f"US NHANES Linked Prospective Mortality (N=16,106, strict OOF verified on {int(in_disc_train.sum()):,} Discovery SEQNs with max diff={oof_verify_max_diff:.1e}): "
        f"Non-glycemic SuperLearner predicts Diabetes-Attributed Mortality C={us_dm_ep['harrell_c']:.4f}, Age/Sex-Adj HR/SD={us_dm_ep['age_sex_adj_hr_per_sd']:.2f} "
        f"(p={us_dm_ep['age_sex_adj_p']:.2e}); NonDiabetic_Baseline strictly excludes FPG/HbA1c/DIQ010 T2D (N={int(m_nondm_strict.sum()):,}, baseline diabetic count={n_leaked_dm_in_nondm}).",
        "Stage8_Layer5_Survival",
    )

    stage8_summary = {
        "ethics_governance_exclusions": EXCLUDED_RETRACTED_DATASETS,
        "total_layer5_prospective_subjects": int(211833 + len(df_tlgs) + len(df_lmf)),
        "cohort_5a_china_211k": {
            "doi": "10.5061/dryad.ft8750v",
            "n": 211833,
            "n_events": int(e_cn.sum()),
            "n_sites": int(len(np.unique(sites_cn))),
            "median_followup_yr": round(float(np.median(t_cn)), 2),
            "max_followup_yr": round(float(np.max(t_cn)), 2),
            "missingness_audit_pct": cn_miss,
            "zeroshot_us_transfer": cn_zeroshot,
            "native_5fold_cv": cn_native_metrics,
            "leave_sites_out_geographic_cv": cn_geo_cv,
            "complete_case_core_sensitivity": cn_complete_case,
        },
        "cohort_5b_iran_tlgs": {
            "doi": "10.5061/dryad.2517b",
            "n": int(len(df_tlgs)),
            "n_events": int(e_ir.sum()),
            "median_followup_yr": round(float(np.median(t_ir)), 2),
            "max_followup_yr": round(float(np.max(t_ir)), 2),
            "zeroshot_us_transfer": tlgs_zeroshot,
            "native_5fold_cv": tlgs_native_metrics,
            "med_naive_sensitivity": tlgs_med_naive,
        },
        "cohort_5c_us_nhanes_linked_mortality": {
            "source": "CDC NCHS 2019 Public-Use Linked Mortality Files (NHANES 2011-2016 G+H+I)",
            "n": int(len(df_lmf)),
            "n_in_discovery_strict_oof": int(in_disc_train.sum()),
            "n_outside_discovery_5fold_ensemble": int((~in_disc_train).sum()),
            "oof_verification_max_abs_diff": oof_verify_max_diff,
            "n_all_cause_deaths": int(ev_all.sum()),
            "n_cvd_deaths": int(ev_cvd.sum()),
            "n_diabetes_flagged_deaths": int(ev_dm.sum()),
            "endpoints": us_mortality_endpoints,
            "in_sample_overlap_audit": us_overlap_audit_rows,
        },
    }
    ssot["stages"]["stage8_layer5_survival"] = stage8_summary
    save_ssot(ssot)
    clear_memory()
    logger.info("STAGE 8 (LAYER 5) COMPLETE")
    return stage8_summary


if __name__ == "__main__":
    run_stage8()
