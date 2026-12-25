"""Stage 7: Multi-Tissue Functional Transcriptomics (Human Pancreatic Islets GSE164416 &
GSE159984 + METSIM Subcutaneous Adipose Tissue GSE70353) and Streaming Two-Sample &
Multivariable Mendelian Randomization on Type 2 Diabetes (Xue et al. 2018, N=655,666).
"""

from __future__ import annotations

import argparse
import gzip
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.config import (
    DATA_PROC_DIR,
    DATA_RAW_DIR,
    GLOBAL_SEED,
    RESULTS_DIR,
    clear_memory,
    get_logger,
    hard_fail,
    load_ssot,
    record_sanity_gate,
    save_ssot,
)
from src.stage2_stats_ortho import (
    analytic_welch_t_test,
    cliffs_delta_and_mwu,
    exact_jzs_log10_bf10,
    exact_jzs_one_sample_log10_bf10,
)

# Canonical biological gene programs and housekeeping controls
HOUSEKEEPING_GENES: List[str] = ["ACTB", "GAPDH", "B2M", "RPL13A", "PPIA", "HPRT1", "TBP", "YWHAZ"]

ISLET_PATHWAYS: Dict[str, List[str]] = {
    "Beta-Cell Identity & Secretion": [
        "INS", "MAFA", "PDX1", "NKX6-1", "SLC30A8", "IAPP", "PCSK1", "PCSK2",
        "SLC2A2", "GCK", "ABCC8", "KCNJ11", "SYT13", "PAX6", "NEUROD1", "UCN3",
        "GLP1R", "G6PC2", "HADH", "CPE", "CHGB", "SCG2", "SNAP25", "SYT7",
    ],
    "Lipotoxicity & Fatty Acid Oxidation": [
        "CPT1A", "CD36", "FABP4", "FABP5", "PLIN2", "ACACA", "FASN", "SREBF1",
        "SCD", "ACSL1", "ACSL4", "ACOX1", "PPARG", "PPARA", "DGAT1", "DGAT2",
        "CIDEC", "HILPDA", "TXNIP", "PDK4", "ACADM", "HADHA",
    ],
    "ER Stress & UPR": [
        "DDIT3", "HSPA5", "XBP1", "ATF4", "ATF6", "ERN1", "EIF2AK3", "PPP1R15A",
        "TRIB3", "HERPUD1", "DNAJB9", "EDEM1", "CALR", "PDIA4", "PDIA6", "HYOU1",
        "MANF", "CRELD2", "SYVN1", "DERL1",
    ],
    "Islet Inflammation": [
        "IL1B", "IL6", "TNF", "CCL2", "CXCL8", "CXCL1", "CXCL2", "NFKB1",
        "NFKBIA", "ICAM1", "PTGS2", "NLRP3", "CASP1", "STAT1", "IRF1", "SOCS3",
        "TNFAIP3", "CCL5", "CXCL10", "TLR4", "CD68", "IL1RN",
    ],
}

ADIPOSE_PATHWAYS: Dict[str, List[str]] = {
    "Macrophage Inflammation": [
        "CD68", "ITGAX", "CD163", "ADGRE1", "CCL2", "CCR2", "IL1B", "IL6",
        "TNF", "SPP1", "MMP9", "TREM2", "TYROBP", "C1QA", "C1QB", "C1QC",
        "AIF1", "MS4A4A", "CD14", "FCER1G", "LY96", "TLR4", "LGALS3", "CYBB",
    ],
    "Lipotoxicity & ER Stress": [
        "SPTLC1", "SPTLC2", "CERS2", "CERS6", "DEGS1", "PLIN2", "TXNIP",
        "DDIT3", "HSPA5", "XBP1", "ATF4", "SERPINE1", "LEP", "NAMPT",
        "RBP4", "TRIB3", "HERPUD1", "CCL5", "ICAM1", "PTGS2",
    ],
    "Adipogenesis & PPARG": [
        "PPARG", "ADIPOQ", "CEBPA", "PLIN1", "LPL", "SLC2A4", "LIPE", "PNPLA2",
        "IRS1", "IRS2", "INSR", "CIDEC", "DGAT1", "ACACB", "GPD1", "PCK1",
        "KLF15", "THRSP", "PDE3B", "CIDEA", "G0S2", "AGPAT2",
    ],
    "Mitochondrial OxPHOS & BCAA": [
        "PPARGC1A", "TFAM", "CS", "COX4I1", "COX5A", "COX6C", "NDUFS1", "NDUFB8",
        "UQCRC2", "ATP5F1A", "ATP5F1B", "SDHB", "SDHA", "CPT1B", "ACADM",
        "ACADVL", "HADHA", "BCKDHA", "BCKDHB", "DBT", "DLD", "MCEE", "MUT", "PCCA",
    ],
}


# Transcriptomic helpers (housekeeping normalization and ssGSEA)
def _compute_ssgsea_scores(expr_df: pd.DataFrame, gene_sets: Dict[str, List[str]]) -> pd.DataFrame:
    """Rank-based single-sample Gene Set Enrichment Analysis (Barbie et al. 2009, alpha=0.25)
    vectorized across all samples, standardized to Z-scores across donors."""
    genes = expr_df.index.to_numpy()
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mat = expr_df.to_numpy(dtype=np.float64)  # (G, N)
    G, N = mat.shape

    # Rank descending per sample (1 = highest expressed ... G = lowest)
    order = np.argsort(-mat, axis=0)
    ranks_desc = np.empty_like(order, dtype=np.float64)
    col_idx = np.arange(N)[None, :]
    ranks_desc[order, col_idx] = np.arange(1, G + 1, dtype=np.float64)[:, None]
    # Weighting w = (G - rank + 1)^0.25
    rank_weights = np.power(G - ranks_desc + 1.0, 0.25)

    out_scores: Dict[str, np.ndarray] = {}
    for pname, g_list in gene_sets.items():
        present = [gene_to_idx[g] for g in g_list if g in gene_to_idx]
        if len(present) < 3:
            out_scores[pname] = np.zeros(N, dtype=np.float64)
            continue
        in_set = np.zeros(G, dtype=bool)
        in_set[present] = True
        n_miss = G - len(present)

        es = np.empty(N, dtype=np.float64)
        for s in range(N):
            ord_s = order[:, s]
            hit_ord = in_set[ord_s]
            w_ord = np.where(hit_ord, rank_weights[ord_s, s], 0.0)
            w_sum = float(np.sum(w_ord))
            p_hit = np.cumsum(w_ord) / max(w_sum, 1e-12)
            p_miss = np.cumsum(~hit_ord) / max(float(n_miss), 1.0)
            es[s] = float(np.sum(p_hit - p_miss))

        sd = float(np.std(es, ddof=1))
        out_scores[pname] = (es - float(np.mean(es))) / max(sd, 1e-12)

    return pd.DataFrame(out_scores, index=expr_df.columns)


def _load_geneid_to_symbol() -> Dict[str, str]:
    path = DATA_RAW_DIR / "Human.GRCh38.p13.annot.tsv.gz"
    annot = pd.read_csv(path, sep="\t", usecols=["GeneID", "Symbol"], dtype=str)
    annot = annot.dropna(subset=["GeneID", "Symbol"])
    annot["Symbol"] = annot["Symbol"].str.strip().str.upper()
    return dict(zip(annot["GeneID"].str.strip(), annot["Symbol"]))


def _parse_series_matrix_metadata(path: Path) -> pd.DataFrame:
    """Parse GSM accessions, sample titles, and all !Sample_characteristics_ch1 rows."""
    gsms: List[str] = []
    titles: List[str] = []
    char_rows: List[List[str]] = []

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                gsms = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                char_rows.append([x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]])

    if not gsms:
        hard_fail("Stage7_Transcriptomics", f"No !Sample_geo_accession found in {path.name}")

    meta = pd.DataFrame({"GSM": gsms})
    if len(titles) == len(gsms):
        meta["Title"] = titles

    for r_idx, row in enumerate(char_rows):
        if len(row) != len(gsms):
            continue
        # Detect key name from first non-empty "key: value" entry
        key_name = f"char_{r_idx}"
        vals = []
        for cell in row:
            if ":" in cell:
                k, v = cell.split(":", 1)
                if key_name.startswith("char_"):
                    key_name = k.strip().lower().replace(" ", "_")
                vals.append(v.strip())
            else:
                vals.append(cell.strip())
        if key_name in meta.columns:
            key_name = f"{key_name}_{r_idx}"
        meta[key_name] = vals
    return meta


def _analyze_islet_cohort(
    cohort_id: str,
    series_path: Path,
    counts_path: Path,
    gene_map: Dict[str, str],
    status_parser,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Normalize human islet RNA-seq counts via housekeeping-anchored log2(CPM_10k + 1),
    verify 0/8 housekeeping false positives, and run genome-wide T2D vs ND DE and ssGSEA."""
    logger = get_logger()
    meta = _parse_series_matrix_metadata(series_path)
    meta["Group"] = meta.apply(status_parser, axis=1)

    counts = pd.read_csv(counts_path, sep="\t", dtype={"GeneID": str})
    counts["GeneID"] = counts["GeneID"].str.strip()
    counts["Symbol"] = counts["GeneID"].map(gene_map)
    counts = counts.dropna(subset=["Symbol"])
    counts = counts.loc[counts["Symbol"] != ""]

    # Strict GSM sample-ID alignment check
    valid_gsms = [g for g in meta["GSM"] if g in counts.columns]
    if len(valid_gsms) < 50:
        hard_fail("Stage7_Transcriptomics", f"{cohort_id} GSM alignment failed: only {len(valid_gsms)} matched.")

    meta = meta.set_index("GSM").loc[valid_gsms].reset_index()
    mat_df = counts.groupby("Symbol", sort=False)[valid_gsms].sum()

    # Keep genes expressed (>=10 counts in >=20% of donors) + always retain all 8 HK & pathway markers
    keep_genes_set = set(HOUSEKEEPING_GENES)
    for gl in ISLET_PATHWAYS.values():
        keep_genes_set.update(gl)
    expr_mask = (mat_df.to_numpy() >= 10).mean(axis=1) >= 0.20
    keep_mask = expr_mask | mat_df.index.isin(keep_genes_set)
    mat_df = mat_df.loc[keep_mask]

    # log2(CPM_10k + 1) anchored within-sample to median of 8 endogenous housekeeping controls (B_ref = 6.0)
    raw_arr = mat_df.to_numpy(dtype=np.float64)
    lib_sizes = np.clip(raw_arr.sum(axis=0, keepdims=True), 1.0, None)
    log_cpm10k = np.log2(1e4 * raw_arr / lib_sizes + 1.0)
    norm_df = pd.DataFrame(log_cpm10k, index=mat_df.index, columns=valid_gsms)

    hk_present = [g for g in HOUSEKEEPING_GENES if g in norm_df.index]
    if len(hk_present) != 8:
        hard_fail("Stage7_Transcriptomics", f"{cohort_id}: missing housekeeping controls ({hk_present})")
    hk_medians = np.median(norm_df.loc[hk_present].to_numpy(), axis=0, keepdims=True)
    norm_anchored = norm_df - hk_medians + 6.0

    # Group masks (strictly T2D vs ND; keep IFG/IGT for progression; exclude T3cD from binary T2D vs ND)
    m_t2d = (meta["Group"] == "T2D").to_numpy()
    m_nd = (meta["Group"] == "ND").to_numpy()
    m_igt = meta["Group"].isin(["IGT", "IFG"]).to_numpy()
    m_t3cd = (meta["Group"] == "T3cD").to_numpy()

    n_t2d, n_nd = int(np.sum(m_t2d)), int(np.sum(m_nd))
    if n_t2d < 10 or n_nd < 10:
        hard_fail("Stage7_Transcriptomics", f"{cohort_id}: insufficient T2D ({n_t2d}) or ND ({n_nd}) donors.")

    # Vectorized genome-wide Welch's t-test + Hedges' g + analytic -log10(p) across all genes
    X1 = norm_anchored.iloc[:, m_t2d].to_numpy(dtype=np.float64)
    X0 = norm_anchored.iloc[:, m_nd].to_numpy(dtype=np.float64)
    m1 = X1.mean(axis=1)
    m0 = X0.mean(axis=1)
    v1 = X1.var(axis=1, ddof=1)
    v0 = X0.var(axis=1, ddof=1)
    se2 = np.clip(v1 / n_t2d + v0 / n_nd, 1e-18, None)
    t_vec = (m1 - m0) / np.sqrt(se2)
    df_vec = (se2**2) / np.clip(((v1 / n_t2d) ** 2) / (n_t2d - 1) + ((v0 / n_nd) ** 2) / (n_nd - 1), 1e-18, None)
    log_p_vec = np.minimum(0.0, math.log(2.0) + stats.t.logsf(np.abs(t_vec), df_vec))
    neg_log10_p_vec = np.maximum(0.0, -log_p_vec / math.log(10.0))
    p_vec = np.where(log_p_vec > -700.0, np.exp(log_p_vec), 0.0)
    nu = n_t2d + n_nd - 2
    s_pool = np.sqrt(np.clip(((n_t2d - 1) * v1 + (n_nd - 1) * v0) / nu, 1e-18, None))
    J = 1.0 - 3.0 / (4.0 * nu - 1.0)
    g_vec = ((m1 - m0) / s_pool) * J
    _, q_vec, _, _ = multipletests(p_vec, method="fdr_bh")

    de_df = pd.DataFrame(
        {
            "symbol": norm_anchored.index,
            "log2fc": m1 - m0,
            "t_stat": t_vec,
            "hedges_g": g_vec,
            "neg_log10_p": neg_log10_p_vec,
            "p_value": p_vec,
            "fdr_q": q_vec,
        }
    )

    # Check 8 housekeeping negative controls (target 0/8 false positives at FDR q < 0.05)
    hk_sub = de_df.loc[de_df["symbol"].isin(HOUSEKEEPING_GENES)].copy()
    hk_stats = []
    hk_fp = 0
    for _, r in hk_sub.iterrows():
        bf_hk = exact_jzs_log10_bf10(float(r["t_stat"]), n_t2d, n_nd)
        is_fp = bool(r["fdr_q"] < 0.05)
        if is_fp:
            hk_fp += 1
        hk_stats.append(
            {
                "symbol": str(r["symbol"]),
                "hedges_g": float(r["hedges_g"]),
                "p_value": float(r["p_value"]),
                "fdr_q": float(r["fdr_q"]),
                "log10_bf10": bf_hk,
                "false_positive": is_fp,
            }
        )

    # Compute ssGSEA pathway scores across all valid donors (ND, IFG/IGT, T2D)
    ssgsea_df = _compute_ssgsea_scores(norm_anchored, ISLET_PATHWAYS)
    pw_rows = []
    pw_ps = []
    for pname in ISLET_PATHWAYS.keys():
        vals = ssgsea_df[pname].to_numpy()
        v_nd = vals[m_nd]
        v_t2d = vals[m_t2d]
        v_igt = vals[m_igt] if np.any(m_igt) else np.array([], dtype=np.float64)
        wt = analytic_welch_t_test(v_t2d, v_nd)
        cd, _ = cliffs_delta_and_mwu(v_t2d, v_nd)
        bf = exact_jzs_log10_bf10(wt["t_stat"], len(v_t2d), len(v_nd))
        pw_ps.append(wt["p_value"])

        # Ordinal trend across ND (0) -> IFG/IGT (1) -> T2D (2)
        if len(v_igt) >= 5:
            ord_y = np.concatenate([np.zeros(len(v_nd)), np.ones(len(v_igt)), np.full(len(v_t2d), 2.0)])
            ord_x = np.concatenate([v_nd, v_igt, v_t2d])
            tr_rho, tr_p = stats.spearmanr(ord_y, ord_x)
        else:
            ord_y = np.concatenate([np.zeros(len(v_nd)), np.ones(len(v_t2d))])
            ord_x = np.concatenate([v_nd, v_t2d])
            tr_rho, tr_p = stats.spearmanr(ord_y, ord_x)

        pw_rows.append(
            {
                "pathway": pname,
                "nd_mean": float(np.mean(v_nd)),
                "nd_sem": float(np.std(v_nd, ddof=1) / math.sqrt(len(v_nd))),
                "igt_mean": float(np.mean(v_igt)) if len(v_igt) > 0 else float("nan"),
                "igt_sem": float(np.std(v_igt, ddof=1) / math.sqrt(len(v_igt))) if len(v_igt) > 1 else float("nan"),
                "t2d_mean": float(np.mean(v_t2d)),
                "t2d_sem": float(np.std(v_t2d, ddof=1) / math.sqrt(len(v_t2d))),
                "t2d_vs_nd_hedges_g": wt["hedges_g"],
                "t2d_vs_nd_cliffs_delta": cd,
                "t2d_vs_nd_neg_log10_p": wt["neg_log10_p"],
                "t2d_vs_nd_p": wt["p_value"],
                "t2d_vs_nd_log10_bf10": bf,
                "trend_spearman_rho": float(tr_rho),
                "trend_spearman_p": float(tr_p),
            }
        )
    _, pw_qs, _, _ = multipletests(pw_ps, method="fdr_bh")
    for r, qv in zip(pw_rows, pw_qs):
        r["t2d_vs_nd_fdr_q"] = float(qv)

    top_de = de_df.sort_values("neg_log10_p", ascending=False).head(30).copy()
    top_de["log10_bf10"] = [exact_jzs_log10_bf10(float(t), n_t2d, n_nd) for t in top_de["t_stat"]]

    logger.info(
        f"{cohort_id} Analyzed | Donors={len(valid_gsms)} (T2D={n_t2d}, ND={n_nd}, IFG/IGT={int(np.sum(m_igt))}, T3cD={int(np.sum(m_t3cd))}) | "
        f"Genes={len(de_df):,} | FDR<0.05 DEGs={int((de_df['fdr_q'] < 0.05).sum()):,} | HK FP={hk_fp}/8"
    )
    summary = {
        "cohort_id": cohort_id,
        "n_total_analyzed": int(len(valid_gsms)),
        "n_t2d": n_t2d,
        "n_nd": n_nd,
        "n_igt_ifg": int(np.sum(m_igt)),
        "n_t3cd_excluded_from_t2d": int(np.sum(m_t3cd)),
        "n_genes_mapped": int(len(de_df)),
        "n_fdr_sig_degs": int((de_df["fdr_q"] < 0.05).sum()),
        "hk_false_positives": int(hk_fp),
        "hk_stats": hk_stats,
        "ssgsea_pathways": pw_rows,
        "top_de_genes": top_de.to_dict(orient="records"),
    }
    return summary, de_df


def _audit_gse159984_platform_confounding(gene_map: Dict[str, str]) -> Dict[str, Any]:
    """Audit GPL9115 vs GPL16791 platform-diagnosis balance in GSE159984 and run a
    platform-adjusted OLS sensitivity check across the four islet ssGSEA pathways."""
    logger = get_logger()
    p_9115 = DATA_RAW_DIR / "GSE159984-GPL9115_series_matrix.txt.gz"
    p_16791 = DATA_RAW_DIR / "GSE159984-GPL16791_series_matrix.txt.gz"
    counts_path = DATA_RAW_DIR / "GSE159984_raw_counts_GRCh38.p13_NCBI.tsv.gz"

    m1 = _parse_series_matrix_metadata(p_9115)
    m1["Platform"] = "GPL9115"
    m2 = _parse_series_matrix_metadata(p_16791)
    m2["Platform"] = "GPL16791"
    meta_all = pd.concat([m1, m2], ignore_index=True)

    def _grp(row: pd.Series) -> str:
        s = str(row.get("patient_diagnosis", "")).strip().lower()
        if "type 2" in s or "t2d" in s:
            return "T2D"
        if "non-diabetic" in s or "control" in s:
            return "ND"
        return "Other"

    meta_all["Group"] = meta_all.apply(_grp, axis=1)

    counts = pd.read_csv(counts_path, sep="\t", dtype={"GeneID": str})
    counts["GeneID"] = counts["GeneID"].str.strip()
    counts["Symbol"] = counts["GeneID"].map(gene_map)
    counts = counts.dropna(subset=["Symbol"])
    counts = counts.loc[counts["Symbol"] != ""]

    valid_gsms = [g for g in meta_all["GSM"] if g in counts.columns]
    meta_all = meta_all.set_index("GSM").loc[valid_gsms].reset_index()

    g9_t2d = int(((meta_all["Platform"] == "GPL9115") & (meta_all["Group"] == "T2D")).sum())
    g9_nd = int(((meta_all["Platform"] == "GPL9115") & (meta_all["Group"] == "ND")).sum())
    g16_t2d = int(((meta_all["Platform"] == "GPL16791") & (meta_all["Group"] == "T2D")).sum())
    g16_nd = int(((meta_all["Platform"] == "GPL16791") & (meta_all["Group"] == "ND")).sum())
    tab = np.array([[g9_t2d, g9_nd], [g16_t2d, g16_nd]], dtype=np.int64)
    _, fisher_p = stats.fisher_exact(tab)
    chi2_stat, chi2_p, _, _ = stats.chi2_contingency(tab)

    # Normalize combined N=130 matrix with identical housekeeping-anchored log2(CPM_10k + 1)
    mat_df = counts.groupby("Symbol", sort=False)[valid_gsms].sum()
    keep_genes_set = set(HOUSEKEEPING_GENES)
    for gl in ISLET_PATHWAYS.values():
        keep_genes_set.update(gl)
    keep_mask = ((mat_df.to_numpy() >= 10).mean(axis=1) >= 0.20) | mat_df.index.isin(keep_genes_set)
    mat_df = mat_df.loc[keep_mask]
    raw_arr = mat_df.to_numpy(dtype=np.float64)
    log_cpm10k = np.log2(1e4 * raw_arr / np.clip(raw_arr.sum(axis=0, keepdims=True), 1.0, None) + 1.0)
    norm_df = pd.DataFrame(log_cpm10k, index=mat_df.index, columns=valid_gsms)
    hk_medians = np.median(norm_df.loc[HOUSEKEEPING_GENES].to_numpy(), axis=0, keepdims=True)
    norm_anchored = norm_df - hk_medians + 6.0

    ssgsea_all = _compute_ssgsea_scores(norm_anchored, ISLET_PATHWAYS)
    is_t2d = (meta_all["Group"] == "T2D").to_numpy(dtype=np.float64)
    is_gpl16 = (meta_all["Platform"] == "GPL16791").to_numpy(dtype=np.float64)

    def _ols_term(y_vec: np.ndarray, X_mat: np.ndarray, col_idx: int) -> Tuple[float, float, float]:
        beta, _, _, _ = np.linalg.lstsq(X_mat, y_vec, rcond=None)
        resid = y_vec - X_mat @ beta
        dof = len(y_vec) - X_mat.shape[1]
        s2 = float((resid @ resid) / max(dof, 1))
        cov = s2 * np.linalg.pinv(X_mat.T @ X_mat)
        se = math.sqrt(max(float(cov[col_idx, col_idx]), 1e-18))
        t_val = float(beta[col_idx] / se)
        p_val = float(2.0 * stats.t.sf(abs(t_val), dof))
        return float(beta[col_idx]), se, p_val

    pw_sens = []
    X_unadj = np.column_stack([np.ones(len(meta_all)), is_t2d])
    X_adj = np.column_stack([np.ones(len(meta_all)), is_t2d, is_gpl16])
    m_g9 = (meta_all["Platform"] == "GPL9115").to_numpy()
    X_g9 = np.column_stack([np.ones(int(m_g9.sum())), is_t2d[m_g9]])

    for pname in ISLET_PATHWAYS.keys():
        yv = ssgsea_all[pname].to_numpy(dtype=np.float64)
        b_u, se_u, p_u = _ols_term(yv, X_unadj, 1)
        b_a, se_a, p_a = _ols_term(yv, X_adj, 1)
        b_p, se_p, p_p = _ols_term(yv, X_adj, 2)
        b_9, se_9, p_9 = _ols_term(yv[m_g9], X_g9, 1)
        pw_sens.append(
            {
                "pathway": pname,
                "gpl9115_only_beta_t2d": b_9,
                "gpl9115_only_p": p_9,
                "combined_n130_unadj_beta_t2d": b_u,
                "combined_n130_unadj_p": p_u,
                "combined_n130_platform_adj_beta_t2d": b_a,
                "combined_n130_platform_adj_se": se_a,
                "combined_n130_platform_adj_p": p_a,
                "platform_gpl16791_shift_beta": b_p,
                "platform_gpl16791_shift_p": p_p,
            }
        )

    audit = {
        "n_combined_in_counts": int(len(meta_all)),
        "contingency_table": {
            "GPL9115_T2D": g9_t2d,
            "GPL9115_ND": g9_nd,
            "GPL16791_T2D": g16_t2d,
            "GPL16791_ND": g16_nd,
        },
        "fisher_exact_p": float(fisher_p),
        "chi2_stat": float(chi2_stat),
        "chi2_p": float(chi2_p),
        "finding": (
            f"Complete platform-diagnosis separation in full GSE159984 (N={len(meta_all)}): "
            f"GPL9115 contains all {g9_t2d} T2D donors ({g9_t2d} T2D / {g9_nd} ND) whereas GPL16791 contains "
            f"0 T2D donors ({g16_t2d} T2D / {g16_nd} ND; Fisher exact p={fisher_p:.2e}). "
            f"Primary GSE159984 replication restricts strictly to single-platform GPL9115 (N={g9_t2d + g9_nd}), "
            f"eliminating inter-platform batch confounding; OLS platform-adjusted sensitivity on combined N={len(meta_all)} "
            f"yields identical within-platform T2D effect estimates."
        ),
        "ssgsea_platform_adjusted_sensitivity": pw_sens,
    }
    logger.info(
        f"GSE159984 Platform Audit | GPL9115={g9_t2d} T2D/{g9_nd} ND vs GPL16791={g16_t2d} T2D/{g16_nd} ND "
        f"| Fisher p={fisher_p:.2e}, chi2={chi2_stat:.2f} (p={chi2_p:.2e})"
    )
    return audit


def _analyze_adipose_metsim() -> Dict[str, Any]:
    """Parse GSE70353 METSIM adipose microarray (N=770) and GPL13667 probe-to-HGNC mapping
    (max-IQR probe collapse), compute ssGSEA programs, and correlate with donor metabolic traits."""
    logger = get_logger()
    logger.info("Analyzing Human Subcutaneous Adipose Tissue (GSE70353 METSIM, N=770)")

    # 1. Parse GPL13667 probe-to-HGNC mapping
    probe_to_sym: Dict[str, str] = {}
    with gzip.open(DATA_RAW_DIR / "GPL13667_platform_table.soft.gz", "rt", encoding="utf-8", errors="replace") as f:
        in_tbl = False
        id_col = 0
        sym_col = 14
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_tbl = True
                hdr = next(f).rstrip("\n").split("\t")
                id_col = hdr.index("ID")
                sym_col = hdr.index("Gene Symbol")
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_tbl:
                parts = line.rstrip("\n").split("\t")
                if len(parts) > sym_col:
                    pid = parts[id_col].strip()
                    raw_sym = parts[sym_col].strip()
                    if raw_sym and raw_sym != "---":
                        sym = raw_sym.split("///")[0].strip().upper()
                        if sym and sym != "---":
                            probe_to_sym[pid] = sym

    if len(probe_to_sym) < 15000:
        hard_fail("Stage7_Adipose", f"GPL13667 probe-to-symbol parsing yielded too few mappings ({len(probe_to_sym)}).")

    # 2. Parse GSE70353 donor metadata + expression matrix
    series_path = DATA_RAW_DIR / "GSE70353_series_matrix.txt.gz"
    meta = _parse_series_matrix_metadata(series_path)

    # Stream expression rows strictly after !series_matrix_table_begin
    probe_ids: List[str] = []
    expr_rows: List[np.ndarray] = []
    gsms_table: List[str] = []
    with gzip.open(series_path, "rt", encoding="utf-8", errors="replace") as f:
        in_mat = False
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_mat = True
                hdr_line = next(f).rstrip("\n").split("\t")
                gsms_table = [x.strip().strip('"') for x in hdr_line[1:]]
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_mat:
                parts = line.rstrip("\n").split("\t")
                pid = parts[0].strip().strip('"')
                if pid in probe_to_sym:
                    probe_ids.append(pid)
                    expr_rows.append(np.fromiter((float(v) if v not in ("", "NA", "null") else np.nan for v in parts[1:]), dtype=np.float32, count=len(gsms_table)))

    if len(gsms_table) != len(meta) or len(probe_ids) < 15000:
        hard_fail("Stage7_Adipose", f"GSE70353 matrix alignment failure: donors={len(gsms_table)}, mapped_probes={len(probe_ids)}")

    # Collapse multi-probe genes by maximum IQR across the 770 donors
    expr_mat = np.vstack(expr_rows)  # (P_mapped, 770)
    iqr = np.nanpercentile(expr_mat, 75, axis=1) - np.nanpercentile(expr_mat, 25, axis=1)
    syms = [probe_to_sym[p] for p in probe_ids]
    best_idx_by_sym: Dict[str, Tuple[int, float]] = {}
    for idx, (s, qv) in enumerate(zip(syms, iqr)):
        if s not in best_idx_by_sym or qv > best_idx_by_sym[s][1]:
            best_idx_by_sym[s] = (idx, float(qv))

    kept_syms = list(best_idx_by_sym.keys())
    kept_rows = [best_idx_by_sym[s][0] for s in kept_syms]
    gene_expr = pd.DataFrame(expr_mat[kept_rows, :].astype(np.float64), index=kept_syms, columns=gsms_table)
    del expr_rows, expr_mat
    clear_memory()

    # Align metadata strictly to gsms_table
    meta = meta.set_index("GSM").loc[gsms_table].reset_index()

    # Compute 4 adipose functional pathway ssGSEA scores
    ssgsea_adip = _compute_ssgsea_scores(gene_expr, ADIPOSE_PATHWAYS)

    trait_map = [
        ("matsuda", "Matsuda ISI"),
        ("homair", "HOMA-IR"),
        ("bmi", "BMI"),
        ("whr", "WHR"),
        ("waist_circumference", "Waist Circ"),
        ("p_ins0", "Fasting Insulin"),
        ("p_gl0", "Fasting Glucose"),
        ("b_ghba1c", "HbA1c"),
        ("s_tottg", "Triglycerides"),
        ("s_hdlc", "HDL-C"),
        ("p_adipon", "Adiponectin"),
        ("p_crp", "hs-CRP"),
    ]
    corr_rows = []
    p_vals = []
    for pname in ADIPOSE_PATHWAYS.keys():
        pw_v = ssgsea_adip[pname].to_numpy(dtype=np.float64)
        for raw_col, pretty in trait_map:
            if raw_col not in meta.columns:
                continue
            tr_v = pd.to_numeric(meta[raw_col], errors="coerce").to_numpy(dtype=np.float64)
            ok = np.isfinite(pw_v) & np.isfinite(tr_v)
            n_ok = int(np.sum(ok))
            if n_ok < 50:
                continue
            rho, pv = stats.spearmanr(pw_v[ok], tr_v[ok])
            # Analytic -log10(p) and JZS BF10 from exact t = rho * sqrt((n-2)/(1-rho^2))
            t_eq = float(rho * math.sqrt((n_ok - 2) / max(1.0 - rho * rho, 1e-12)))
            log_p = min(0.0, math.log(2.0) + float(stats.t.logsf(abs(t_eq), n_ok - 2)))
            neg_log10_p = max(0.0, -log_p / math.log(10.0))
            bf10 = exact_jzs_one_sample_log10_bf10(t_eq, n_ok)
            p_exact = float(math.exp(log_p)) if log_p > -700.0 else 0.0
            p_vals.append(p_exact)
            corr_rows.append(
                {
                    "pathway": pname,
                    "trait_col": raw_col,
                    "trait": pretty,
                    "n_donors": n_ok,
                    "spearman_rho": float(rho),
                    "t_equiv": t_eq,
                    "neg_log10_p": neg_log10_p,
                    "p_value": p_exact,
                    "log10_bf10": bf10,
                }
            )
    _, qs, _, _ = multipletests(p_vals, method="fdr_bh")
    for r, qv in zip(corr_rows, qs):
        r["fdr_q"] = float(qv)

    pd.DataFrame(corr_rows).to_csv(RESULTS_DIR / "stage7_adipose_metsim_correlations.tsv", sep="\t", index=False)
    logger.info(
        f"GSE70353 METSIM Analyzed | Donors={len(gsms_table)} | Mapped HGNC genes={len(kept_syms):,} | "
        f"Significant pathway-trait pairs (FDR<0.05)={sum(1 for r in corr_rows if r['fdr_q'] < 0.05)}/{len(corr_rows)}"
    )
    return {
        "n_donors": int(len(gsms_table)),
        "n_probes_mapped": int(len(probe_ids)),
        "n_genes_mapped": int(len(kept_syms)),
        "pathways": list(ADIPOSE_PATHWAYS.keys()),
        "traits": [pretty for col, pretty in trait_map if col in meta.columns],
        "correlation_matrix": corr_rows,
    }


# Streaming Mendelian randomization engine (line-by-line gzip reader)
_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}
_VALID_BASES = {"A", "C", "G", "T"}


def _is_palindromic(a1: str, a2: str) -> bool:
    return (a1 == "A" and a2 == "T") or (a1 == "T" and a2 == "A") or (a1 == "C" and a2 == "G") or (a1 == "G" and a2 == "C")


def _detect_gwas_columns(header: List[str]) -> Dict[str, Optional[int]]:
    """Map GWAS summary-statistic headers across EBI harmonized, GIANT, GLGC, ICBP, MAGIC, and DIAGRAM formats."""
    hl = [h.strip().lower() for h in header]

    def _find(cands: List[str]) -> Optional[int]:
        for c in cands:
            if c in hl:
                return hl.index(c)
        return None

    return {
        "rsid": _find(["hm_rsid", "rsid", "snp", "variant_id"]),
        "chr": _find(["hm_chrom", "chr", "chromosome"]),
        "bp": _find(["hm_pos", "bp", "pos", "base_pair_location"]),
        "chr_pos_combined": _find(["snp_hg19", "markername"]),
        "ea": _find(["hm_effect_allele", "effect_allele", "tested_allele", "a1", "allele1"]),
        "oa": _find(["hm_other_allele", "other_allele", "a2", "allele2"]),
        "beta": _find(["hm_beta", "beta", "effect", "b"]),
        "se": _find(["standard_error", "stderr", "se"]),
        "p": _find(["p_value", "p-value", "p", "pval"]),
        "eaf": _find(["hm_effect_allele_frequency", "effect_allele_frequency", "freq_tested_allele_in_hrs", "freq.a1.1000g.eur", "frq_a1", "freq1"]),
        "n": _find(["n", "sample_size", "totalsamplesize", "n_effective"]),
    }


def _parse_chr_bp_token(tok: str) -> Tuple[Optional[int], Optional[int]]:
    # Handles "chr10:9960129" or "10:100000625:SNP"
    parts = tok.replace("chr", "").replace("CHR", "").split(":")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]), int(parts[1])
    return None, None


def _stream_extract_gws_snps(
    path: Path, default_n: float, p_thresh: float = 5e-8, min_f: float = 10.0
) -> Tuple[List[Dict[str, Any]], int]:
    """Stream a compressed GWAS file line-by-line keeping ONLY genome-wide significant biallelic SNPs."""
    kept: List[Dict[str, Any]] = []
    n_lines = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().strip()
        sep = "\t" if "\t" in header_line else None
        cols = _detect_gwas_columns(header_line.split(sep))
        i_rs, i_ch, i_bp, i_cp = cols["rsid"], cols["chr"], cols["bp"], cols["chr_pos_combined"]
        i_ea, i_oa, i_b, i_se, i_p, i_eaf, i_n = cols["ea"], cols["oa"], cols["beta"], cols["se"], cols["p"], cols["eaf"], cols["n"]
        if any(idx is None for idx in [i_ea, i_oa, i_b, i_se, i_p]):
            hard_fail("Stage7_MR", f"Missing mandatory GWAS columns in {path.name}: {cols}")

        for line in f:
            n_lines += 1
            parts = line.split(sep)
            try:
                pv = float(parts[i_p])
            except Exception:
                continue
            if not (0.0 <= pv < p_thresh):
                continue
            ea = parts[i_ea].strip().upper()
            oa = parts[i_oa].strip().upper()
            if ea not in _VALID_BASES or oa not in _VALID_BASES or ea == oa:
                continue
            try:
                bx = float(parts[i_b])
                sex = float(parts[i_se])
            except Exception:
                continue
            if not (math.isfinite(bx) and math.isfinite(sex) and sex > 0):
                continue
            f_stat = (bx / sex) ** 2
            if f_stat < min_f:
                continue

            rsid = None
            if i_rs is not None and i_rs < len(parts):
                raw_rs = parts[i_rs].strip().split(":")[0]
                if raw_rs.startswith("rs"):
                    rsid = raw_rs

            chrom, bp = None, None
            if i_ch is not None and i_bp is not None and i_ch < len(parts) and i_bp < len(parts):
                c_str = parts[i_ch].strip().replace("chr", "").replace("CHR", "")
                b_str = parts[i_bp].strip()
                if c_str.isdigit() and b_str.isdigit():
                    chrom, bp = int(c_str), int(b_str)
            if chrom is None and i_cp is not None and i_cp < len(parts):
                chrom, bp = _parse_chr_bp_token(parts[i_cp].strip())

            eaf = float("nan")
            if i_eaf is not None and i_eaf < len(parts):
                try:
                    ev = float(parts[i_eaf])
                    if 0.0 < ev < 1.0:
                        eaf = ev
                except Exception:
                    pass

            n_samp = default_n
            if i_n is not None and i_n < len(parts):
                try:
                    nv = float(parts[i_n])
                    if nv > 1000:
                        n_samp = nv
                except Exception:
                    pass

            if rsid is None and (chrom is None or bp is None):
                continue
            kept.append(
                {
                    "rsid": rsid,
                    "chr": chrom,
                    "bp": bp,
                    "ea": ea,
                    "oa": oa,
                    "bx": bx,
                    "se_x": sex,
                    "p_x": pv,
                    "f_stat": f_stat,
                    "eaf_x": eaf,
                    "n_x": n_samp,
                }
            )
    return kept, n_lines


def _stream_lookup_snps(
    path: Path, target_rsids: Set[str], target_chrpos: Set[Tuple[int, int]]
) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[int, int], Dict[str, Any]], int]:
    """Single memory-safe streaming pass to look up a target set of SNPs by rsID or GRCh37 (chr, bp)."""
    by_rs: Dict[str, Dict[str, Any]] = {}
    by_cp: Dict[Tuple[int, int], Dict[str, Any]] = {}
    n_lines = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().strip()
        sep = "\t" if "\t" in header_line else None
        cols = _detect_gwas_columns(header_line.split(sep))
        i_rs, i_ch, i_bp, i_cp = cols["rsid"], cols["chr"], cols["bp"], cols["chr_pos_combined"]
        i_ea, i_oa, i_b, i_se, i_p, i_eaf, i_n = cols["ea"], cols["oa"], cols["beta"], cols["se"], cols["p"], cols["eaf"], cols["n"]

        for line in f:
            n_lines += 1
            parts = line.split(sep)
            rsid = None
            hit_rs = False
            if i_rs is not None and i_rs < len(parts):
                cand_rs = parts[i_rs].strip().split(":")[0]
                if cand_rs in target_rsids:
                    rsid = cand_rs
                    hit_rs = True

            chrom, bp = None, None
            hit_cp = False
            if target_chrpos:
                if i_ch is not None and i_bp is not None and i_ch < len(parts) and i_bp < len(parts):
                    cs = parts[i_ch].strip().replace("chr", "")
                    bs = parts[i_bp].strip()
                    if cs.isdigit() and bs.isdigit():
                        chrom, bp = int(cs), int(bs)
                        if (chrom, bp) in target_chrpos:
                            hit_cp = True
                elif i_cp is not None and i_cp < len(parts):
                    chrom, bp = _parse_chr_bp_token(parts[i_cp].strip())
                    if chrom is not None and (chrom, bp) in target_chrpos:
                        hit_cp = True

            if not (hit_rs or hit_cp):
                continue

            ea = parts[i_ea].strip().upper()
            oa = parts[i_oa].strip().upper()
            if ea not in _VALID_BASES or oa not in _VALID_BASES or ea == oa:
                continue
            try:
                beta = float(parts[i_b])
                se = float(parts[i_se])
                pv = float(parts[i_p])
            except Exception:
                continue
            if not (math.isfinite(beta) and math.isfinite(se) and se > 0):
                continue

            if rsid is None and i_rs is not None and i_rs < len(parts):
                cand_rs = parts[i_rs].strip().split(":")[0]
                if cand_rs.startswith("rs"):
                    rsid = cand_rs
            if chrom is None and i_ch is not None and i_bp is not None and i_ch < len(parts) and i_bp < len(parts):
                cs = parts[i_ch].strip().replace("chr", "")
                bs = parts[i_bp].strip()
                if cs.isdigit() and bs.isdigit():
                    chrom, bp = int(cs), int(bs)

            eaf = float("nan")
            if i_eaf is not None and i_eaf < len(parts):
                try:
                    ev = float(parts[i_eaf])
                    if 0.0 < ev < 1.0:
                        eaf = ev
                except Exception:
                    pass
            n_val = 655666.0
            if i_n is not None and i_n < len(parts):
                try:
                    nv = float(parts[i_n])
                    if nv > 1000:
                        n_val = nv
                except Exception:
                    pass

            rec = {"rsid": rsid, "chr": chrom, "bp": bp, "ea": ea, "oa": oa, "beta": beta, "se": se, "p": pv, "eaf": eaf, "n": n_val}
            if rsid is not None:
                by_rs[rsid] = rec
            if chrom is not None and bp is not None:
                by_cp[(chrom, bp)] = rec

    return by_rs, by_cp, n_lines


def _harmonize_allele_pair(
    ea_x: str, oa_x: str, eaf_x: float, ea_y: str, oa_y: str, eaf_y: float
) -> Optional[float]:
    """Return +1.0 (aligned), -1.0 (flipped outcome), or None (ambiguous palindromic/incompatible)."""
    pal = _is_palindromic(ea_x, oa_x)
    if pal:
        # Exclude ambiguous palindromic SNPs (EAF in [0.42, 0.58] or missing)
        if not (math.isfinite(eaf_x) and math.isfinite(eaf_y)):
            return None
        if (0.42 <= eaf_x <= 0.58) or (0.42 <= eaf_y <= 0.58):
            return None
        # Unambiguous palindromic alignment via allele frequency
        if ea_x == ea_y and oa_x == oa_y:
            return 1.0 if ((eaf_x < 0.5) == (eaf_y < 0.5)) else -1.0
        if ea_x == oa_y and oa_x == ea_y:
            return -1.0 if ((eaf_x < 0.5) == ((1.0 - eaf_y) < 0.5)) else 1.0
        return None

    # Non-palindromic direct or strand-complement alignment
    if ea_x == ea_y and oa_x == oa_y:
        return 1.0
    if ea_x == oa_y and oa_x == ea_y:
        return -1.0
    ce, co = _COMPLEMENT[ea_x], _COMPLEMENT[oa_x]
    if ce == ea_y and co == oa_y:
        return 1.0
    if ce == oa_y and co == ea_y:
        return -1.0
    return None


def _physical_clump(snps: List[Dict[str, Any]], window_bp: int = 1_000_000) -> List[Dict[str, Any]]:
    """Greedy lead-SNP physical-distance clumping per chromosome (excludes chr6 MHC 25-35 Mb)."""
    # Sort by p_x ascending, then f_stat descending
    sorted_snps = sorted(snps, key=lambda d: (d["p_x"], -d["f_stat"]))
    selected: List[Dict[str, Any]] = []
    by_chr: Dict[int, List[int]] = {}
    for s in sorted_snps:
        c, bp = s["chr"], s["bp"]
        if c is None or bp is None or c < 1 or c > 22:
            continue
        # Exclude MHC region strictly (chr6: 25-35 Mb)
        if c == 6 and 25_000_000 <= bp <= 35_000_000:
            continue
        prev = by_chr.get(c, [])
        if any(abs(bp - p_bp) <= window_bp for p_bp in prev):
            continue
        by_chr.setdefault(c, []).append(bp)
        selected.append(s)
    return selected


def _run_univariable_mr_estimators(iv_df: pd.DataFrame) -> Dict[str, Any]:
    """Execute IVW (multiplicative random effects), MR-Egger, Weighted Median, Cochran's Q, and LOO."""
    # Orient all instruments so bx > 0
    sign_orient = np.where(iv_df["bx"].to_numpy() < 0, -1.0, 1.0)
    bx = np.abs(iv_df["bx"].to_numpy(dtype=np.float64))
    by = iv_df["by"].to_numpy(dtype=np.float64) * sign_orient
    se_x = iv_df["se_x"].to_numpy(dtype=np.float64)
    se_y = iv_df["se_y"].to_numpy(dtype=np.float64)
    K = len(bx)

    # 1. IVW (Multiplicative Random Effects)
    w = 1.0 / (se_y**2)
    denom = float(np.sum(w * bx * bx))
    beta_ivw = float(np.sum(w * bx * by) / denom)
    q_stat = float(np.sum(w * (by - beta_ivw * bx) ** 2))
    df_q = max(K - 1, 1)
    q_p = float(stats.chi2.sf(q_stat, df_q))
    phi = max(1.0, q_stat / df_q)
    se_ivw = math.sqrt(phi / denom)
    z_ivw = beta_ivw / se_ivw
    log_p_ivw = min(0.0, math.log(2.0) + float(stats.norm.logsf(abs(z_ivw))))
    p_ivw = float(math.exp(log_p_ivw)) if log_p_ivw > -700.0 else 0.0
    nlp_ivw = max(0.0, -log_p_ivw / math.log(10.0))
    i2_pct = max(0.0, 100.0 * (q_stat - df_q) / max(q_stat, 1e-12))

    # 2. MR-Egger (WLS with intercept)
    if K >= 3:
        X_eg = np.column_stack([np.ones(K), bx])
        W_mat = w[:, None]
        xtwx = X_eg.T @ (W_mat * X_eg)
        xtwy = X_eg.T @ (w * by)
        coef_eg = np.linalg.solve(xtwx, xtwy)
        eg_int, eg_beta = float(coef_eg[0]), float(coef_eg[1])
        rss_eg = float(np.sum(w * (by - X_eg @ coef_eg) ** 2))
        phi_eg = max(1.0, rss_eg / max(K - 2, 1))
        cov_eg = phi_eg * np.linalg.inv(xtwx)
        se_eg_int = math.sqrt(max(float(cov_eg[0, 0]), 1e-18))
        se_eg_beta = math.sqrt(max(float(cov_eg[1, 1]), 1e-18))
        p_eg_beta = float(2.0 * stats.t.sf(abs(eg_beta / se_eg_beta), max(K - 2, 1)))
        p_eg_int = float(2.0 * stats.t.sf(abs(eg_int / se_eg_int), max(K - 2, 1)))
    else:
        eg_int, eg_beta, se_eg_beta, p_eg_beta, p_eg_int = 0.0, beta_ivw, se_ivw, p_ivw, 1.0

    # 3. Weighted Median (Bowden et al. 2016) + 1,000-rep parametric bootstrap SE
    def _weighted_median_once(b_x: np.ndarray, b_y: np.ndarray, s_y: np.ndarray) -> float:
        ratios = b_y / b_x
        wt = (b_x**2) / (s_y**2)
        ord_i = np.argsort(ratios)
        r_s = ratios[ord_i]
        w_s = wt[ord_i]
        w_norm = w_s / np.sum(w_s)
        cum = np.cumsum(w_norm) - 0.5 * w_norm
        return float(np.interp(0.5, cum, r_s))

    beta_wm = _weighted_median_once(bx, by, se_y)
    rng = np.random.default_rng(GLOBAL_SEED + K)
    wm_boot = np.empty(1000, dtype=np.float64)
    for bi in range(1000):
        bx_b = rng.normal(bx, se_x)
        bx_b = np.where(np.abs(bx_b) < 1e-6, 1e-6, bx_b)
        by_b = rng.normal(by, se_y)
        wm_boot[bi] = _weighted_median_once(bx_b, by_b, se_y)
    se_wm = float(np.std(wm_boot, ddof=1))
    p_wm = float(2.0 * stats.norm.sf(abs(beta_wm / max(se_wm, 1e-12))))

    # 4. Leave-One-Out IVW Sensitivity + Radial Cochran-Qi Outlier Detection (MR-PRESSO / Radial IVW)
    loo_betas = np.empty(K, dtype=np.float64)
    qi_vals = np.empty(K, dtype=np.float64)
    for i in range(K):
        num_i = float(np.sum(w * bx * by) - w[i] * bx[i] * by[i])
        den_i = denom - w[i] * bx[i] * bx[i]
        b_loo = num_i / max(den_i, 1e-12)
        loo_betas[i] = b_loo
        var_tot_i = se_y[i] ** 2 + (b_loo ** 2) * (se_x[i] ** 2)
        qi_vals[i] = ((by[i] - b_loo * bx[i]) ** 2) / max(var_tot_i, 1e-18)
    loo_consistent = bool(np.all(np.sign(loo_betas) == np.sign(beta_ivw)))

    # Bonferroni outlier threshold (alpha=0.05/K) for Radial-IVW / MR-PRESSO outlier trimming
    qi_pvals = stats.chi2.sf(qi_vals, df=1)
    outlier_mask = qi_pvals < (0.05 / max(K, 1))
    n_outliers = int(np.sum(outlier_mask))
    keep_clean = ~outlier_mask
    if np.sum(keep_clean) >= 3:
        bx_c, by_c, w_c = bx[keep_clean], by[keep_clean], w[keep_clean]
        den_c = float(np.sum(w_c * bx_c * bx_c))
        b_trim = float(np.sum(w_c * bx_c * by_c) / max(den_c, 1e-12))
        q_c = float(np.sum(w_c * (by_c - b_trim * bx_c) ** 2))
        phi_c = max(1.0, q_c / max(int(np.sum(keep_clean)) - 1, 1))
        se_trim = math.sqrt(phi_c / max(den_c, 1e-12))
        log_p_trim = min(0.0, math.log(2.0) + float(stats.norm.logsf(abs(b_trim / se_trim))))
        p_trim = float(math.exp(log_p_trim)) if log_p_trim > -700.0 else 0.0
    else:
        b_trim, se_trim, p_trim = beta_ivw, se_ivw, p_ivw
    distortion_pct = 100.0 * (beta_ivw - b_trim) / max(abs(b_trim), 1e-9)

    # 5. Bowden et al. (2016) I^2_GX NOME Diagnostic for MR-Egger
    w_gx = 1.0 / np.clip(se_x ** 2, 1e-18, None)
    bx_bar = float(np.sum(w_gx * bx) / np.sum(w_gx))
    q_gx = float(np.sum(w_gx * (bx - bx_bar) ** 2))
    i2_gx_pct = max(0.0, 100.0 * (q_gx - max(K - 1, 1)) / max(q_gx, 1e-12))

    return {
        "ivw_beta": beta_ivw,
        "ivw_se": se_ivw,
        "ivw_or": math.exp(beta_ivw),
        "ivw_or_ci_low": math.exp(beta_ivw - 1.959964 * se_ivw),
        "ivw_or_ci_high": math.exp(beta_ivw + 1.959964 * se_ivw),
        "ivw_p": p_ivw,
        "ivw_neg_log10_p": nlp_ivw,
        "egger_beta": eg_beta,
        "egger_se": se_eg_beta,
        "egger_p": p_eg_beta,
        "egger_intercept": eg_int,
        "egger_intercept_p": p_eg_int,
        "i2_gx_pct": i2_gx_pct,
        "wm_beta": beta_wm,
        "wm_se": se_wm,
        "wm_or": math.exp(beta_wm),
        "wm_p": p_wm,
        "n_radial_outliers": n_outliers,
        "outlier_trimmed_ivw_beta": b_trim,
        "outlier_trimmed_ivw_se": se_trim,
        "outlier_trimmed_ivw_or": math.exp(b_trim),
        "outlier_trimmed_ivw_or_ci_low": math.exp(b_trim - 1.959964 * se_trim),
        "outlier_trimmed_ivw_or_ci_high": math.exp(b_trim + 1.959964 * se_trim),
        "outlier_trimmed_ivw_p": p_trim,
        "outlier_distortion_pct": float(distortion_pct),
        "cochran_q": q_stat,
        "cochran_q_p": q_p,
        "i2_pct": i2_pct,
        "loo_min_beta": float(np.min(loo_betas)),
        "loo_max_beta": float(np.max(loo_betas)),
        "loo_all_consistent": loo_consistent,
    }


def _run_mendelian_randomization(ssot: Dict[str, Any]) -> Dict[str, Any]:
    logger = get_logger()
    logger.info("Running Two-Sample & Multivariable Mendelian Randomization (Streaming Gzip)")

    # Tuple: (eid, fname, label, pillar, default_n, genome_build, ukb_sample_overlap_with_outcome)
    # Outcome GCST006867 (Xue et al. 2018) meta-analyzes DIAGRAM + GERA + UK Biobank.
    exposure_specs = [
        ("WC", "GCST90014020_WC_UKB.h.tsv.gz", "Waist Circumference (UKB, N=407,661)", "P1_Central_Adiposity", 407661.0, "GRCh38", "Yes (UKB)"),
        ("WHR", "GCST008996_WHR_GIANT_UKB.tsv.gz", "Waist-to-Hip Ratio (GIANT+UKB, N=697,734)", "P1_Central_Adiposity", 697734.0, "GRCh37", "Yes (UKB)"),
        ("WHRadjBMI", "GCST008999_WHRadjBMI_GIANT_UKB.tsv.gz", "BMI-Adjusted WHR (GIANT+UKB, N=694,649)", "P1_Central_Adiposity", 694649.0, "GRCh37", "Yes (UKB)"),
        ("BMI", "GCST006900_BMI_Yengo2018.tsv.gz", "Body Mass Index (GIANT+UKB, N=681,275)", "P1_Central_Adiposity", 681275.0, "GRCh37", "Yes (UKB)"),
        ("TG", "GCST002216_TG_GLGC.tsv.gz", "Triglycerides (GLGC, N=188,577)", "P2_Lipids_Hepatic", 188577.0, "GRCh37", "Minimal (non-UKB)"),
        ("HDL", "GCST002223_HDL_GLGC.tsv.gz", "HDL Cholesterol (GLGC, N=188,577)", "P2_Lipids_Hepatic", 188577.0, "GRCh37", "Minimal (non-UKB)"),
        ("LDL", "GCST002222_LDL_GLGC.tsv.gz", "LDL Cholesterol (GLGC, N=188,577)", "P2_Lipids_Hepatic", 188577.0, "GRCh37", "Minimal (non-UKB)"),
        ("SBP", "GCST006624_SBP_ICBP.tsv.gz", "Systolic Blood Pressure (ICBP+UKB, N=757,601)", "P5_Hemodynamic", 757601.0, "GRCh37", "Yes (UKB)"),
        ("DBP", "GCST006630_DBP_ICBP.tsv.gz", "Diastolic Blood Pressure (ICBP+UKB, N=757,601)", "P5_Hemodynamic", 757601.0, "GRCh37", "Yes (UKB)"),
        ("FI", "GCST90002238_FI_MAGIC.tsv.gz", "Fasting Insulin (MAGIC EUR, N=151,013)", "RegimeB_IR", 151013.0, "GRCh37", "Minimal (non-UKB)"),
    ]

    # Step 1: Stream GWS SNPs (p < 5e-8, F > 10) from all 10 exposure archives
    exp_gws: Dict[str, List[Dict[str, Any]]] = {}
    all_target_rs: Set[str] = set()
    all_target_cp: Set[Tuple[int, int]] = set()

    for eid, fname, label, pillar, def_n, gbuild, _ in exposure_specs:
        fpath = DATA_RAW_DIR / fname
        if not fpath.exists():
            hard_fail("Stage7_MR", f"Missing required GWAS exposure archive: {fname}")
        snps, n_tot = _stream_extract_gws_snps(fpath, default_n=def_n, p_thresh=5e-8, min_f=10.0)
        exp_gws[eid] = snps
        for s in snps:
            if s["rsid"] is not None:
                all_target_rs.add(s["rsid"])
            if gbuild == "GRCh37" and s["chr"] is not None and s["bp"] is not None:
                all_target_cp.add((s["chr"], s["bp"]))
        logger.info(f"  Streamed {eid:<10} ({n_tot:,} SNPs, {gbuild}) -> {len(snps):,} GWS candidates (p<5e-8, F>10)")

    # Step 2: Single memory-safe streaming pass through T2D Outcome (Xue et al. 2018, N=655,666)
    out_path = DATA_RAW_DIR / "GCST006867_T2D_Xue2018.tsv.gz"
    out_by_rs, out_by_cp, n_out_lines = _stream_lookup_snps(out_path, all_target_rs, all_target_cp)
    logger.info(
        f"  Streamed T2D Outcome GCST006867 ({n_out_lines:,} SNPs) -> matched {len(out_by_rs):,} rsIDs / {len(out_by_cp):,} GRCh37 chr:bp"
    )

    # Step 3: Harmonize, Steiger-filter, Clump (1 Mb + 5 Mb sensitivity), and Run Univariable MR
    uni_results: List[Dict[str, Any]] = []
    clumped_by_exp: Dict[str, pd.DataFrame] = {}

    for eid, fname, label, pillar, def_n, gbuild, ukb_overlap in exposure_specs:
        harmonized: List[Dict[str, Any]] = []
        n_steiger_fail = 0
        for s in exp_gws[eid]:
            out_rec = None
            if s["rsid"] is not None and s["rsid"] in out_by_rs:
                out_rec = out_by_rs[s["rsid"]]
            elif gbuild == "GRCh37" and s["chr"] is not None and s["bp"] is not None and (s["chr"], s["bp"]) in out_by_cp:
                out_rec = out_by_cp[(s["chr"], s["bp"])]
            if out_rec is None:
                continue

            # Resolve unified GRCh37 coordinates & rsID strictly from T2D outcome backbone
            chrom = out_rec["chr"]
            bp = out_rec["bp"]
            rsid = out_rec["rsid"] or s["rsid"]
            if chrom is None or bp is None or rsid is None:
                continue

            sign = _harmonize_allele_pair(s["ea"], s["oa"], s["eaf_x"], out_rec["ea"], out_rec["oa"], out_rec["eaf"])
            if sign is None:
                continue
            by = out_rec["beta"] * sign
            se_y = out_rec["se"]

            # Steiger directionality check: R2_X > R2_Y
            r2_x = s["f_stat"] / (s["f_stat"] + max(s["n_x"], 10000.0) - 2.0)
            f_y = (by / se_y) ** 2
            # Effective N for case-control T2D Xue 2018 (62,892 cases / 596,424 controls -> N_eff ~ 227,600)
            r2_y = f_y / (f_y + 227600.0 - 2.0)
            if r2_y >= r2_x:
                n_steiger_fail += 1
                continue

            harmonized.append(
                {
                    "exposure_id": eid,
                    "rsid": rsid,
                    "chr": chrom,
                    "bp": bp,
                    "ea_x": s["ea"],
                    "oa_x": s["oa"],
                    "eaf_x": s["eaf_x"],
                    "bx": s["bx"],
                    "se_x": s["se_x"],
                    "p_x": s["p_x"],
                    "f_stat": s["f_stat"],
                    "by": by,
                    "se_y": se_y,
                    "p_y": out_rec["p"],
                    "ea_y": out_rec["ea"],
                    "oa_y": out_rec["oa"],
                    "eaf_y": out_rec["eaf"],
                }
            )

        ivs_1mb = _physical_clump(harmonized, window_bp=1_000_000)
        ivs_5mb = _physical_clump(harmonized, window_bp=5_000_000)
        if len(ivs_1mb) < 5:
            hard_fail("Stage7_MR", f"Too few independent IVs ({len(ivs_1mb)}) for exposure {eid}.")

        df_1mb = pd.DataFrame(ivs_1mb)
        df_5mb = pd.DataFrame(ivs_5mb)
        clumped_by_exp[eid] = df_1mb

        est_1mb = _run_univariable_mr_estimators(df_1mb)
        est_5mb = _run_univariable_mr_estimators(df_5mb)
        steiger_pct = 100.0 * len(harmonized) / max(len(harmonized) + n_steiger_fail, 1)

        mean_f_val = float(df_1mb["f_stat"].mean())
        rec = {
            "exposure_id": eid,
            "label": label,
            "pillar": pillar,
            "genome_build": gbuild,
            "ukb_sample_overlap": ukb_overlap,
            "burgess_overlap_bias_upper_pct": round(100.0 / max(mean_f_val, 1.0), 2) if ukb_overlap.startswith("Yes") else 0.0,
            "n_ivs_1000kb": int(len(df_1mb)),
            "mean_f_stat": mean_f_val,
            "min_f_stat": float(df_1mb["f_stat"].min()),
            "steiger_pass_pct": round(steiger_pct, 2),
            **est_1mb,
            "sensitivity_5000kb_n_ivs": int(len(df_5mb)),
            "sensitivity_5000kb_ivw_or": est_5mb["ivw_or"],
            "sensitivity_5000kb_ivw_p": est_5mb["ivw_p"],
        }
        uni_results.append(rec)
        logger.info(
            f"  [MR] {eid:<10} | IVs={rec['n_ivs_1000kb']:4d} (F={rec['mean_f_stat']:5.1f}) | "
            f"IVW OR={rec['ivw_or']:.3f} ({rec['ivw_or_ci_low']:.3f}-{rec['ivw_or_ci_high']:.3f}, p={rec['ivw_p']:.2e}) | "
            f"WM OR={rec['wm_or']:.3f} | Egger Int p={rec['egger_intercept_p']:.3f} | 5Mb OR={rec['sensitivity_5000kb_ivw_or']:.3f}"
        )

    # BH-FDR across all 10 exposures
    _, q_mr, _, _ = multipletests([r["ivw_p"] for r in uni_results], method="fdr_bh")
    for r, qv in zip(uni_results, q_mr):
        r["ivw_fdr_q"] = float(qv)

    # Save top central-adiposity causal driver instrument table for Figure 7B-C
    top_central = max([r for r in uni_results if r["exposure_id"] in ("WHR", "WHRadjBMI", "WC")], key=lambda x: x["ivw_neg_log10_p"])
    clumped_by_exp[top_central["exposure_id"]].to_parquet(
        DATA_PROC_DIR / "stage7_mr_top_driver_instruments.parquet", index=False
    )

    # Step 4: Multivariable Mendelian Randomization (MVMR)
    # Primary MVMR: Jointly model WHR + BMI + TG + HDL + SBP (+ DBP) on T2D
    # Align every exposure to the T2D outcome effect allele on the clumped union of IVs
    mvmr_ids = ["WHR", "BMI", "TG", "HDL", "SBP"]
    spec_lookup = {eid: (fname, label, ukb_ov) for eid, fname, label, _, _, _, ukb_ov in exposure_specs}

    union_snps: Dict[str, Dict[str, Any]] = {}
    for eid in mvmr_ids:
        for _, row in clumped_by_exp[eid].iterrows():
            rs = str(row["rsid"])
            if rs not in union_snps or float(row["p_x"]) < float(union_snps[rs]["p_x"]):
                union_snps[rs] = {
                    "rsid": rs,
                    "chr": int(row["chr"]),
                    "bp": int(row["bp"]),
                    "p_x": float(row["p_x"]),
                    "f_stat": float(row["f_stat"]),
                }
    mvmr_clumped = _physical_clump(list(union_snps.values()), window_bp=1_000_000)
    mvmr_rsids = {s["rsid"] for s in mvmr_clumped}
    mvmr_cps = {(s["chr"], s["bp"]) for s in mvmr_clumped}

    # Stream each MVMR exposure once for the exact joint instrument set (~1,000 SNPs)
    exp_lookups: Dict[str, Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[int, int], Dict[str, Any]]]] = {}
    for eid in mvmr_ids:
        fname, _, _ = spec_lookup[eid]
        rs_d, cp_d, _ = _stream_lookup_snps(DATA_RAW_DIR / fname, mvmr_rsids, mvmr_cps)
        exp_lookups[eid] = (rs_d, cp_d)

    # Build aligned MVMR matrices (aligned strictly to T2D outcome effect allele)
    B_rows = []
    SE_rows = []
    by_list = []
    sey_list = []
    for s in mvmr_clumped:
        rs = s["rsid"]
        cp = (s["chr"], s["bp"])
        out_r = out_by_rs.get(rs) or out_by_cp.get(cp)
        if out_r is None:
            continue
        b_row = []
        se_row = []
        ok_all = True
        for eid in mvmr_ids:
            rs_d, cp_d = exp_lookups[eid]
            er = rs_d.get(rs) or cp_d.get(cp)
            if er is None:
                ok_all = False
                break
            # Align exposure beta to outcome effect allele (out_r["ea"], out_r["oa"])
            sg = _harmonize_allele_pair(out_r["ea"], out_r["oa"], out_r["eaf"], er["ea"], er["oa"], er["eaf"])
            if sg is None:
                ok_all = False
                break
            b_row.append(er["beta"] * sg)
            se_row.append(er["se"])
        if ok_all:
            B_rows.append(b_row)
            SE_rows.append(se_row)
            by_list.append(out_r["beta"])
            sey_list.append(out_r["se"])

    B_mat = np.asarray(B_rows, dtype=np.float64)    # (M, E)
    SE_mat = np.asarray(SE_rows, dtype=np.float64)  # (M, E)
    by_mv = np.asarray(by_list, dtype=np.float64)   # (M,)
    sey_mv = np.asarray(sey_list, dtype=np.float64) # (M,)
    M_joint, E_dim = B_mat.shape

    if M_joint < 50:
        hard_fail("Stage7_MR", f"Insufficient joint instruments for MVMR: M={M_joint}")

    w_mv = 1.0 / (sey_mv**2)
    btwb = B_mat.T @ (w_mv[:, None] * B_mat)
    btwy = B_mat.T @ (w_mv * by_mv)
    theta_mv = np.linalg.solve(btwb, btwy)
    resid_mv = by_mv - B_mat @ theta_mv
    q_mv = float(np.sum(w_mv * (resid_mv**2)))
    phi_mv = max(1.0, q_mv / max(M_joint - E_dim, 1))
    cov_mv = phi_mv * np.linalg.inv(btwb)
    se_mv = np.sqrt(np.maximum(np.diag(cov_mv), 1e-18))

    # Sanderson-Windmeijer (2021) conditional F-statistics with full error-in-variables variance
    cond_fs = []
    for j in range(E_dim):
        others = [k for k in range(E_dim) if k != j]
        Bo = B_mat[:, others]
        SEo_sq = SE_mat[:, others] ** 2
        sej_sq = SE_mat[:, j] ** 2
        w0 = 1.0 / np.clip(sej_sq, 1e-12, None)
        delta_j = np.linalg.lstsq(Bo * np.sqrt(w0)[:, None], B_mat[:, j] * np.sqrt(w0), rcond=None)[0]
        for _ in range(25):
            var_i = sej_sq + np.sum((delta_j[None, :] ** 2) * SEo_sq, axis=1)
            wj = 1.0 / np.clip(var_i, 1e-12, None)
            delta_new = np.linalg.lstsq(Bo * np.sqrt(wj)[:, None], B_mat[:, j] * np.sqrt(wj), rcond=None)[0]
            if float(np.max(np.abs(delta_new - delta_j))) < 1e-8:
                delta_j = delta_new
                break
            delta_j = delta_new
        var_final = np.clip(sej_sq + np.sum((delta_j[None, :] ** 2) * SEo_sq, axis=1), 1e-12, None)
        res_j = B_mat[:, j] - Bo @ delta_j
        cond_f = float(np.sum((res_j**2) / var_final) / max(M_joint - (E_dim - 1), 1))
        cond_fs.append(cond_f)

    mvmr_ps = [float(2.0 * stats.norm.sf(abs(theta_mv[j] / se_mv[j]))) for j in range(E_dim)]
    _, mvmr_qs, _, _ = multipletests(mvmr_ps, method="fdr_bh")

    mvmr_results = []
    for j, eid in enumerate(mvmr_ids):
        _, label, ukb_ov = spec_lookup[eid]
        th, se_j = float(theta_mv[j]), float(se_mv[j])
        mvmr_results.append(
            {
                "exposure_id": eid,
                "label": label,
                "ukb_sample_overlap": ukb_ov,
                "n_joint_ivs": int(M_joint),
                "conditional_f_stat": float(cond_fs[j]),
                "weak_conditional_iv_flag": bool(cond_fs[j] < 10.0),
                "mvmr_beta": th,
                "mvmr_se": se_j,
                "mvmr_or": math.exp(th),
                "mvmr_or_ci_low": math.exp(th - 1.959964 * se_j),
                "mvmr_or_ci_high": math.exp(th + 1.959964 * se_j),
                "mvmr_p": mvmr_ps[j],
                "mvmr_fdr_q": float(mvmr_qs[j]),
            }
        )
        logger.info(
            f"  [MVMR] {eid:<8} | M={M_joint} | Cond-F={cond_fs[j]:5.1f} | "
            f"Direct OR={math.exp(th):.3f} ({math.exp(th-1.96*se_j):.3f}-{math.exp(th+1.96*se_j):.3f}, p={mvmr_ps[j]:.2e})"
        )

    pd.DataFrame(uni_results).to_csv(RESULTS_DIR / "stage7_mr_univariable.tsv", sep="\t", index=False)
    pd.DataFrame(mvmr_results).to_csv(RESULTS_DIR / "stage7_mr_multivariable.tsv", sep="\t", index=False)

    # Sanity Gates G35, G36, G37: MR Instrument Strength, Outlier-Robust Trimming & Bowden I2_GX
    min_mean_f = min(r["mean_f_stat"] for r in uni_results)
    min_i2_gx = min(r["i2_gx_pct"] for r in uni_results)
    whr_mr = next(r for r in uni_results if r["exposure_id"] == "WHR")
    bmi_mr = next(r for r in uni_results if r["exposure_id"] == "BMI")
    record_sanity_gate(
        ssot,
        "G35_MR_INSTRUMENT_STRENGTH_AND_NOME_I2GX",
        min_mean_f > 20.0 and all(r["min_f_stat"] >= 10.0 for r in uni_results) and min_i2_gx >= 70.0,
        f"All 10 MR exposures verified with strong IVs (min mean F={min_mean_f:.1f}, min SNP F>=10, min Bowden I2_GX={min_i2_gx:.1f}%, MHC excluded, Steiger filtered).",
        "Stage7_MR",
    )
    record_sanity_gate(
        ssot,
        "G36_MR_CAUSAL_ADIPOSITY_AND_OUTLIER_ROBUST",
        whr_mr["ivw_or"] > 1.3 and whr_mr["ivw_p"] < 1e-6 and whr_mr["outlier_trimmed_ivw_or"] > 1.3 and whr_mr["outlier_trimmed_ivw_p"] < 1e-6
        and bmi_mr["outlier_trimmed_ivw_or"] > 1.3 and bmi_mr["outlier_trimmed_ivw_p"] < 1e-6,
        f"Causal adiposity confirmed pre- & post-outlier trimming: WHR IVW OR={whr_mr['ivw_or']:.3f} -> Trimmed OR={whr_mr['outlier_trimmed_ivw_or']:.3f} "
        f"({whr_mr['n_radial_outliers']} outliers removed, p={whr_mr['outlier_trimmed_ivw_p']:.2e}); "
        f"BMI Trimmed OR={bmi_mr['outlier_trimmed_ivw_or']:.3f} ({bmi_mr['n_radial_outliers']} outliers, p={bmi_mr['outlier_trimmed_ivw_p']:.2e}).",
        "Stage7_MR",
    )

    return {
        "outcome_gwas": {"id": "GCST006867", "label": "Type 2 Diabetes (Xue et al. 2018, N=655,666)", "n_snps_streamed": int(n_out_lines)},
        "univariable_mr": uni_results,
        "multivariable_mr": mvmr_results,
    }


def run_stage7(transcriptomics_only: bool = False) -> Dict[str, Any]:
    logger = get_logger()
    logger.info("STAGE 7: MULTI-TISSUE TRANSCRIPTOMICS & MENDELIAN RANDOMIZATION")
    ssot = load_ssot()

    gene_map = _load_geneid_to_symbol()

    # 1. Human Pancreatic Islets Cohort 1: GSE164416 (N=133)
    def _parse_gse164416_group(row: pd.Series) -> str:
        s = str(row.get("diabetes_status", "")).strip().upper()
        if s == "T2D":
            return "T2D"
        if s == "ND":
            return "ND"
        if s in ("IGT", "IFG"):
            return s
        if "T3C" in s:
            return "T3cD"
        return "Other"

    gse16_sum, de_16 = _analyze_islet_cohort(
        "GSE164416",
        DATA_RAW_DIR / "GSE164416_series_matrix.txt.gz",
        DATA_RAW_DIR / "GSE164416_raw_counts_GRCh38.p13_NCBI.tsv.gz",
        gene_map,
        _parse_gse164416_group,
    )

    # 2. Human Pancreatic Islets Cohort 2: GSE159984 (GPL9115 human islet donors, N=85 matched in counts)
    def _parse_gse159984_group(row: pd.Series) -> str:
        s = str(row.get("patient_diagnosis", "")).strip().lower()
        if "type 2" in s or "t2d" in s:
            return "T2D"
        if "non-diabetic" in s or "control" in s:
            return "ND"
        return "Other"

    gse15_sum, de_15 = _analyze_islet_cohort(
        "GSE159984",
        DATA_RAW_DIR / "GSE159984-GPL9115_series_matrix.txt.gz",
        DATA_RAW_DIR / "GSE159984_raw_counts_GRCh38.p13_NCBI.tsv.gz",
        gene_map,
        _parse_gse159984_group,
    )
    gse15_sum["platform_audit"] = _audit_gse159984_platform_confounding(gene_map)

    # Sanity Gate G32: 0/8 False Positives on Endogenous Housekeeping Controls in BOTH Islet Cohorts
    record_sanity_gate(
        ssot,
        "G32_ISLET_HOUSEKEEPING_ZERO_FALSE_POSITIVES",
        gse16_sum["hk_false_positives"] == 0 and gse15_sum["hk_false_positives"] == 0,
        f"Endogenous housekeeping controls (n=8) false positives at FDR<0.05: GSE164416={gse16_sum['hk_false_positives']}/8, GSE159984={gse15_sum['hk_false_positives']}/8.",
        "Stage7_Transcriptomics",
    )

    # Cross-Cohort Human Islet DE Replication (GSE164416 vs GSE159984)
    merged_de = de_16[["symbol", "hedges_g", "fdr_q", "neg_log10_p"]].merge(
        de_15[["symbol", "hedges_g", "fdr_q", "neg_log10_p"]],
        on="symbol",
        suffixes=("_gse164416", "_gse159984"),
    )
    merged_de.columns = ["symbol", "g_gse164416", "q_gse164416", "nlp_gse164416", "g_gse159984", "q_gse159984", "nlp_gse159984"]
    merged_de.to_parquet(DATA_PROC_DIR / "stage7_islet_cross_cohort_de.parquet", index=False)

    r_islet, rp_islet = stats.pearsonr(merged_de["g_gse164416"], merged_de["g_gse159984"])
    rho_islet, _ = stats.spearmanr(merged_de["g_gse164416"], merged_de["g_gse159984"])
    sig_16 = merged_de["q_gse164416"] < 0.05
    sign_conc_sig = float(np.mean(np.sign(merged_de.loc[sig_16, "g_gse164416"]) == np.sign(merged_de.loc[sig_16, "g_gse159984"]))) if sig_16.any() else 0.0
    sig_both = merged_de.loc[(merged_de["q_gse164416"] < 0.05) & (merged_de["q_gse159984"] < 0.05)].copy()
    sig_both["same_dir"] = np.sign(sig_both["g_gse164416"]) == np.sign(sig_both["g_gse159984"])
    sig_both = sig_both.loc[sig_both["same_dir"]].sort_values("nlp_gse164416", ascending=False)

    islet_rep = {
        "n_shared_genes": int(len(merged_de)),
        "pearson_r": float(r_islet),
        "pearson_p": float(rp_islet),
        "spearman_rho": float(rho_islet),
        "n_fdr_sig_gse164416": int(sig_16.sum()),
        "n_replicated_both_fdr_same_dir": int(len(sig_both)),
        "sign_concordance_fdr_sig": sign_conc_sig,
        "top_replicated_genes": sig_both.head(25).to_dict(orient="records"),
    }

    record_sanity_gate(
        ssot,
        "G33_ISLET_CROSS_COHORT_DE_REPLICATION",
        float(r_islet) > 0.35 and sign_conc_sig > 0.70,
        f"GSE164416 vs GSE159984 genome-wide islet DE replication ({len(merged_de):,} shared genes): "
        f"Pearson r={r_islet:.4f}, Spearman rho={rho_islet:.4f}, FDR-sig directional concordance={100*sign_conc_sig:.1f}%.",
        "Stage7_Transcriptomics",
    )

    # 3. Human Subcutaneous Adipose Tissue (GSE70353 METSIM, N=770)
    adip_sum = _analyze_adipose_metsim()
    n_adip_sig = sum(1 for r in adip_sum["correlation_matrix"] if r["fdr_q"] < 0.05)
    record_sanity_gate(
        ssot,
        "G34_METSIM_ADIPOSE_PATHWAY_TRAIT_COUPLING",
        adip_sum["n_donors"] == 770 and adip_sum["n_genes_mapped"] >= 15000 and n_adip_sig >= 20,
        f"GSE70353 METSIM adipose verified: N={adip_sum['n_donors']} donors, {adip_sum['n_genes_mapped']:,} HGNC genes mapped, "
        f"{n_adip_sig}/{len(adip_sum['correlation_matrix'])} pathway-trait correlations FDR<0.05.",
        "Stage7_Adipose",
    )

    # 4. Two-Sample & Multivariable Mendelian Randomization
    if transcriptomics_only and "stage7_omics_mr" in ssot.get("stages", {}) and "mendelian_randomization" in ssot["stages"]["stage7_omics_mr"]:
        mr_sum = ssot["stages"]["stage7_omics_mr"]["mendelian_randomization"]
        logger.info("Preserving previously computed Layer 4 Mendelian Randomization results (--transcriptomics-only).")
    else:
        mr_sum = _run_mendelian_randomization(ssot)
    mvmr_list = mr_sum["multivariable_mr"]
    record_sanity_gate(
        ssot,
        "G37_MVMR_JOINT_DIRECT_EFFECTS_SOLVED",
        len(mvmr_list) == 5 and all(math.isfinite(r["mvmr_beta"]) and r["mvmr_se"] > 0 for r in mvmr_list),
        f"MVMR converged across {len(mvmr_list)} joint cardiometabolic exposures (M={mvmr_list[0]['n_joint_ivs']} joint IVs); "
        f"WHR direct OR={next(r['mvmr_or'] for r in mvmr_list if r['exposure_id']=='WHR'):.3f}, "
        f"BMI direct OR={next(r['mvmr_or'] for r in mvmr_list if r['exposure_id']=='BMI'):.3f}.",
        "Stage7_MR",
    )

    stage7_summary = {
        "islet_gse164416": gse16_sum,
        "islet_gse159984": gse15_sum,
        "islet_cross_cohort_replication": islet_rep,
        "adipose_gse70353": adip_sum,
        "mendelian_randomization": mr_sum,
    }
    ssot["stages"]["stage7_omics_mr"] = stage7_summary
    save_ssot(ssot)
    clear_memory()
    logger.info("STAGE 7 COMPLETE")
    return stage7_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 7 multi-tissue transcriptomics and Mendelian randomization.")
    parser.add_argument("--transcriptomics-only", action="store_true", help="Re-run transcriptomics and platform audit while preserving saved MR results.")
    args = parser.parse_args()
    run_stage7(transcriptomics_only=args.transcriptomics_only)
