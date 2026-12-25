"""Stage 1: Multi-cycle CDC NHANES (2011-2023) harmonization, fold-isolated
scaling, prescription drug and CKD parsing, and CDC NCHS linked mortality merge.

Cohort split (no cross-cycle imputation of unmeasured columns):
  - Discovery pool (6-pillar parity): Cycles G (2011-2012), H (2013-2014), I (2015-2016)
  - Primary temporal external validation: Cycle P (2017-March 2020)
  - Secondary temporal external validation (39 overlapping features): Cycle L (2021-2023)
  - Standalone Cycle J (2017-2018) is excluded because P_* includes Cycle J participants.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CYCLE_L_OVERLAP_FEATURES,
    DATA_PROC_DIR,
    DATA_RAW_DIR,
    DEMOGRAPHIC_FEATURES,
    FORBIDDEN_LEAKAGE_COLS,
    NHANES_CYCLE_SPECS,
    NUISANCE_CONFOUNDERS,
    PILLAR_ONTOLOGY,
    get_logger,
    hard_fail,
    load_ssot,
    nhanes_filename,
    record_sanity_gate,
    save_ssot,
)


def _clean_sas_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """SAS XPORT decodes exact 0.0 as ~5.3976e-79 in pandas; snap tiny floats to 0.0."""
    num_cols = df.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        arr = df[c].to_numpy(dtype=np.float64, copy=True)
        mask = np.isfinite(arr) & (np.abs(arr) < 1e-30)
        if np.any(mask):
            arr[mask] = 0.0
            df[c] = arr
    return df


def _load_xpt(filename: str, allow_duplicate_seqn: bool = False) -> pd.DataFrame:
    path = DATA_RAW_DIR / filename
    if not path.exists():
        hard_fail("Stage1_NHANES", f"Missing required raw XPT file: {filename}")
    try:
        df = pd.read_sas(path, format="xport", encoding="infer")
    except Exception as exc:
        hard_fail("Stage1_NHANES", f"Failed to parse SAS XPT {filename}: {exc}")
    df.columns = [str(c).upper() for c in df.columns]
    df = _clean_sas_zeros(df)
    if "SEQN" in df.columns:
        df["SEQN"] = df["SEQN"].round().astype("Int64")
        if (not allow_duplicate_seqn) and df["SEQN"].duplicated().any():
            hard_fail("Stage1_NHANES", f"Unexpected duplicate SEQN identifiers in {filename}")
    return df


def _load_rxq_drug_lookup() -> Dict[str, Dict[str, int]]:
    """Parse master CDC RXQ_DRUG.xpt into drug-ID -> {antidiabetic, statin, antihypertensive}."""
    drug = _load_xpt("RXQ_DRUG.xpt", allow_duplicate_seqn=True)
    cat_cols = [c for c in drug.columns if c.startswith("RXDDCN")]
    lookup: Dict[str, Dict[str, int]] = {}
    for _, row in drug.iterrows():
        gid = str(row.get("RXDDRGID", "")).strip()
        if not gid or gid.lower() == "nan":
            continue
        blob = " | ".join(
            str(row[c]).upper() for c in cat_cols if pd.notna(row[c]) and str(row[c]).strip() != ""
        )
        dname = str(row.get("RXDDRUG", "")).upper()
        full_txt = f"{blob} | {dname}"
        is_dm = int(
            any(k in full_txt for k in [
                "ANTIDIABETIC", "INSULIN", "METFORMIN", "SULFONYLUREA", "THIAZOLIDINEDIONE",
                "DPP-4", "GLP-1", "SGLT-2", "INCRETIN", "GLINIDE", "ALPHA-GLUCOSIDASE",
            ])
        )
        is_statin = int(
            any(k in full_txt for k in [
                "HMG-COA REDUCTASE", "STATIN", "ANTIHYPERLIPIDEMIC",
            ])
        )
        is_htn = int(
            any(k in full_txt for k in [
                "ACE INHIBITOR", "ANGIOTENSIN CONVERTING ENZYME", "ANGIOTENSIN II INHIBITOR",
                "ANGIOTENSIN RECEPTOR BLOCKER", "ANTIHYPERTENSIVE", "BETA BLOCKER",
                "CALCIUM CHANNEL BLOCK", "THIAZIDE", "LOOP DIURETIC", "POTASSIUM-SPARING DIURETIC",
                "POTASSIUM SPARING DIURETIC", "ALPHA/BETA", "VASODILATOR", "RENIN INHIBITOR",
            ])
        )
        lookup[gid] = {"dm": is_dm, "statin": is_statin, "htn": is_htn}
    return lookup


def _summarize_rxq_for_cycle(cycle: str, drug_lookup: Dict[str, Dict[str, int]]) -> Optional[pd.DataFrame]:
    """Summarize individual-level prescription flags strictly OUTSIDE Regime A predictors."""
    fname = nhanes_filename(cycle, "RXQ_RX")
    rx = _load_xpt(fname, allow_duplicate_seqn=True)
    if "RXDDRGID" not in rx.columns:
        # Cycle L omits drug-level RXDDRGID codes; return None without imputation
        return None
    rx["GID"] = rx["RXDDRGID"].astype(str).str.strip()
    rx["dm_rx"] = rx["GID"].map(lambda g: drug_lookup.get(g, {}).get("dm", 0)).astype(int)
    rx["statin_rx"] = rx["GID"].map(lambda g: drug_lookup.get(g, {}).get("statin", 0)).astype(int)
    rx["htn_rx"] = rx["GID"].map(lambda g: drug_lookup.get(g, {}).get("htn", 0)).astype(int)
    agg = (
        rx.groupby("SEQN", as_index=False)[["dm_rx", "statin_rx", "htn_rx"]]
        .max()
        .rename(
            columns={
                "dm_rx": "Any_Antidiabetic_Rx",
                "statin_rx": "Any_Statin_Rx",
                "htn_rx": "Any_Antihypertensive_Rx",
            }
        )
    )
    return agg


def _load_cdc_lmf(cycle: str) -> Optional[pd.DataFrame]:
    """Parse official CDC NCHS 2019 Public-Use Linked Mortality fixed-width ASCII file."""
    yr_map = {"G": "2011_2012", "H": "2013_2014", "I": "2015_2016"}
    if cycle not in yr_map:
        return None
    path = DATA_RAW_DIR / f"NHANES_{yr_map[cycle]}_MORT_2019_PUBLIC.dat"
    if not path.exists():
        hard_fail("Stage1_NHANES", f"Missing CDC Linked Mortality file: {path.name}")

    def _to_float(s: str) -> float:
        s = s.strip()
        if not s or s == ".":
            return float("nan")
        try:
            return float(s)
        except ValueError:
            return float("nan")

    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="ascii", errors="replace") as f:
        for ln in f:
            if len(ln.rstrip("\r\n")) < 46:
                continue
            seqn_str = ln[0:6].strip()
            if not seqn_str.isdigit():
                continue
            rows.append(
                {
                    "SEQN": int(seqn_str),
                    "LMF_ELIGSTAT": _to_float(ln[14:15]),
                    "LMF_MORTSTAT": _to_float(ln[15:16]),
                    "LMF_UCOD_LEADING": _to_float(ln[16:19]),
                    "LMF_DIABETES_FLAG": _to_float(ln[19:20]),
                    "LMF_HYPERTEN_FLAG": _to_float(ln[20:21]),
                    "LMF_PERMTH_EXM": _to_float(ln[45:48]),
                }
            )
    lmf_df = pd.DataFrame(rows)
    lmf_df["SEQN"] = lmf_df["SEQN"].astype("Int64")
    return lmf_df


def _compute_paq_met_minutes(df: pd.DataFrame, cycle: str) -> pd.Series:
    """Compute harmonized log1p(weekly MET-minutes) across G/H/I/P (GPAQ) and L (PAD790-820)."""
    n = len(df)
    total_met = np.zeros(n, dtype=np.float64)
    has_any = np.zeros(n, dtype=bool)

    if cycle == "L":
        # Redesigned Cycle L PAQ: moderate (PAD790Q/U, PAD800 -> 4 MET), vigorous (PAD810Q/U, PAD820 -> 8 MET)
        unit_scale = {"D": 7.0, "W": 1.0, "M": 1.0 / 4.3333, "Y": 1.0 / 52.0}
        for q_cnt, q_unit, q_min, met_w in [
            ("PAD790Q", "PAD790U", "PAD800", 4.0),
            ("PAD810Q", "PAD810U", "PAD820", 8.0),
        ]:
            if q_cnt not in df.columns:
                continue
            cnt = pd.to_numeric(df[q_cnt], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            valid_q = np.isfinite(cnt) & (cnt >= 0.0) & (cnt < 7777.0)
            has_any |= valid_q
            cnt[~valid_q] = np.nan
            u_raw = df[q_unit].astype(str).str.strip().str.upper() if q_unit in df.columns else pd.Series("", index=df.index)
            u_mult = u_raw.map(unit_scale).to_numpy(dtype=np.float64, copy=True)
            mins = pd.to_numeric(df[q_min], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            mins[(mins >= 7777.0) | (mins < 0.0) | (mins > 1440.0)] = np.nan
            contrib = np.where((cnt > 0) & np.isfinite(u_mult) & np.isfinite(mins), cnt * u_mult * mins * met_w, 0.0)
            total_met += contrib
        out = np.where(has_any, np.log1p(np.clip(total_met, 0.0, 50000.0)), np.nan)
        return pd.Series(out, index=df.index, dtype=np.float64)

    def _clean_days(s: pd.Series) -> np.ndarray:
        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, copy=True)
        v[(v > 7) | (v < 0)] = np.nan
        return v

    def _clean_mins(s: pd.Series) -> np.ndarray:
        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, copy=True)
        v[(v >= 7777) | (v < 0) | (v > 1440)] = np.nan
        return v

    triplets = [
        ("PAQ605", "PAQ610", "PAD615", 8.0),
        ("PAQ620", "PAQ625", "PAD630", 4.0),
        ("PAQ635", "PAQ640", "PAD645", 4.0),
        ("PAQ650", "PAQ655", "PAD660", 8.0),
        ("PAQ665", "PAQ670", "PAD675", 4.0),
    ]
    for q_flag, q_days, q_mins, met_w in triplets:
        if q_flag not in df.columns:
            continue
        flag = pd.to_numeric(df[q_flag], errors="coerce").to_numpy(dtype=np.float64)
        valid_q = np.isin(flag, [1.0, 2.0])
        has_any |= valid_q
        if q_days in df.columns and q_mins in df.columns:
            days = _clean_days(df[q_days])
            mins = _clean_mins(df[q_mins])
            contrib = np.where((flag == 1.0) & np.isfinite(days) & np.isfinite(mins), days * mins * met_w, 0.0)
            total_met += contrib

    out = np.where(has_any, np.log1p(np.clip(total_met, 0.0, 50000.0)), np.nan)
    return pd.Series(out, index=df.index, dtype=np.float64)


def _compute_alcohol_drinks_wk(df: pd.DataFrame, cycle: str) -> pd.Series:
    """Harmonize weekly alcohol intake log1p(drinks/week) across G/H/I (ALQ120Q/U) and P/L (ALQ121)."""
    n = len(df)
    drinks_wk = np.full(n, np.nan, dtype=np.float64)
    alq130 = pd.to_numeric(df.get("ALQ130", np.nan), errors="coerce").to_numpy(dtype=np.float64, copy=True)
    alq130[(alq130 >= 777) | (alq130 < 0) | (alq130 > 50)] = np.nan

    if cycle in ("G", "H", "I"):
        alq101 = pd.to_numeric(df.get("ALQ101", np.nan), errors="coerce").to_numpy(dtype=np.float64)
        alq110 = pd.to_numeric(df.get("ALQ110", np.nan), errors="coerce").to_numpy(dtype=np.float64)
        q = pd.to_numeric(df.get("ALQ120Q", np.nan), errors="coerce").to_numpy(dtype=np.float64, copy=True)
        u = pd.to_numeric(df.get("ALQ120U", np.nan), errors="coerce").to_numpy(dtype=np.float64, copy=True)
        q[(q >= 777) | (q < 0) | (q > 365)] = np.nan

        non_drinker = (alq101 == 2.0) | (alq110 == 2.0) | (q == 0.0)
        drinks_wk[non_drinker] = 0.0
        days_wk = np.where(u == 1.0, q, np.where(u == 2.0, q / 4.3333, np.where(u == 3.0, q / 52.0, np.nan)))
        valid = (~non_drinker) & np.isfinite(days_wk) & np.isfinite(alq130)
        drinks_wk[valid] = np.clip(days_wk[valid] * alq130[valid], 0.0, 100.0)
    else:
        # P and L: ALQ111 (ever alcohol: 1=Yes, 2=No), ALQ121 (ordinal frequency 0..10)
        alq111 = pd.to_numeric(df.get("ALQ111", np.nan), errors="coerce").to_numpy(dtype=np.float64)
        alq121 = pd.to_numeric(df.get("ALQ121", np.nan), errors="coerce").to_numpy(dtype=np.float64)
        freq_map = {
            0.0: 0.0,
            1.0: 7.0,
            2.0: 5.5,
            3.0: 3.5,
            4.0: 2.0,
            5.0: 1.0,
            6.0: 2.5 / 4.3333,
            7.0: 1.0 / 4.3333,
            8.0: 9.0 / 52.0,
            9.0: 4.5 / 52.0,
            10.0: 1.5 / 52.0,
        }
        days_wk = np.array([freq_map.get(v, np.nan) for v in alq121], dtype=np.float64)
        non_drinker = (alq111 == 2.0) | (alq121 == 0.0)
        drinks_wk[non_drinker] = 0.0
        valid = (~non_drinker) & np.isfinite(days_wk) & np.isfinite(alq130)
        drinks_wk[valid] = np.clip(days_wk[valid] * alq130[valid], 0.0, 100.0)

    out = np.where(np.isfinite(drinks_wk), np.log1p(np.clip(drinks_wk, 0.0, 100.0)), np.nan)
    return pd.Series(out, index=df.index, dtype=np.float64)


def _compute_phq9(df: pd.DataFrame) -> pd.Series:
    """Compute valid PHQ-9 depressive symptom score (0-27) from DPQ010..DPQ090."""
    dpq_cols = [f"DPQ0{i}0" for i in range(1, 10) if f"DPQ0{i}0" in df.columns]
    if len(dpq_cols) < 9:
        return pd.Series(np.nan, index=df.index, dtype=np.float64)
    mat = df[dpq_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    mat[~np.isin(mat, [0.0, 1.0, 2.0, 3.0])] = np.nan
    n_valid = np.sum(np.isfinite(mat), axis=1)
    raw_sum = np.nansum(mat, axis=1)
    # Require >= 7 of 9 items answered; prorate if 7-8 items answered
    score = np.where(n_valid >= 7, raw_sum * (9.0 / np.maximum(n_valid, 1)), np.nan)
    return pd.Series(np.clip(score, 0.0, 27.0), index=df.index, dtype=np.float64)


def build_nhanes_cycle(
    cycle: str, drug_lookup: Dict[str, Dict[str, int]]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Merge CDC XPT modules for one NHANES cycle and harmonize all six pillars."""
    logger = get_logger()
    spec = NHANES_CYCLE_SPECS[cycle]
    cycle_label = spec["label"]
    mods = spec["modules"]
    logger.info(f"Ingesting {cycle_label} (Cycle {cycle}) from {len(mods)} official CDC XPT modules")

    merged = _load_xpt(nhanes_filename(cycle, "DEMO"))
    n_total_raw = len(merged)

    for mod in mods[1:]:
        if mod == "RXQ_RX":
            continue  # Handled separately via many-to-one medication summary strictly outside X
        sub = _load_xpt(nhanes_filename(cycle, mod))
        overlap = [c for c in sub.columns if c != "SEQN" and c in merged.columns]
        if overlap:
            sub = sub.rename(columns={c: f"{c}_{mod}" for c in overlap})
        merged = merged.merge(sub, on="SEQN", how="left", validate="one_to_one")

    # Merge prescription medication flags strictly outside X
    rx_df = _summarize_rxq_for_cycle(cycle, drug_lookup)
    if rx_df is not None:
        merged = merged.merge(rx_df, on="SEQN", how="left", validate="one_to_one")

    # Merge CDC NCHS Linked Mortality Files for G, H, I strictly outside X
    lmf_df = _load_cdc_lmf(cycle)
    if lmf_df is not None:
        merged = merged.merge(lmf_df, on="SEQN", how="left", validate="one_to_one")

    # Harmonize primary survey weights
    mec_col = "WTMECPRP" if cycle == "P" else "WTMEC2YR"
    saf_col = "WTSAFPRP" if cycle == "P" else "WTSAF2YR"
    if saf_col not in merged.columns:
        for cand in [f"{saf_col}_TRIGLY", f"{saf_col}_INS"]:
            if cand in merged.columns:
                merged[saf_col] = merged[cand]
                break

    # Epidemiological Hygiene & Inclusion/Exclusion Flowchart
    flow: Dict[str, Any] = {"cycle": cycle, "cycle_label": cycle_label, "n_total_demo": int(n_total_raw)}

    # 1. Adults >= 20 years
    age = pd.to_numeric(merged["RIDAGEYR"], errors="coerce")
    m_adult = age >= 20
    df = merged.loc[m_adult].copy()
    flow["n_adults_ge20"] = int(len(df))
    flow["n_excluded_lt20"] = int(n_total_raw - len(df))

    # 2. Exclude pregnant individuals (RIDEXPRG == 1)
    preg = pd.to_numeric(df["RIDEXPRG"], errors="coerce")
    m_preg = preg == 1
    flow["n_excluded_pregnant"] = int(m_preg.sum())
    df = df.loc[~m_preg].copy()

    # 3. Refined Probable Type 1 Diabetes Exclusion:
    # DIQ010 == 1 AND onset < 30y AND DIQ050 == 1 (current insulin) AND
    # continuous insulin started within 1 yr of diagnosis (or DIQ070 != 1 when DID060 is missing)
    age_cur = pd.to_numeric(df["RIDAGEYR"], errors="coerce")
    diq010 = pd.to_numeric(df["DIQ010"], errors="coerce")
    did040 = pd.to_numeric(df["DID040"], errors="coerce")
    diq050 = pd.to_numeric(df["DIQ050"], errors="coerce")
    did060 = pd.to_numeric(df.get("DID060", np.nan), errors="coerce")
    diq060u = pd.to_numeric(df.get("DIQ060U", np.nan), errors="coerce")
    diq070 = pd.to_numeric(df["DIQ070"], errors="coerce")

    onset_lt30 = ((did040 >= 0) & (did040 < 30)) | (did040 == 666)
    age_dx = np.where(did040 == 666, 0.5, np.where((did040 >= 0) & (did040 <= 120), did040, np.nan))
    dm_dur_yr = np.clip(age_cur.to_numpy(dtype=np.float64) - age_dx, 0.0, 100.0)
    ins_dur_yr = np.full(len(df), np.nan, dtype=np.float64)
    d60 = did060.to_numpy(dtype=np.float64)
    u60 = diq060u.to_numpy(dtype=np.float64)
    ins_dur_yr[d60 == 666] = 0.04  # < 1 month
    m_mo = (d60 >= 0) & (d60 < 600) & (u60 == 1)
    m_yr = (d60 >= 0) & (d60 < 120) & (u60 == 2)
    ins_dur_yr[m_mo] = d60[m_mo] / 12.0
    ins_dur_yr[m_yr] = d60[m_yr]

    delay_yr = dm_dur_yr - ins_dur_yr
    ins_within_1yr = np.where(
        np.isfinite(delay_yr),
        delay_yr <= 1.0,
        (diq070 != 1).to_numpy(),
    )
    m_t1d = (diq010 == 1) & onset_lt30 & (diq050 == 1) & pd.Series(ins_within_1yr, index=df.index)
    flow["n_excluded_probable_t1d"] = int(m_t1d.sum())
    df = df.loc[~m_t1d].copy()
    flow["n_eligible_adults"] = int(len(df))

    # Harmonized 6-Pillar Feature Engineering
    out = pd.DataFrame(index=df.index)
    out["SEQN"] = df["SEQN"].astype(int)
    out["Cycle_Code"] = cycle
    out["Cycle"] = cycle_label

    # Survey design & weights
    out["WTMEC_ANALYTIC"] = pd.to_numeric(df[mec_col], errors="coerce")
    out["WTSAF_ANALYTIC"] = pd.to_numeric(df.get(saf_col, np.nan), errors="coerce")
    out["SDMVPSU"] = pd.to_numeric(df["SDMVPSU"], errors="coerce")
    out["SDMVSTRA"] = pd.to_numeric(df["SDMVSTRA"], errors="coerce")

    # Demographics & Nuisance Covariates
    out["Age"] = pd.to_numeric(df["RIDAGEYR"], errors="coerce")
    sex_raw = pd.to_numeric(df["RIAGENDR"], errors="coerce")
    out["Sex_Female"] = np.where(sex_raw == 2, 1.0, np.where(sex_raw == 1, 0.0, np.nan))
    out["RIDRETH3"] = pd.to_numeric(df["RIDRETH3"], errors="coerce")
    out["Race_Hispanic"] = out["RIDRETH3"].isin([1, 2]).astype(float)
    out["Race_Black"] = (out["RIDRETH3"] == 4).astype(float)
    out["Race_Asian"] = (out["RIDRETH3"] == 6).astype(float)
    out["Race_Other"] = (out["RIDRETH3"] == 7).astype(float)
    educ = pd.to_numeric(df["DMDEDUC2"], errors="coerce")
    out["Education_Level"] = educ.where(educ.isin([1, 2, 3, 4, 5]), np.nan)
    out["PIR"] = pd.to_numeric(df["INDFMPIR"], errors="coerce")

    # Pillar 1: Central Adiposity & Anthropometric Topology
    wt = pd.to_numeric(df["BMXWT"], errors="coerce")
    ht = pd.to_numeric(df["BMXHT"], errors="coerce")
    bmi = pd.to_numeric(df["BMXBMI"], errors="coerce")
    waist = pd.to_numeric(df["BMXWAIST"], errors="coerce")
    out["BMXWT"] = wt
    out["BMXHT"] = ht
    out["BMXBMI"] = bmi
    out["BMXWAIST"] = waist
    out["WHtR"] = waist / ht.replace(0, np.nan)
    ecc_sq = np.square(waist / (2.0 * np.pi)) / np.square(0.5 * ht.replace(0, np.nan))
    out["BRI"] = 364.2 - 365.5 * np.sqrt(np.clip(1.0 - ecc_sq, 1e-6, 1.0))

    # Native hip circumference and WHR where measured (Cycles P and L; left NaN in G/H/I)
    if "BMXHIP" in df.columns:
        hip = pd.to_numeric(df["BMXHIP"], errors="coerce")
        out["BMXHIP"] = hip
        out["WHR"] = waist / hip.replace(0, np.nan)
    else:
        out["BMXHIP"] = np.nan
        out["WHR"] = np.nan

    # Pillar 2: Atherogenic Dyslipidemia & Hepatic Lipotoxicity
    tr_col = "LBXTLG" if ("LBXTLG" in df.columns and "LBXTR" not in df.columns) else "LBXTR"
    tr = pd.to_numeric(df[tr_col], errors="coerce")
    hdl = pd.to_numeric(df["LBDHDD"], errors="coerce")
    ldl = pd.to_numeric(df["LBDLDL"], errors="coerce")
    tc = pd.to_numeric(df["LBXTC"], errors="coerce")
    out["LBXTR"] = tr
    out["LBDHDD"] = hdl
    out["LBDLDL"] = ldl
    out["LBXTC"] = tc
    out["TG_HDL"] = tr / hdl.replace(0, np.nan)
    out["Non_HDL"] = tc - hdl
    out["AIP"] = np.log10((tr.clip(lower=1.0) * 0.01129) / (hdl.clip(lower=1.0) * 0.02586))

    alt = pd.to_numeric(df["LBXSATSI"], errors="coerce")
    ast = pd.to_numeric(df["LBXSASSI"], errors="coerce")
    ggt = pd.to_numeric(df["LBXSGTSI"], errors="coerce")
    out["ALT"] = alt
    out["AST"] = ast
    out["AST_ALT"] = ast / alt.clip(lower=1.0)
    out["GGT"] = ggt
    out["Uric_Acid"] = pd.to_numeric(df["LBXSUA"], errors="coerce")

    # Pillar 3: Familial history and obstetric phenotypes (not collected in Cycle L; left NaN)
    if "MCQ300C" in df.columns:
        mcq = pd.to_numeric(df["MCQ300C"], errors="coerce")
        out["Family_History_T2D"] = np.where(mcq == 1, 1.0, np.where(mcq == 2, 0.0, np.nan))
    else:
        out["Family_History_T2D"] = np.nan

    if "RHQ162" in df.columns and "RHQ172" in df.columns:
        rhq162 = pd.to_numeric(df["RHQ162"], errors="coerce")
        rhq172 = pd.to_numeric(df["RHQ172"], errors="coerce")
        rhq131 = pd.to_numeric(df.get("RHQ131", np.nan), errors="coerce")
        is_male = out["Sex_Female"] == 0.0
        never_preg = rhq131 == 2.0

        gdm = np.full(len(df), np.nan, dtype=np.float64)
        gdm[is_male] = 0.0
        gdm[(~is_male) & (rhq162 == 1)] = 1.0
        gdm[(~is_male) & (rhq162.isin([2, 3]) | never_preg)] = 0.0
        gdm[(~is_male) & np.isnan(gdm) & (~rhq162.isin([7, 9]))] = 0.0
        out["Gestational_DM"] = gdm

        macro = np.full(len(df), np.nan, dtype=np.float64)
        macro[is_male] = 0.0
        macro[(~is_male) & (rhq172 == 1)] = 1.0
        macro[(~is_male) & ((rhq172 == 2) | never_preg)] = 0.0
        macro[(~is_male) & np.isnan(macro) & (~rhq172.isin([7, 9]))] = 0.0
        out["Macrosomia_9lb"] = macro
    else:
        out["Gestational_DM"] = np.nan
        out["Macrosomia_9lb"] = np.nan

    # Pillar 4: Dietary Fatty Acid Stoichiometry, Alcohol, Food Security & Lifestyle
    kcal = pd.to_numeric(df["DR1TKCAL"], errors="coerce")
    kcal_valid = kcal.where(kcal >= 200.0, np.nan)
    carb = pd.to_numeric(df["DR1TCARB"], errors="coerce")
    fibe = pd.to_numeric(df["DR1TFIBE"], errors="coerce")
    tfat = pd.to_numeric(df["DR1TTFAT"], errors="coerce")
    sfat = pd.to_numeric(df["DR1TSFAT"], errors="coerce")
    mfat = pd.to_numeric(df["DR1TMFAT"], errors="coerce")
    pfat = pd.to_numeric(df["DR1TPFAT"], errors="coerce")
    sodi = pd.to_numeric(df["DR1TSODI"], errors="coerce")

    out["DR1TKCAL"] = kcal_valid
    out["SFA_PUFA"] = np.where((kcal_valid.notna()) & (pfat > 0.1), sfat / pfat.clip(lower=0.1), np.nan)
    out["MUFA_SFA"] = np.where((kcal_valid.notna()) & (sfat > 0.1), mfat / sfat.clip(lower=0.1), np.nan)
    out["PUFA_SFA"] = np.where((kcal_valid.notna()) & (sfat > 0.1), pfat / sfat.clip(lower=0.1), np.nan)
    out["Fiber_per_1000kcal"] = np.where(kcal_valid.notna(), 1000.0 * fibe / kcal_valid, np.nan)
    out["PctE_Carb"] = np.where(kcal_valid.notna(), 100.0 * (4.0 * carb) / kcal_valid, np.nan)
    out["PctE_Fat"] = np.where(kcal_valid.notna(), 100.0 * (9.0 * tfat) / kcal_valid, np.nan)
    out["Dietary_Sodium"] = np.where(kcal_valid.notna(), sodi, np.nan)
    out["Physical_Activity_MET"] = _compute_paq_met_minutes(df, cycle)

    smq020 = pd.to_numeric(df["SMQ020"], errors="coerce")
    smq040 = pd.to_numeric(df["SMQ040"], errors="coerce")
    smoker = np.full(len(df), np.nan, dtype=np.float64)
    smoker[(smq020 == 1) & (smq040.isin([1, 2]))] = 1.0
    smoker[(smq020 == 2) | ((smq020 == 1) & (smq040 == 3))] = 0.0
    out["Current_Smoker"] = smoker
    out["Alcohol_Drinks_Wk"] = _compute_alcohol_drinks_wk(df, cycle)

    fsdad = pd.to_numeric(df.get("FSDAD", np.nan), errors="coerce")
    fsdad_clean = fsdad.where(fsdad.isin([1, 2, 3, 4]), np.nan)
    out["Food_Insecurity"] = fsdad_clean - 1.0  # 0=Full, 1=Marginal, 2=Low, 3=Very Low
    out["Food_Insecure_Binary"] = np.where(fsdad_clean.isin([3, 4]), 1.0, np.where(fsdad_clean.isin([1, 2]), 0.0, np.nan))

    # Pillar 5: Hemodynamic (Mercury BPX vs Oscillometric BPXO) & Renal Stress
    if spec["bp_mod"] == "BPXO":
        sbp_cols = [c for c in ["BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in df.columns]
        dbp_cols = [c for c in ["BPXODI1", "BPXODI2", "BPXODI3"] if c in df.columns]
        out["BP_Device_Oscillometric"] = 1.0
    else:
        sbp_cols = [c for c in ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"] if c in df.columns]
        dbp_cols = [c for c in ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"] if c in df.columns]
        out["BP_Device_Oscillometric"] = 0.0
    sbp_mat = df[sbp_cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)
    dbp_mat = df[dbp_cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)
    out["SBP"] = sbp_mat.mean(axis=1)
    out["DBP"] = dbp_mat.mean(axis=1)
    out["PP"] = out["SBP"] - out["DBP"]
    out["MAP"] = out["DBP"] + (out["SBP"] - out["DBP"]) / 3.0

    # Native hs-CRP where measured (Cycles I, P, and L; left NaN in G/H)
    if "LBXHSCRP" in df.columns:
        hscrp = pd.to_numeric(df["LBXHSCRP"], errors="coerce")
        out["LBXHSCRP"] = hscrp
        out["hsCRP_log"] = np.log1p(hscrp.clip(lower=0.0))
    else:
        out["LBXHSCRP"] = np.nan
        out["hsCRP_log"] = np.nan

    out["Creatinine"] = pd.to_numeric(df["LBXSCR"], errors="coerce")
    out["Albumin"] = pd.to_numeric(df["LBXSAL"], errors="coerce")
    out["BUN"] = pd.to_numeric(df["LBXSBU"], errors="coerce")

    # Pillar 6: Longitudinal Weight Trajectory (WHQ), Sleep (SLQ), Psychosocial Distress (DPQ)
    LB_TO_KG = 0.45359237
    if "WHD140" in df.columns:
        w140 = pd.to_numeric(df["WHD140"], errors="coerce")
        w140 = w140.where((w140 >= 50) & (w140 <= 700), np.nan) * LB_TO_KG
        out["Max_Lifetime_Wt_kg"] = w140
        out["Wt_Cycling_Ratio"] = w140 / wt.replace(0, np.nan)
    else:
        out["Max_Lifetime_Wt_kg"] = np.nan
        out["Wt_Cycling_Ratio"] = np.nan

    if "WHD110" in df.columns:
        w110 = pd.to_numeric(df["WHD110"], errors="coerce")
        w110 = w110.where((w110 >= 50) & (w110 <= 700), np.nan) * LB_TO_KG
        # For younger adults (<36y) where CDC skips WHD110, use WHD120 (weight at age 25) or WHD050 (1 yr ago) ONLY if valid
        w120 = pd.to_numeric(df.get("WHD120", np.nan), errors="coerce")
        w120 = w120.where((w120 >= 50) & (w120 <= 700), np.nan) * LB_TO_KG
        w050 = pd.to_numeric(df.get("WHD050", np.nan), errors="coerce")
        w050 = w050.where((w050 >= 50) & (w050 <= 700), np.nan) * LB_TO_KG
        wt_hist = w110.fillna(w120).fillna(w050)
        out["Wt_10yr_Ago_kg"] = wt_hist
        out["Pct_Wt_Change_10yr"] = np.clip(100.0 * (wt - wt_hist) / wt_hist.replace(0, np.nan), -60.0, 150.0)
    else:
        out["Wt_10yr_Ago_kg"] = np.nan
        out["Pct_Wt_Change_10yr"] = np.nan

    sl_col = "SLD010H" if "SLD010H" in df.columns else "SLD012"
    sl_h = pd.to_numeric(df.get(sl_col, np.nan), errors="coerce")
    sl_h = sl_h.where((sl_h >= 1.0) & (sl_h <= 24.0), np.nan)
    out["Sleep_Hours"] = sl_h
    out["Sleep_Abnormal"] = np.where(sl_h.isna(), np.nan, np.where((sl_h < 6.0) | (sl_h > 9.0), 1.0, 0.0))
    out["PHQ9_Score"] = _compute_phq9(df)

    # Held-out endpoints, medications, CKD history, and mortality (excluded from predictors)
    glu = pd.to_numeric(df["LBXGLU"], errors="coerce")
    ghb = pd.to_numeric(df["LBXGH"], errors="coerce")
    ins = pd.to_numeric(df["LBXIN"], errors="coerce")
    out["LBXGLU"] = glu
    out["LBXGH"] = ghb
    out["LBXIN"] = ins
    out["HOMA_IR"] = (glu * ins) / 405.0
    out["HOMA_B"] = (360.0 * ins) / np.clip(glu - 63.0, 5.0, None)
    out["TyG"] = np.log(np.clip((tr * glu) / 2.0, 1.0, None))
    out["DIQ010"] = pd.to_numeric(df["DIQ010"], errors="coerce")
    out["DIQ050"] = pd.to_numeric(df["DIQ050"], errors="coerce")
    out["DIQ070"] = pd.to_numeric(df["DIQ070"], errors="coerce")

    # Medications (from RXQ_RX + RXQ_DRUG in G/H/I/P; NaN in L)
    if rx_df is not None:
        dm_rx = pd.to_numeric(df["Any_Antidiabetic_Rx"], errors="coerce").fillna(0.0)
        dm_rx = np.where((dm_rx == 1.0) | (out["DIQ050"] == 1.0) | (out["DIQ070"] == 1.0), 1.0, 0.0)
        st_rx = pd.to_numeric(df["Any_Statin_Rx"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        ht_rx = pd.to_numeric(df["Any_Antihypertensive_Rx"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        out["Any_Antidiabetic_Rx"] = dm_rx
        out["Any_Statin_Rx"] = st_rx
        out["Any_Antihypertensive_Rx"] = ht_rx
        out["Cardiometabolic_Med_User"] = ((dm_rx == 1.0) | (st_rx == 1.0) | (ht_rx == 1.0)).astype(float)
    else:
        out["Any_Antidiabetic_Rx"] = np.where((out["DIQ050"] == 1.0) | (out["DIQ070"] == 1.0), 1.0, 0.0)
        out["Any_Statin_Rx"] = np.nan
        out["Any_Antihypertensive_Rx"] = np.nan
        out["Cardiometabolic_Med_User"] = np.nan

    # CKD history from KIQ_U (strictly for Stage 6 Regime B complication enrichment)
    kiq022 = pd.to_numeric(df.get("KIQ022", np.nan), errors="coerce")
    out["CKD_History"] = np.where(kiq022 == 1.0, 1.0, np.where(kiq022 == 2.0, 0.0, np.nan))

    # Linked Mortality columns (G, H, I only)
    for lcol in [
        "LMF_ELIGSTAT", "LMF_MORTSTAT", "LMF_UCOD_LEADING",
        "LMF_DIABETES_FLAG", "LMF_HYPERTEN_FLAG", "LMF_PERMTH_EXM",
    ]:
        out[lcol] = pd.to_numeric(df[lcol], errors="coerce") if lcol in df.columns else np.nan

    # Cohort Stratification: Primary Fasting, Undiagnosed-Only, Med-Naive, Prediabetes, Non-Fasting
    m_fasting = out["LBXGLU"].notna() & out["LBXGH"].notna() & out["LBXTR"].notna() & out["LBXIN"].notna()
    flow["n_fasting_complete_panel"] = int(m_fasting.sum())

    is_t2d_fast = (out["DIQ010"] == 1) | (out["LBXGH"] >= 6.5) | (out["LBXGLU"] >= 126.0)
    is_undiag_t2d_fast = (
        (out["DIQ010"] != 1)
        & (~out["DIQ010"].isin([7, 9]))
        & out["DIQ010"].notna()
        & ((out["LBXGH"] >= 6.5) | (out["LBXGLU"] >= 126.0))
    )
    is_norm_fast = (
        (out["DIQ010"] != 1)
        & (~out["DIQ010"].isin([7, 9]))
        & out["DIQ010"].notna()
        & (out["LBXGH"] < 5.7)
        & (out["LBXGLU"] < 100.0)
    )
    is_predm_fast = m_fasting & (~is_t2d_fast) & (~is_norm_fast) & (~out["DIQ010"].isin([7, 9])) & out["DIQ010"].notna()

    out["Fasting_Complete"] = m_fasting.astype(int)
    out["Glycemic_Status_Fasting"] = "Excluded_Missing"
    out.loc[m_fasting & is_norm_fast, "Glycemic_Status_Fasting"] = "Normoglycemic"
    out.loc[is_predm_fast, "Glycemic_Status_Fasting"] = "Prediabetes"
    out.loc[m_fasting & is_t2d_fast, "Glycemic_Status_Fasting"] = "T2D"
    out["Undiagnosed_T2D"] = (m_fasting & is_undiag_t2d_fast).astype(int)

    out["Y_Primary"] = np.nan
    out.loc[m_fasting & is_norm_fast, "Y_Primary"] = 0.0
    out.loc[m_fasting & is_t2d_fast, "Y_Primary"] = 1.0

    # Arm 2: Undiagnosed T2D vs Normoglycemic (excludes previously diagnosed DIQ010==1)
    out["Y_Undiagnosed"] = np.nan
    out.loc[m_fasting & is_norm_fast, "Y_Undiagnosed"] = 0.0
    out.loc[m_fasting & is_undiag_t2d_fast, "Y_Undiagnosed"] = 1.0

    # Arm 4: Full-Adult Non-Fasting Sensitivity (all eligible adults with LBXGH + DIQ010)
    m_nf = out["LBXGH"].notna() & out["DIQ010"].notna() & (~out["DIQ010"].isin([7, 9]))
    is_t2d_nf = (out["DIQ010"] == 1) | (out["LBXGH"] >= 6.5)
    is_norm_nf = (out["DIQ010"] != 1) & (out["LBXGH"] < 5.7)
    out["Y_NonFasting"] = np.nan
    out.loc[m_nf & is_norm_nf, "Y_NonFasting"] = 0.0
    out.loc[m_nf & is_t2d_nf, "Y_NonFasting"] = 1.0

    flow["n_fasting_t2d"] = int((out["Y_Primary"] == 1.0).sum())
    flow["n_fasting_undiagnosed_t2d"] = int((out["Y_Undiagnosed"] == 1.0).sum())
    flow["n_fasting_normoglycemic"] = int((out["Y_Primary"] == 0.0).sum())
    flow["n_fasting_primary_binary"] = int(out["Y_Primary"].notna().sum())
    flow["n_fasting_prediabetes_audit"] = int((out["Glycemic_Status_Fasting"] == "Prediabetes").sum())
    flow["n_fasting_med_naive_binary"] = int(((out["Y_Primary"].notna()) & (out["Cardiometabolic_Med_User"] == 0.0)).sum())
    flow["n_fasting_med_naive_t2d"] = int(((out["Y_Primary"] == 1.0) & (out["Cardiometabolic_Med_User"] == 0.0)).sum())
    flow["n_nonfasting_t2d"] = int((out["Y_NonFasting"] == 1.0).sum())
    flow["n_nonfasting_normoglycemic"] = int((out["Y_NonFasting"] == 0.0).sum())
    flow["n_nonfasting_binary"] = int(out["Y_NonFasting"].notna().sum())
    flow["t2d_prevalence_primary_pct"] = round(
        100.0 * flow["n_fasting_t2d"] / max(flow["n_fasting_primary_binary"], 1), 2
    )
    flow["whr_non_missing_in_primary"] = int(out.loc[out["Y_Primary"].notna(), "WHR"].notna().sum())
    flow["hscrp_non_missing_in_primary"] = int(out.loc[out["Y_Primary"].notna(), "hsCRP_log"].notna().sum())
    flow["ckd_cases_in_t2d"] = int(((out["Y_Primary"] == 1.0) & (out["CKD_History"] == 1.0)).sum())

    logger.info(
        f"{cycle_label} | Eligible={flow['n_eligible_adults']} | Primary N={flow['n_fasting_primary_binary']} "
        f"(T2D={flow['n_fasting_t2d']}, Undiag={flow['n_fasting_undiagnosed_t2d']}, Norm={flow['n_fasting_normoglycemic']}, "
        f"PreDM={flow['n_fasting_prediabetes_audit']}) | MedNaive N={flow['n_fasting_med_naive_binary']} "
        f"(T2D={flow['n_fasting_med_naive_t2d']}) | NonFasting N={flow['n_nonfasting_binary']}"
    )
    return out, flow


def get_regime_a_features() -> List[str]:
    """Exact harmonized 6-pillar non-glycemic Regime A predictor list (2 demographics + 44 pillar features = 46)."""
    feats: List[str] = list(DEMOGRAPHIC_FEATURES)
    for pillar_feats in PILLAR_ONTOLOGY.values():
        feats.extend(pillar_feats)
    return feats


def get_nonfasting_regime_a_features() -> List[str]:
    """Regime A subset excluding fasting-only lipids (TG, LDL, TG/HDL, AIP) for full-adult sensitivity."""
    fasting_only = {"LBXTR", "LBDLDL", "TG_HDL", "AIP"}
    return [f for f in get_regime_a_features() if f not in fasting_only]


def get_cycle_l_overlap_features() -> List[str]:
    """Overlapping non-glycemic features measured in Cycle L."""
    return list(CYCLE_L_OVERLAP_FEATURES)


def get_cycle_l_nonfasting_features() -> List[str]:
    fasting_only = {"LBXTR", "LBDLDL", "TG_HDL", "AIP"}
    return [f for f in CYCLE_L_OVERLAP_FEATURES if f not in fasting_only]


class SigmaAlgebraScaler:
    """Fold-fitted median imputer and IQR robust scaler with [-5, +5] winsorization.

    sigma(Psi_k) subseteq sigma(D_train,k).
    """

    def __init__(self, feature_names: List[str], clip_limit: float = 5.0):
        self.feature_names = list(feature_names)
        self.clip_limit = float(clip_limit)
        self.medians_: Optional[np.ndarray] = None
        self.centers_: Optional[np.ndarray] = None
        self.scales_: Optional[np.ndarray] = None
        self.train_index_sha256_: Optional[str] = None

    def fit(self, df_train: pd.DataFrame, index_ids: Optional[np.ndarray] = None) -> "SigmaAlgebraScaler":
        X = df_train[self.feature_names].to_numpy(dtype=np.float64, copy=True)
        p = X.shape[1]
        medians = np.zeros(p, dtype=np.float64)
        centers = np.zeros(p, dtype=np.float64)
        scales = np.ones(p, dtype=np.float64)

        for j in range(p):
            col = X[:, j]
            valid = col[np.isfinite(col)]
            if len(valid) == 0:
                medians[j] = 0.0
                centers[j] = 0.0
                scales[j] = 1.0
                continue
            med = float(np.median(valid))
            q25, q75 = np.percentile(valid, [25.0, 75.0])
            iqr_std = float((q75 - q25) / 1.34898)
            medians[j] = med
            if iqr_std > 1e-6:
                centers[j] = med
                scales[j] = iqr_std
            else:
                mean_v = float(np.mean(valid))
                std_v = float(np.std(valid, ddof=1)) if len(valid) > 1 else 1.0
                centers[j] = mean_v
                scales[j] = std_v if std_v > 1e-6 else 1.0

        self.medians_ = medians
        self.centers_ = centers
        self.scales_ = scales
        if index_ids is not None:
            self.train_index_sha256_ = hashlib.sha256(np.asarray(index_ids, dtype=np.int64).tobytes()).hexdigest()
        return self

    def transform(self, df_eval: pd.DataFrame) -> np.ndarray:
        if self.medians_ is None or self.centers_ is None or self.scales_ is None:
            raise RuntimeError("SigmaAlgebraScaler must be fitted before transform().")
        X = df_eval[self.feature_names].to_numpy(dtype=np.float64, copy=True)
        for j in range(X.shape[1]):
            bad = ~np.isfinite(X[:, j])
            if np.any(bad):
                X[bad, j] = self.medians_[j]
        Z = (X - self.centers_[None, :]) / self.scales_[None, :]
        return np.clip(Z, -self.clip_limit, self.clip_limit)


def _aggregate_flows(flows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    sum_keys = [
        "n_total_demo", "n_adults_ge20", "n_excluded_lt20", "n_excluded_pregnant",
        "n_excluded_probable_t1d", "n_eligible_adults", "n_fasting_complete_panel",
        "n_fasting_t2d", "n_fasting_undiagnosed_t2d", "n_fasting_normoglycemic",
        "n_fasting_primary_binary", "n_fasting_prediabetes_audit",
        "n_fasting_med_naive_binary", "n_fasting_med_naive_t2d",
        "n_nonfasting_t2d", "n_nonfasting_normoglycemic", "n_nonfasting_binary",
        "whr_non_missing_in_primary", "hscrp_non_missing_in_primary", "ckd_cases_in_t2d",
    ]
    agg: Dict[str, Any] = {"cycle_label": label}
    for k in sum_keys:
        agg[k] = int(sum(f[k] for f in flows))
    agg["t2d_prevalence_primary_pct"] = round(
        100.0 * agg["n_fasting_t2d"] / max(agg["n_fasting_primary_binary"], 1), 2
    )
    return agg


def run_stage1() -> Dict[str, Any]:
    logger = get_logger()
    logger.info("STAGE 1: MULTI-CYCLE NHANES (2011-2023) HARMONIZATION")
    ssot = load_ssot()

    drug_lookup = _load_rxq_drug_lookup()
    logger.info(f"Loaded RXQ_DRUG master lookup: {len(drug_lookup)} unique drug IDs classified.")

    cycle_dfs: Dict[str, pd.DataFrame] = {}
    cycle_flows: Dict[str, Dict[str, Any]] = {}
    for cyc in ["G", "H", "I", "P", "L"]:
        cdf, cflow = build_nhanes_cycle(cyc, drug_lookup)
        cycle_dfs[cyc] = cdf
        cycle_flows[cyc] = cflow

    # Pool Discovery = G + H + I (2011-2016) with CDC 6-year pooled weights (divide 2-yr weights by 3)
    df_disc_all = pd.concat([cycle_dfs["G"], cycle_dfs["H"], cycle_dfs["I"]], ignore_index=True)
    df_disc_all["WTMEC_ANALYTIC"] = df_disc_all["WTMEC_ANALYTIC"] / 3.0
    df_disc_all["WTSAF_ANALYTIC"] = df_disc_all["WTSAF_ANALYTIC"] / 3.0
    df_ext_p_all = cycle_dfs["P"].reset_index(drop=True)
    df_ext_l_all = cycle_dfs["L"].reset_index(drop=True)

    flow_disc = _aggregate_flows([cycle_flows["G"], cycle_flows["H"], cycle_flows["I"]], "NHANES_2011_2016_Pooled_GHI")
    flow_ext_p = cycle_flows["P"]
    flow_ext_l = cycle_flows["L"]

    # Gate G02: verify no SEQN overlap across loaded cycles (standalone _J excluded)
    all_seqn_concat = pd.concat([cycle_dfs[c]["SEQN"] for c in ["G", "H", "I", "P", "L"]], ignore_index=True)
    n_dup_seqn = int(all_seqn_concat.duplicated().sum())
    record_sanity_gate(
        ssot,
        "G02_ZERO_SEQN_OVERLAP",
        n_dup_seqn == 0 and "J" not in NHANES_CYCLE_SPECS,
        f"0 duplicate SEQN across all 5 non-overlapping cycles G/H/I/P/L (total eligible adults={len(all_seqn_concat):,}); standalone Cycle J excluded.",
        "Stage1_NHANES",
    )

    # Sanity Gate G03: Minimum multi-cycle sample counts
    record_sanity_gate(
        ssot,
        "G03_REAL_SAMPLE_COUNTS_VALID",
        (
            flow_disc["n_fasting_primary_binary"] >= 3500
            and flow_ext_p["n_fasting_primary_binary"] >= 1800
            and flow_ext_l["n_fasting_primary_binary"] >= 1500
        ),
        f"Discovery (G+H+I) primary N={flow_disc['n_fasting_primary_binary']:,} (T2D={flow_disc['n_fasting_t2d']:,}, Undiag={flow_disc['n_fasting_undiagnosed_t2d']:,}); "
        f"Primary External (P) N={flow_ext_p['n_fasting_primary_binary']:,} (T2D={flow_ext_p['n_fasting_t2d']:,}); "
        f"Post-Pandemic External (L) N={flow_ext_l['n_fasting_primary_binary']:,} (T2D={flow_ext_l['n_fasting_t2d']:,}).",
        "Stage1_NHANES",
    )

    # Gate G04: verify no glycemic, medication, complication, or mortality columns in Regime A predictors
    regime_a = get_regime_a_features()
    cycle_l_feats = get_cycle_l_overlap_features()
    leakage_hit_a = set(regime_a).intersection(set(FORBIDDEN_LEAKAGE_COLS))
    leakage_hit_l = set(cycle_l_feats).intersection(set(FORBIDDEN_LEAKAGE_COLS))
    record_sanity_gate(
        ssot,
        "G04_ZERO_LEAKAGE_FIREWALL",
        len(leakage_hit_a) == 0
        and len(leakage_hit_l) == 0
        and all(c in df_disc_all.columns and c in df_ext_p_all.columns for c in regime_a)
        and all(c in df_ext_l_all.columns for c in cycle_l_feats),
        f"Regime A has {len(regime_a)} features across 6 pillars (forbidden hits=0); "
        f"Cycle L strict overlap subset has {len(cycle_l_feats)} features (forbidden hits=0).",
        "Stage1_NHANES",
    )

    # Gate G05: verify cycle-specific unmeasured features remain NaN (WHR in P/L, hs-CRP in I/P/L, omitted Cycle L items)
    whr_ghi = int(df_disc_all["WHR"].notna().sum())
    whr_p = int(df_ext_p_all.loc[df_ext_p_all["Y_Primary"].notna(), "WHR"].notna().sum())
    whr_l = int(df_ext_l_all.loc[df_ext_l_all["Y_Primary"].notna(), "WHR"].notna().sum())
    l_omitted_nan = bool(
        df_ext_l_all["Family_History_T2D"].isna().all()
        and df_ext_l_all["Max_Lifetime_Wt_kg"].isna().all()
        and df_ext_l_all["Gestational_DM"].isna().all()
    )
    l_overlap_valid = all(df_ext_l_all.loc[df_ext_l_all["Y_Primary"].notna(), c].notna().sum() > 500 for c in cycle_l_feats)
    record_sanity_gate(
        ssot,
        "G05_ADAPTIVE_CASE_B_ZERO_MISSING_BY_DESIGN",
        whr_ghi == 0 and whr_p > 1500 and whr_l > 1200 and l_omitted_nan and l_overlap_valid,
        f"Adaptive Case B locked: WHR non-missing GHI={whr_ghi}, P={whr_p}, L={whr_l}; "
        f"Cycle L omitted cols strictly NaN (never imputed); all {len(cycle_l_feats)} Cycle-L overlap features verified measured.",
        "Stage1_NHANES",
    )

    # Extract analytical cohorts
    disc_primary = df_disc_all.loc[df_disc_all["Y_Primary"].notna()].reset_index(drop=True)
    ext_p_primary = df_ext_p_all.loc[df_ext_p_all["Y_Primary"].notna()].reset_index(drop=True)
    ext_l_primary = df_ext_l_all.loc[df_ext_l_all["Y_Primary"].notna()].reset_index(drop=True)

    disc_predm = df_disc_all.loc[df_disc_all["Glycemic_Status_Fasting"] == "Prediabetes"].reset_index(drop=True)
    ext_p_predm = df_ext_p_all.loc[df_ext_p_all["Glycemic_Status_Fasting"] == "Prediabetes"].reset_index(drop=True)
    ext_l_predm = df_ext_l_all.loc[df_ext_l_all["Glycemic_Status_Fasting"] == "Prediabetes"].reset_index(drop=True)

    disc_nf = df_disc_all.loc[df_disc_all["Y_NonFasting"].notna()].reset_index(drop=True)
    ext_p_nf = df_ext_p_all.loc[df_ext_p_all["Y_NonFasting"].notna()].reset_index(drop=True)
    ext_l_nf = df_ext_l_all.loc[df_ext_l_all["Y_NonFasting"].notna()].reset_index(drop=True)

    # Also save full eligible adult G+H+I cohort (including PreDM) for CDC Linked Mortality survival linkage
    disc_lmf_all = df_disc_all.loc[
        (df_disc_all["LMF_ELIGSTAT"] == 1.0) & df_disc_all["LMF_MORTSTAT"].notna() & (df_disc_all["LMF_PERMTH_EXM"] > 0)
    ].reset_index(drop=True)

    # Verify SigmaAlgebraScaler finite output on Discovery -> External P and Cycle L overlap
    sc_full = SigmaAlgebraScaler(regime_a).fit(disc_primary, disc_primary["SEQN"].to_numpy())
    Z_disc = sc_full.transform(disc_primary)
    Z_ext_p = sc_full.transform(ext_p_primary)
    sc_l = SigmaAlgebraScaler(cycle_l_feats).fit(disc_primary, disc_primary["SEQN"].to_numpy())
    Z_ext_l = sc_l.transform(ext_l_primary)
    finite_ok = bool(np.all(np.isfinite(Z_disc)) and np.all(np.isfinite(Z_ext_p)) and np.all(np.isfinite(Z_ext_l)))
    record_sanity_gate(
        ssot,
        "G06_ZERO_NAN_INF_POST_SCALING",
        finite_ok,
        f"Post-SigmaAlgebraScaler finite check: Discovery {Z_disc.shape}, External P {Z_ext_p.shape}, Post-Pandemic L {Z_ext_l.shape}, NaN/Inf=0.",
        "Stage1_NHANES",
    )

    # Missingness report across Discovery (G+H+I), External P, and External L
    miss_report: Dict[str, Dict[str, float]] = {}
    for col in regime_a + NUISANCE_CONFOUNDERS + ["WHR", "hsCRP_log"]:
        miss_report[col] = {
            "discovery_ghi_missing_pct": round(100.0 * float(disc_primary[col].isna().mean()), 2),
            "external_p_missing_pct": round(100.0 * float(ext_p_primary[col].isna().mean()), 2),
            "external_l_missing_pct": round(100.0 * float(ext_l_primary[col].isna().mean()), 2),
        }

    # Persist harmonized analytical parquet files (clean canonical names)
    disc_primary.to_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_primary.parquet", index=False)
    ext_p_primary.to_parquet(DATA_PROC_DIR / "nhanes_external_p_primary.parquet", index=False)
    ext_l_primary.to_parquet(DATA_PROC_DIR / "nhanes_external_l_primary.parquet", index=False)
    disc_predm.to_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_prediabetes.parquet", index=False)
    ext_p_predm.to_parquet(DATA_PROC_DIR / "nhanes_external_p_prediabetes.parquet", index=False)
    ext_l_predm.to_parquet(DATA_PROC_DIR / "nhanes_external_l_prediabetes.parquet", index=False)
    disc_nf.to_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_nonfasting.parquet", index=False)
    ext_p_nf.to_parquet(DATA_PROC_DIR / "nhanes_external_p_nonfasting.parquet", index=False)
    ext_l_nf.to_parquet(DATA_PROC_DIR / "nhanes_external_l_nonfasting.parquet", index=False)
    disc_lmf_all.to_parquet(DATA_PROC_DIR / "nhanes_discovery_ghi_linked_mortality.parquet", index=False)

    # Clean stale single-cycle parquet caches if present
    for old_pq in [
        "nhanes_2017_2018_primary.parquet", "nhanes_2015_2016_primary.parquet",
        "nhanes_2017_2018_prediabetes.parquet", "nhanes_2015_2016_prediabetes.parquet",
        "nhanes_2017_2018_nonfasting.parquet", "nhanes_2015_2016_nonfasting.parquet",
    ]:
        (DATA_PROC_DIR / old_pq).unlink(missing_ok=True)

    stage1_summary = {
        "adaptive_split_case": "Case_B",
        "adaptive_split_rationale": (
            "Cycle L (2021-2023) CDC schema probe confirmed omission of MCQ300C (family history), "
            "RHQ162/RHQ172 (GDM/macrosomia), WHD110/WHD140 (longitudinal weight history), and drug-level RXDDRGID. "
            "Per Zero Missing-by-Design Imputation rule: G+H+I (2011-2016) pooled as Discovery, "
            "P (2017-March 2020) locked as Primary Full-Feature Temporal External Validation (100% 6-pillar parity), "
            "and L (2021-2023) evaluated as Secondary Post-Pandemic Temporal External Validation strictly on its 39 physically measured overlapping features."
        ),
        "discovery_cycles": ["G (2011-2012)", "H (2013-2014)", "I (2015-2016)"],
        "primary_external_cycle": "P (2017-March 2020 Pre-Pandemic)",
        "secondary_external_cycle": "L (2021-2023 Post-Pandemic)",
        "excluded_overlapping_cycle": "J (2017-2018 standalone, contained inside P)",
        "cycle_flowcharts": cycle_flows,
        "discovery_flowchart": flow_disc,
        "external_p_flowchart": flow_ext_p,
        "external_l_flowchart": flow_ext_l,
        "linked_mortality_n_eligible_adults": int(len(disc_lmf_all)),
        "linked_mortality_n_deaths": int((disc_lmf_all["LMF_MORTSTAT"] == 1.0).sum()),
        "linked_mortality_n_dm_deaths": int(((disc_lmf_all["LMF_MORTSTAT"] == 1.0) & (disc_lmf_all["LMF_DIABETES_FLAG"] == 1.0)).sum()),
        "regime_a_features": regime_a,
        "nonfasting_features": get_nonfasting_regime_a_features(),
        "cycle_l_overlap_features": cycle_l_feats,
        "nuisance_confounders": NUISANCE_CONFOUNDERS,
        "pillar_ontology": PILLAR_ONTOLOGY,
        "missingness_pct": miss_report,
        "discovery_seqn_sha256": hashlib.sha256(disc_primary["SEQN"].to_numpy(dtype=np.int64).tobytes()).hexdigest(),
        "external_p_seqn_sha256": hashlib.sha256(ext_p_primary["SEQN"].to_numpy(dtype=np.int64).tobytes()).hexdigest(),
        "external_l_seqn_sha256": hashlib.sha256(ext_l_primary["SEQN"].to_numpy(dtype=np.int64).tobytes()).hexdigest(),
    }
    ssot["stages"]["stage1_nhanes"] = stage1_summary
    save_ssot(ssot)
    logger.info(
        f"Stage 1 Summary | Discovery G+H+I Primary N={flow_disc['n_fasting_primary_binary']:,} "
        f"| External P Primary N={flow_ext_p['n_fasting_primary_binary']:,} "
        f"| Post-Pandemic L Primary N={flow_ext_l['n_fasting_primary_binary']:,} "
        f"| Linked Mortality Adults={len(disc_lmf_all):,} (deaths={stage1_summary['linked_mortality_n_deaths']:,}, DM-flagged={stage1_summary['linked_mortality_n_dm_deaths']:,})"
    )
    logger.info("STAGE 1 COMPLETE")
    return stage1_summary


if __name__ == "__main__":
    run_stage1()
