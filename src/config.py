"""Global configuration, deterministic seeding, logging, six-pillar feature
ontology, predictor exclusion blocklist, and five-layer dataset registry.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Deterministic seeding (must be set before importing PyTorch)
GLOBAL_SEED: int = 2026
os.environ["PYTHONHASHSEED"] = str(GLOBAL_SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Repository-relative paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = ROOT_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR = ROOT_DIR / "logs"

CHECKSUMS_PATH = DATA_RAW_DIR / "checksums.json"
SSOT_PATH = RESULTS_DIR / "results.json"
FAILURE_REPORT_PATH = RESULTS_DIR / "failure_report.json"
LOG_FILE_PATH = LOGS_DIR / "execution_pipeline.log"

for _d in [DATA_RAW_DIR, DATA_PROC_DIR, RESULTS_DIR, TABLES_DIR, FIGURES_DIR, MODELS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# Pipeline telemetry logger
_PIPELINE_T0 = time.perf_counter()


def _ram_vram_telemetry() -> str:
    parts: List[str] = []
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        rss_gb = proc.memory_info().rss / (1024**3)
        vm = psutil.virtual_memory()
        parts.append(f"RAM={rss_gb:.2f}GB/{vm.total/(1024**3):.1f}GB({vm.percent:.0f}%)")
    except Exception:
        pass
    try:
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated(0) / (1024**2)
                resv = torch.cuda.memory_reserved(0) / (1024**2)
                parts.append(f"VRAM={alloc:.0f}/{resv:.0f}MB")
    except Exception:
        pass
    return " | ".join(parts) if parts else "telemetry=na"


class TelemetryFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        elapsed = time.perf_counter() - _PIPELINE_T0
        telem = _ram_vram_telemetry()
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        return f"[{ts} | +{elapsed:8.1f}s | {telem}] [{record.levelname:<7}] {record.getMessage()}"


def get_logger(name: str = "T2D_Pipeline") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = TelemetryFormatter()
        fh = logging.FileHandler(LOG_FILE_PATH, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
        logger.propagate = False
    return logger


def hard_fail(stage: str, reason: str, details: Optional[Dict[str, Any]] = None) -> None:
    """Write failure diagnostics to failure_report.json and abort execution."""
    logger = get_logger()
    report = {
        "status": "FATAL_ABORT",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "reason": reason,
        "details": details or {},
    }
    try:
        FAILURE_REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    except Exception as exc:
        logger.error(f"Could not write failure_report.json: {exc}")
    logger.critical(f"Abort in {stage}: {reason}")
    raise RuntimeError(f"Dataset acquisition or validation failed in [{stage}]: {reason}")


def lock_determinism_and_probe_cuda() -> Dict[str, Any]:
    """Configure deterministic RNG state for Python/NumPy/PyTorch and probe CUDA."""
    import random
    import numpy as np
    import torch

    random.seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    torch.manual_seed(GLOBAL_SEED)
    torch.cuda.manual_seed_all(GLOBAL_SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    logger = get_logger()
    info: Dict[str, Any] = {
        "global_seed": GLOBAL_SEED,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        probe = torch.ones((16, 16), device="cuda")
        probe_val = float((probe @ probe).sum().item())
        assert abs(probe_val - 4096.0) < 1e-4, f"CUDA probe numerical error: {probe_val}"
        del probe
        torch.cuda.empty_cache()
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "compute_capability": f"{props.major}.{props.minor}",
                "vram_total_gb": round(props.total_memory / (1024**3), 2),
                "cuda_runtime": torch.version.cuda,
                "cuda_probe_matmul_sum": probe_val,
            }
        )
        logger.info(
            f"CUDA PROBE PASSED | {info['gpu_name']} (sm_{props.major}{props.minor}, "
            f"{info['vram_total_gb']} GB VRAM, CUDA {info['cuda_runtime']}, probe={probe_val:.1f})"
        )
    else:
        logger.warning("CUDA not available; running on CPU.")
    return info


def clear_memory() -> None:
    """Release Python GC and CUDA cache memory between stages and folds."""
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ssot() -> Dict[str, Any]:
    if SSOT_PATH.exists():
        return json.loads(SSOT_PATH.read_text(encoding="utf-8"))
    return {
        "metadata": {
            "project": "T2D_5Layer_Unified_Pipeline",
            "global_seed": GLOBAL_SEED,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
        "sanity_gates": {},
        "stages": {},
    }


def save_ssot(data: Dict[str, Any]) -> None:
    data.setdefault("metadata", {})["updated_utc"] = datetime.now(timezone.utc).isoformat()
    tmp = SSOT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, SSOT_PATH)


def _json_default(obj: Any) -> Any:
    import numpy as np

    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def record_sanity_gate(
    ssot: Dict[str, Any], gate_id: str, passed: bool, detail: str, stage: str
) -> None:
    logger = get_logger()
    ssot.setdefault("sanity_gates", {})[gate_id] = {
        "stage": stage,
        "passed": bool(passed),
        "detail": detail,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    status = "PASS" if passed else "FAIL"
    logger.info(f"[SANITY GATE {gate_id}] {status} | {detail}")
    if not passed:
        save_ssot(ssot)
        hard_fail(stage, f"Sanity Gate {gate_id} FAILED: {detail}")


# Five-layer public dataset registry.
# Standalone 2017-2018 (*_J.xpt) files are excluded because P_* includes Cycle J participants.
NHANES_CYCLE_SPECS: Dict[str, Dict[str, Any]] = {
    "G": {
        "label": "NHANES_2011_2012",
        "year_dir": "2011",
        "legacy_dir": "2011-2012",
        "role": "Discovery_Pool",
        "bp_mod": "BPX",
        "modules": [
            "DEMO", "BMX", "BPX", "GLU", "GHB", "TRIGLY", "TCHOL", "HDL",
            "BIOPRO", "DR1TOT", "DIQ", "MCQ", "RHQ", "PAQ", "SMQ",
            "WHQ", "SLQ", "DPQ", "ALQ", "FSQ", "RXQ_RX", "KIQ_U",
        ],
    },
    "H": {
        "label": "NHANES_2013_2014",
        "year_dir": "2013",
        "legacy_dir": "2013-2014",
        "role": "Discovery_Pool",
        "bp_mod": "BPX",
        "modules": [
            "DEMO", "BMX", "BPX", "GLU", "GHB", "INS", "TRIGLY", "TCHOL", "HDL",
            "BIOPRO", "DR1TOT", "DIQ", "MCQ", "RHQ", "PAQ", "SMQ",
            "WHQ", "SLQ", "DPQ", "ALQ", "FSQ", "RXQ_RX", "KIQ_U",
        ],
    },
    "I": {
        "label": "NHANES_2015_2016",
        "year_dir": "2015",
        "legacy_dir": "2015-2016",
        "role": "Discovery_Pool",
        "bp_mod": "BPX",
        "modules": [
            "DEMO", "BMX", "BPX", "GLU", "GHB", "INS", "TRIGLY", "TCHOL", "HDL",
            "HSCRP", "BIOPRO", "DR1TOT", "DIQ", "MCQ", "RHQ", "PAQ", "SMQ",
            "WHQ", "SLQ", "DPQ", "ALQ", "FSQ", "RXQ_RX", "KIQ_U",
        ],
    },
    "P": {
        "label": "NHANES_2017_2020_PrePandemic",
        "year_dir": "2017",
        "legacy_dir": "2017-2018",
        "role": "Primary_Temporal_External",
        "bp_mod": "BPXO",
        "modules": [
            "DEMO", "BMX", "BPXO", "GLU", "GHB", "INS", "TRIGLY", "TCHOL", "HDL",
            "HSCRP", "BIOPRO", "DR1TOT", "DIQ", "MCQ", "RHQ", "PAQ", "SMQ",
            "WHQ", "SLQ", "DPQ", "ALQ", "FSQ", "RXQ_RX", "KIQ_U",
        ],
    },
    "L": {
        "label": "NHANES_2021_2023_PostPandemic",
        "year_dir": "2021",
        "legacy_dir": "2021-2023",
        "role": "Secondary_PostPandemic_External",
        "bp_mod": "BPXO",
        "modules": [
            "DEMO", "BMX", "BPXO", "GLU", "GHB", "INS", "TRIGLY", "TCHOL", "HDL",
            "HSCRP", "BIOPRO", "DR1TOT", "DIQ", "MCQ", "RHQ", "PAQ", "SMQ",
            "WHQ", "SLQ", "DPQ", "ALQ", "FSQ", "RXQ_RX", "KIQ_U",
        ],
    },
}


def nhanes_filename(cycle: str, mod: str) -> str:
    if cycle == "P":
        return f"P_{mod}.xpt"
    return f"{mod}_{cycle}.xpt"


def build_dataset_registry() -> List[Dict[str, Any]]:
    registry: List[Dict[str, Any]] = []

    # Layer 1 & 2: Multi-Cycle CDC NHANES (G, H, I Discovery -> P Primary External -> L Post-Pandemic External)
    for cyc, spec in NHANES_CYCLE_SPECS.items():
        layer = (
            "Layer1_NHANES_Discovery_GHI"
            if cyc in ("G", "H", "I")
            else ("Layer2A_NHANES_External_P" if cyc == "P" else "Layer2B_NHANES_PostPandemic_L")
        )
        for mod in spec["modules"]:
            fname = nhanes_filename(cyc, mod)
            urls = [f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{spec['year_dir']}/DataFiles/{fname}"]
            if cyc in ("G", "H", "I"):
                urls.append(f"https://wwwn.cdc.gov/Nchs/Nhanes/{spec['legacy_dir']}/{mod}_{cyc}.XPT")
            registry.append(
                {
                    "id": f"NHANES_{cyc}_{mod}",
                    "layer": layer,
                    "filename": fname,
                    "file_type": "xpt",
                    "urls": urls,
                }
            )

    # Master CDC Prescription Drug Classification Table (for Medication-Naive Audit ONLY)
    registry.append(
        {
            "id": "NHANES_MASTER_RXQ_DRUG",
            "layer": "Layer1_NHANES_Discovery_GHI",
            "filename": "RXQ_DRUG.xpt",
            "file_type": "xpt",
            "urls": ["https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1988/DataFiles/RXQ_DRUG.xpt"],
        }
    )

    # Layer 3: Multi-tissue transcriptomics (NCBI GEO)
    geo_entries = [
        ("GEO_GSE164416_SERIES", "GSE164416_series_matrix.txt.gz", "gz_text",
         ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164416/matrix/GSE164416_series_matrix.txt.gz"]),
        ("GEO_GSE164416_COUNTS", "GSE164416_raw_counts_GRCh38.p13_NCBI.tsv.gz", "gz_text",
         ["https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/GSE164nnn/GSE164416_raw_counts_GRCh38.p13_NCBI.tsv.gz"]),
        ("GEO_GSE159984_SERIES_GPL9115", "GSE159984-GPL9115_series_matrix.txt.gz", "gz_text",
         ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE159nnn/GSE159984/matrix/GSE159984-GPL9115_series_matrix.txt.gz"]),
        ("GEO_GSE159984_SERIES_GPL16791", "GSE159984-GPL16791_series_matrix.txt.gz", "gz_text",
         ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE159nnn/GSE159984/matrix/GSE159984-GPL16791_series_matrix.txt.gz"]),
        ("GEO_GSE159984_COUNTS", "GSE159984_raw_counts_GRCh38.p13_NCBI.tsv.gz", "gz_text",
         ["https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/GSE159nnn/GSE159984_raw_counts_GRCh38.p13_NCBI.tsv.gz"]),
        ("GEO_GRCH38_ANNOT", "Human.GRCh38.p13.annot.tsv.gz", "gz_text",
         ["https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/annot/Human.GRCh38.p13.annot.tsv.gz"]),
        ("GEO_GSE70353_SERIES", "GSE70353_series_matrix.txt.gz", "gz_text",
         ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70353/matrix/GSE70353_series_matrix.txt.gz"]),
        ("GEO_GPL13667_PLATFORM", "GPL13667_platform_table.soft.gz", "soft_platform_stream",
         ["https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13667/soft/GPL13667_family.soft.gz"]),
    ]
    for eid, fname, ftype, urls in geo_entries:
        registry.append({"id": eid, "layer": "Layer3_GEO_Transcriptomics", "filename": fname, "file_type": ftype, "urls": urls})

    # Layer 4: Causal genomics (NHGRI-EBI GWAS Catalog FTP)
    gwas_entries = [
        ("GWAS_OUTCOME_T2D", "GCST006867", "Type 2 Diabetes (Xue et al. 2018 / DIAGRAM, N=655,666)",
         "GCST006867_T2D_Xue2018.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST006001-GCST007000/GCST006867/Xue_et_al_T2D_META_Nat_Commun_2018.gz"),
        ("GWAS_EXP_WC", "GCST90014020", "Waist Circumference (Mbatchou 2021 UKB Harmonised, N=407,661)",
         "GCST90014020_WC_UKB.h.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST90014001-GCST90015000/GCST90014020/harmonised/34017140-GCST90014020-EFO_0004342.h.tsv.gz"),
        ("GWAS_EXP_WHR", "GCST008996", "Waist-to-Hip Ratio (Pulit 2019 GIANT+UKB, N=697,734)",
         "GCST008996_WHR_GIANT_UKB.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST008001-GCST009000/GCST008996/fat-distn.giant.ukbb.meta-analysis.whr.combined.tbl.gz"),
        ("GWAS_EXP_WHRADJBMI", "GCST008999", "BMI-Adjusted WHR (Pulit 2019 GIANT+UKB, N=694,649)",
         "GCST008999_WHRadjBMI_GIANT_UKB.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST008001-GCST009000/GCST008999/fat-distn.giant.ukbb.meta-analysis.whradjbmi.combined.tbl.gz"),
        ("GWAS_EXP_BMI", "GCST006900", "Body Mass Index (Yengo 2018 GIANT+UKB, N=681,275)",
         "GCST006900_BMI_Yengo2018.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST006001-GCST007000/GCST006900/Meta-analysis_Locke_et_al+UKBiobank_2018_UPDATED.txt.gz"),
        ("GWAS_EXP_TG", "GCST002216", "Triglycerides (Willer 2013 GLGC, N=188,577)",
         "GCST002216_TG_GLGC.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST002001-GCST003000/GCST002216/jointGwasMc_TG.txt.gz"),
        ("GWAS_EXP_HDL", "GCST002223", "HDL Cholesterol (Willer 2013 GLGC, N=188,577)",
         "GCST002223_HDL_GLGC.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST002001-GCST003000/GCST002223/jointGwasMc_HDL%20(1).txt.gz"),
        ("GWAS_EXP_LDL", "GCST002222", "LDL Cholesterol (Willer 2013 GLGC, N=188,577)",
         "GCST002222_LDL_GLGC.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST002001-GCST003000/GCST002222/jointGwasMc_LDL%20(1).txt.gz"),
        ("GWAS_EXP_SBP", "GCST006624", "Systolic Blood Pressure (Evangelou 2018 ICBP+UKB, N=757,601)",
         "GCST006624_SBP_ICBP.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST006001-GCST007000/GCST006624/Evangelou_30224653_SBP.txt.gz"),
        ("GWAS_EXP_DBP", "GCST006630", "Diastolic Blood Pressure (Evangelou 2018 ICBP+UKB, N=757,601)",
         "GCST006630_DBP_ICBP.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST006001-GCST007000/GCST006630/Evangelou_30224653_DBP.txt.gz"),
        ("GWAS_EXP_FI", "GCST90002238", "Fasting Insulin (Chen 2021 MAGIC EUR, N=151,013)",
         "GCST90002238_FI_MAGIC.tsv.gz",
         "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST90002001-GCST90003000/GCST90002238/GCST90002238_buildGRCh37.tsv.gz"),
    ]
    for eid, gwas_id, label, fname, url in gwas_entries:
        registry.append(
            {
                "id": eid,
                "gwas_id": gwas_id,
                "label": label,
                "layer": "Layer4_EBI_GWAS_Catalog_MR",
                "filename": fname,
                "file_type": "gz_text",
                "urls": [url],
            }
        )

    # Layer 5A: CDC NCHS NHANES Public-Use Linked Mortality Files (2011-2016 -> 2019 follow-up)
    for cyc, yr in [("G", "2011_2012"), ("H", "2013_2014"), ("I", "2015_2016")]:
        fname = f"NHANES_{yr}_MORT_2019_PUBLIC.dat"
        registry.append(
            {
                "id": f"CDC_LMF_{cyc}_{yr}",
                "label": f"CDC NCHS Public-Use Linked Mortality File NHANES {yr} (follow-up through Dec 2019)",
                "layer": "Layer5_Prospective_Survival",
                "filename": fname,
                "file_type": "cdc_lmf_dat",
                "urls": [
                    f"https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/{fname}"
                ],
            }
        )

    # Layer 5B: Cross-ancestry prospective incident T2D cohorts (CC0 published archives, MD5-verified).
    # NAGALA (doi:10.5061/dryad.8q0p192) carries curationStatus="Retracted" on Dryad due to
    # institutional participant-consent restrictions and is excluded.
    prospective_entries = [
        (
            "DRYAD_CHINESE_211K",
            "Chinese211k_dryad_ft8750v.xlsx",
            "xlsx",
            ["https://zenodo.org/api/records/4997196/files/RC%20Health%20Care%20Data-20180820.xlsx/content"],
            "Chinese 15-Site Multi-Center Prospective Cohort (Chen et al. 2018 BMJ Open, doi:10.5061/dryad.ft8750v, CC0 Published)",
            "b468cc3704b11ba1bd21532451fe2856",
        ),
        (
            "DRYAD_TLGS_IRAN_3981",
            "TLGS_dryad_2517b_3981.sav",
            "sav",
            ["https://zenodo.org/api/records/4938213/files/first%20data%20file_3981.sav/content"],
            "Tehran Lipid & Glucose Study Prospective Cohort (Derakhshan et al. 2016 BMJ Open, doi:10.5061/dryad.2517b, CC0 Published)",
            "21bd8bb6e544e727b8848b701f3c6d13",
        ),
    ]
    for eid, fname, ftype, urls, label, exp_md5 in prospective_entries:
        registry.append(
            {
                "id": eid,
                "label": label,
                "layer": "Layer5_Prospective_Survival",
                "filename": fname,
                "file_type": ftype,
                "urls": urls,
                "expected_md5": exp_md5,
            }
        )

    return registry


EXCLUDED_RETRACTED_DATASETS: List[Dict[str, str]] = [
    {
        "doi": "10.5061/dryad.8q0p192",
        "cohort": "NAGALA (Okamura et al., 2019, Int J Obes)",
        "dryad_curation_status": "Retracted",
        "reason": (
            "Officially retracted from Dryad at request of authors/institution to align with "
            "participant consent research-purpose limitations; excluded per strict research-ethics governance."
        ),
    }
]


# Six-pillar biological ontology for non-glycemic predictors
PILLAR_ONTOLOGY: Dict[str, List[str]] = {
    "P1_Central_Adiposity": [
        "BMXBMI", "BMXWAIST", "WHtR", "BRI",
    ],
    "P2_Lipids_Hepatic": [
        "LBXTR", "LBDHDD", "LBDLDL", "LBXTC", "TG_HDL", "Non_HDL", "AIP",
        "ALT", "AST", "AST_ALT", "GGT", "Uric_Acid",
    ],
    "P3_Familial_Obstetric": [
        "Family_History_T2D", "Gestational_DM", "Macrosomia_9lb",
    ],
    "P4_Nutrition_Lifestyle": [
        "SFA_PUFA", "MUFA_SFA", "PUFA_SFA", "Fiber_per_1000kcal",
        "PctE_Carb", "PctE_Fat", "Dietary_Sodium", "Physical_Activity_MET",
        "Current_Smoker", "Alcohol_Drinks_Wk", "Food_Insecurity",
    ],
    "P5_Hemodynamic_Renal": [
        "SBP", "DBP", "PP", "MAP", "Creatinine", "Albumin", "BUN",
    ],
    "P6_WeightTraj_Sleep_Psych": [
        "Max_Lifetime_Wt_kg", "Wt_10yr_Ago_kg", "Pct_Wt_Change_10yr",
        "Wt_Cycling_Ratio", "Sleep_Hours", "Sleep_Abnormal", "PHQ9_Score",
    ],
}

# Overlapping non-glycemic features physically measured in Cycle L (2021-2023)
CYCLE_L_OVERLAP_FEATURES: List[str] = [
    "Age", "Sex_Female",
    "BMXBMI", "BMXWAIST", "WHtR", "BRI",
    "LBXTR", "LBDHDD", "LBDLDL", "LBXTC", "TG_HDL", "Non_HDL", "AIP",
    "ALT", "AST", "AST_ALT", "GGT", "Uric_Acid",
    "SFA_PUFA", "MUFA_SFA", "PUFA_SFA", "Fiber_per_1000kcal",
    "PctE_Carb", "PctE_Fat", "Dietary_Sodium", "Physical_Activity_MET",
    "Current_Smoker", "Alcohol_Drinks_Wk", "Food_Insecurity",
    "SBP", "DBP", "PP", "MAP", "Creatinine", "Albumin", "BUN",
    "Sleep_Hours", "Sleep_Abnormal", "PHQ9_Score",
]

DEMOGRAPHIC_FEATURES: List[str] = ["Age", "Sex_Female"]
NUISANCE_CONFOUNDERS: List[str] = ["Education_Level", "PIR", "Race_Black", "Race_Hispanic", "Race_Asian", "Race_Other"]

# Variables excluded from Regime A predictors (glycemic, medication, diagnostic, mortality)
FORBIDDEN_LEAKAGE_COLS: List[str] = [
    "LBXGLU", "LBXGH", "LBXIN", "HOMA_IR", "HOMA_B", "TyG",
    "DIQ010", "DID040", "DIQ050", "DID060", "DIQ060U", "DIQ070", "DIQ160", "DIQ180",
    "HUQ010", "HUQ051", "RXQ033", "RXQ050", "RXDDRGID", "Any_Antidiabetic_Rx",
    "Any_Statin_Rx", "Any_Antihypertensive_Rx", "Cardiometabolic_Med_User",
    "KIQ022", "KIQ025", "CKD_History", "BP_Device_Oscillometric",
    "LMF_ELIGSTAT", "LMF_MORTSTAT", "LMF_UCOD_LEADING", "LMF_DIABETES_FLAG",
    "LMF_HYPERTEN_FLAG", "LMF_PERMTH_EXM", "Food_Insecure_Binary",
    "Undiagnosed_T2D", "Y_Primary", "Y_NonFasting", "Y_Undiagnosed",
]

OKABE_ITO = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
    "gray": "#666666",
}
