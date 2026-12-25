"""End-to-end orchestrator for the five-layer type 2 diabetes analysis pipeline.

Supports full execution (Stages 0-8, figures, tables, and SHA-256 manifest) as
well as modular reproduction modes (--figures-only, --tables-only, and
--verify-manifest) with deterministic seeding (seed=2026).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT_DIR / "results" / "artifact_sha256_manifest.tsv"
RAW_CHECKSUMS_PATH = ROOT_DIR / "data" / "raw" / "checksums.json"
LOCAL_ONLY_CATEGORIES = {"models"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256_manifests() -> int:
    """Verify results/artifact_sha256_manifest.tsv and data/raw/checksums.json."""
    if not MANIFEST_PATH.is_file():
        sys.stderr.write(f"[ERROR] Missing manifest: {MANIFEST_PATH.relative_to(ROOT_DIR)}\n")
        return 1

    lines = MANIFEST_PATH.read_text(encoding="utf-8").splitlines()
    entries: List[Tuple[str, str, int, str]] = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        rel, cat, size_s, digest = ln.split("\t")
        entries.append((rel, cat, int(size_s), digest))

    verified = 0
    mismatches: List[str] = []
    missing_tracked: List[str] = []
    skipped_local: List[str] = []
    cat_summary: Dict[str, int] = {}

    for rel, cat, exp_bytes, exp_sha in entries:
        p = ROOT_DIR / rel
        if not p.is_file():
            if cat in LOCAL_ONLY_CATEGORIES:
                skipped_local.append(rel)
            else:
                missing_tracked.append(rel)
            continue
        actual_bytes = p.stat().st_size
        actual_sha = _sha256_file(p)
        if actual_bytes != exp_bytes or actual_sha != exp_sha:
            mismatches.append(f"{rel} (bytes {actual_bytes}/{exp_bytes})")
        else:
            verified += 1
            cat_summary[cat] = cat_summary.get(cat, 0) + 1

    sys.stdout.write(
        f"Artifact manifest ({MANIFEST_PATH.relative_to(ROOT_DIR).as_posix()}): "
        f"{verified}/{verified + len(mismatches) + len(missing_tracked)} tracked/present PASS "
        f"(mismatches={len(mismatches)}, missing_tracked={len(missing_tracked)}, "
        f"optional_local_absent={len(skipped_local)})\n"
    )
    sys.stdout.write(f"  Verified by category: {dict(sorted(cat_summary.items()))}\n")
    for item in missing_tracked:
        sys.stderr.write(f"  [MISSING] {item}\n")
    for item in mismatches:
        sys.stderr.write(f"  [MISMATCH] {item}\n")

    raw_mismatches: List[str] = []
    raw_verified = 0
    raw_absent = 0
    if RAW_CHECKSUMS_PATH.is_file():
        cj = json.loads(RAW_CHECKSUMS_PATH.read_text(encoding="utf-8"))
        for fname, meta in cj.items():
            rp = ROOT_DIR / "data" / "raw" / fname
            if not rp.is_file():
                raw_absent += 1
                continue
            if rp.stat().st_size != int(meta["bytes"]) or _sha256_file(rp) != str(meta["sha256"]):
                raw_mismatches.append(fname)
            else:
                raw_verified += 1
        sys.stdout.write(
            f"Raw checksums ({RAW_CHECKSUMS_PATH.relative_to(ROOT_DIR).as_posix()}): "
            f"{raw_verified}/{raw_verified + len(raw_mismatches)} present raw files PASS "
            f"(mismatches={len(raw_mismatches)}, not_downloaded={raw_absent})\n"
        )
        for item in raw_mismatches:
            sys.stderr.write(f"  [RAW MISMATCH] data/raw/{item}\n")

    return 0 if (not mismatches and not missing_tracked and not raw_mismatches) else 1


def run_figures_only(only: Optional[List[str]] = None) -> int:
    """Regenerate manuscript figures (Fig1-Fig8, FigS1-FigS4) without modifying results.json."""
    from src.config import clear_memory, get_logger
    from src.figures import render_all_figures

    logger = get_logger()
    t0 = time.perf_counter()
    logger.info("Running --figures-only mode (results/results.json read-only)")
    render_all_figures(update_ssot=False, only=only)
    clear_memory()
    logger.info(f"Figure regeneration complete in {time.perf_counter() - t0:.1f}s")
    return 0


def run_tables_only() -> int:
    """Export all 13 manuscript tables, summary note, and SHA-256 manifest from results.json."""
    from src.config import clear_memory, get_logger
    from src.tables_and_ssot import build_all_tables_and_manifest

    logger = get_logger()
    t0 = time.perf_counter()
    logger.info("Running --tables-only mode")
    build_all_tables_and_manifest()
    clear_memory()
    logger.info(f"Table and manifest export complete in {time.perf_counter() - t0:.1f}s")
    return 0


def run_full_pipeline() -> int:
    """Execute the complete five-layer pipeline from Stage 0 through manifest export."""
    from src.config import (
        FAILURE_REPORT_PATH,
        clear_memory,
        get_logger,
        load_ssot,
        lock_determinism_and_probe_cuda,
    )
    from src.downloader import acquire_all_datasets
    from src.figures import render_all_figures
    from src.stage1_nhanes import run_stage1
    from src.stage2_stats_ortho import run_stage2
    from src.stage3_stability import run_stage3
    from src.stage4_binn_benchmark import run_stage4
    from src.stage5_clinical_utility import run_stage5
    from src.stage6_xai_subtyping import run_stage6
    from src.stage7_omics_mr import run_stage7
    from src.stage8_layer5_survival import run_stage8
    from src.tables_and_ssot import build_all_tables_and_manifest

    logger = get_logger()
    t0 = time.perf_counter()
    FAILURE_REPORT_PATH.unlink(missing_ok=True)
    logger.info("Starting five-layer T2D analysis pipeline")
    lock_determinism_and_probe_cuda()

    steps = [
        ("Stage 0: Data acquisition (142 files)", acquire_all_datasets),
        ("Stage 1: Multi-cycle NHANES harmonization (G+H+I / P / L)", run_stage1),
        ("Stage 2: Gram orthogonalization and frequentist-Bayesian inference", run_stage2),
        ("Stage 3: CUDA stability selection and 1-SE rule", run_stage3),
        ("Stage 4: Six-pillar BINN, nested/LOCO CV, sensitivity arms, and transfer", run_stage4),
        ("Stage 5: GPU bootstrap, survey-weighted evaluation, conformal triage, and shift", run_stage5),
        ("Stage 6: Tri-modal XAI, epistasis, and Regime B subtyping", run_stage6),
        ("Stage 7: Multi-tissue transcriptomics and Mendelian randomization", run_stage7),
        ("Stage 8: Multi-continent prospective survival validation", run_stage8),
        ("Figures: 12 figures (Fig1-Fig8, FigS1-FigS4; 1200 DPI PNG + vector PDF)", render_all_figures),
        ("Tables & Manifest: 13 tables, summary JSON/TSV, and SHA-256 manifest", build_all_tables_and_manifest),
    ]

    for label, fn in steps:
        ts = time.perf_counter()
        logger.info(f"Starting {label}")
        fn()
        clear_memory()
        logger.info(f"Finished {label} in {time.perf_counter() - ts:.1f}s")

    ssot = load_ssot()
    gates = ssot.get("sanity_gates", {})
    n_pass = sum(1 for g in gates.values() if g.get("passed"))
    logger.info(f"Pipeline complete in {time.perf_counter() - t0:.1f}s | checks passed: {n_pass}/{len(gates)}")
    return 0 if n_pass == len(gates) and len(gates) >= 42 else 1


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Five-layer Type 2 Diabetes multi-omics and cross-continent pipeline "
            "(full run, figure regeneration, table export, or SHA-256 manifest verification)."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate Fig1-Fig8 and FigS1-FigS4 (1200 DPI PNG + PDF) from saved results without editing results.json.",
    )
    mode.add_argument(
        "--tables-only",
        action="store_true",
        help="Re-export Table1-Table12, TableS1, EXECUTIVE_SUMMARY_NOTE.md, and artifact_sha256_manifest.tsv from results.json.",
    )
    mode.add_argument(
        "--verify-manifest",
        action="store_true",
        help="Verify SHA-256 digests and byte sizes in results/artifact_sha256_manifest.tsv and data/raw/checksums.json.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional figure tags (e.g., Fig1 Fig5 FigS1) used together with --figures-only.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.verify_manifest:
        return verify_sha256_manifests()
    if args.figures_only:
        return run_figures_only(only=args.only)
    if args.tables_only:
        return run_tables_only()
    return run_full_pipeline()


if __name__ == "__main__":
    sys.exit(main())
