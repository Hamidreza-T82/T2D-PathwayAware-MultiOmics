"""TLS-verified, checksum-validated raw dataset downloader across Layers 1-5.

Writes failure diagnostics to results/failure_report.json and aborts if any
file fails download or binary/archive integrity checks after retries.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

try:
    import certifi
    CA_BUNDLE = certifi.where()
except ImportError:
    CA_BUNDLE = True

from src.config import (
    CHECKSUMS_PATH,
    DATA_RAW_DIR,
    build_dataset_registry,
    get_logger,
    hard_fail,
    load_ssot,
    record_sanity_gate,
    save_ssot,
    sha256_file,
)

_CHECKSUM_LOCK = threading.Lock()
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) T2D-Research-Pipeline/1.0 (Academic Computational Biology)"
}


def verify_file_integrity(path: Path, file_type: str) -> Tuple[bool, str]:
    """Validate binary signatures and archive readability of a downloaded file."""
    if not path.exists():
        return False, "File does not exist"
    size = path.stat().st_size
    if size < 512:
        return False, f"File too small ({size} bytes)"

    if file_type == "xpt":
        with open(path, "rb") as f:
            header = f.read(80)
        if b"HEADER RECORD*******LIBRARY HEADER RECORD" not in header:
            preview = header[:60].decode("latin-1", errors="replace")
            return False, f"Invalid SAS XPT signature: {preview!r}"
        return True, f"Valid SAS XPT ({size:,} bytes)"

    if file_type == "xlsx":
        import zipfile

        with open(path, "rb") as f:
            magic = f.read(4)
        if magic != b"PK\x03\x04":
            return False, f"Invalid XLSX/ZIP magic bytes: {magic!r}"
        try:
            with zipfile.ZipFile(path, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    return False, f"Corrupt XLSX zip entry: {bad}"
                names = zf.namelist()
                if not any("xl/workbook.xml" in n for n in names):
                    return False, "Missing xl/workbook.xml inside XLSX archive"
        except Exception as exc:
            return False, f"XLSX archive integrity failure: {exc}"
        return True, f"Valid XLSX ({size:,} bytes, {len(names)} zip entries)"

    if file_type == "sav":
        with open(path, "rb") as f:
            magic = f.read(4)
        if magic not in (b"$FL2", b"$FL3"):
            return False, f"Invalid SPSS SAV magic bytes: {magic!r}"
        return True, f"Valid SPSS SAV ({size:,} bytes)"

    if file_type == "cdc_lmf_dat":
        with open(path, "rb") as f:
            head = f.read(512).decode("ascii", errors="replace")
        if "<html" in head.lower() or "<!doctype" in head.lower():
            return False, "Downloaded HTML error page instead of CDC LMF .dat"
        lines = [ln for ln in head.splitlines() if ln.strip()]
        if not lines or len(lines[0]) < 40:
            return False, f"Unexpected CDC LMF .dat format (first line len={len(lines[0]) if lines else 0})"
        return True, f"Valid CDC Linked Mortality fixed-width ASCII ({size:,} bytes)"

    if file_type in ("gz_text", "vcf_gz", "soft_platform_stream"):
        with open(path, "rb") as f:
            magic = f.read(2)
        if magic != b"\x1f\x8b":
            return False, f"Invalid gzip magic bytes: {magic!r}"
        # Full decompression stream check (memory-safe 4MB chunks)
        try:
            first_bytes = b""
            total_uncompressed = 0
            with gzip.open(path, "rb") as gz:
                first_bytes = gz.read(2048)
                total_uncompressed += len(first_bytes)
                while True:
                    chunk = gz.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    total_uncompressed += len(chunk)
        except Exception as exc:
            return False, f"Gzip stream corruption/truncation: {exc}"

        head_txt = first_bytes.decode("utf-8", errors="replace")
        if "<html" in head_txt.lower() or "<!doctype html" in head_txt.lower():
            return False, "Downloaded HTML error page instead of data file"
        if file_type == "vcf_gz" and "##fileformat=VCF" not in head_txt:
            return False, f"Missing VCF header in {path.name}: {head_txt[:120]!r}"
        if file_type == "soft_platform_stream" and "^PLATFORM" not in head_txt:
            return False, f"Missing SOFT platform header in {path.name}: {head_txt[:120]!r}"
        return True, f"Valid {file_type} ({size:,} bytes gz -> {total_uncompressed:,} bytes raw)"

    return False, f"Unknown file_type={file_type}"


def _load_checksums() -> Dict[str, Any]:
    if CHECKSUMS_PATH.exists():
        try:
            return json.loads(CHECKSUMS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_checksums(checksums: Dict[str, Any]) -> None:
    tmp = CHECKSUMS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(checksums, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, CHECKSUMS_PATH)


def download_single_entry(
    entry: Dict[str, Any], checksums: Dict[str, Any], max_retries: int = 8
) -> Dict[str, Any]:
    logger = get_logger()
    fname = entry["filename"]
    dest = DATA_RAW_DIR / fname
    ftype = entry["file_type"]

    # 1. Persistent cache verification against checksums.json
    with _CHECKSUM_LOCK:
        cached = checksums.get(fname)
    if dest.exists() and cached:
        actual_size = dest.stat().st_size
        if actual_size == cached.get("bytes"):
            actual_sha = sha256_file(dest)
            if actual_sha == cached.get("sha256"):
                ok, msg = verify_file_integrity(dest, ftype)
                if ok:
                    logger.info(f"[CACHE HIT] {fname:<46} | {msg} | sha256={actual_sha[:12]}...")
                    return {**cached, "status": "cached_verified", "filename": fname, "layer": entry["layer"], "id": entry["id"]}
                else:
                    logger.warning(f"[CACHE CORRUPT] {fname}: {msg}. Re-downloading.")

    # 2. Stream download to stable .part file with HTTP Range resume & exponential backoff
    errors: List[str] = []
    part_path = dest.with_name(fname + ".part")
    for url in entry["urls"]:
        part_path.unlink(missing_ok=True)
        for attempt in range(1, max_retries + 1):
            try:
                t0 = time.perf_counter()
                existing_bytes = part_path.stat().st_size if (part_path.exists() and ftype != "soft_platform_stream") else 0
                req_headers = dict(_HEADERS)
                if existing_bytes > 0:
                    req_headers["Range"] = f"bytes={existing_bytes}-"

                with requests.get(
                    url,
                    headers=req_headers,
                    stream=True,
                    timeout=(25, 45),
                    verify=CA_BUNDLE,
                    allow_redirects=True,
                ) as resp:
                    if resp.status_code == 416:
                        # Already at EOF
                        pass
                    elif resp.status_code not in (200, 206):
                        raise IOError(f"HTTP {resp.status_code} for {url}")
                    else:
                        ctype = resp.headers.get("Content-Type", "").lower()
                        if "text/html" in ctype and ftype in ("xpt", "vcf_gz"):
                            raise IOError(f"Unexpected Content-Type={ctype} for {url}")

                        if ftype == "soft_platform_stream":
                            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                            marker = b"!platform_table_end"
                            carry = b""
                            found_end = False
                            with gzip.open(part_path, "wb", compresslevel=6) as gz_out:
                                for chunk in resp.iter_content(chunk_size=262144):
                                    if not chunk:
                                        continue
                                    raw_piece = decomp.decompress(chunk)
                                    buf = carry + raw_piece
                                    pos = buf.find(marker)
                                    if pos != -1:
                                        end_nl = buf.find(b"\n", pos)
                                        cut = (end_nl + 1) if end_nl != -1 else (pos + len(marker))
                                        gz_out.write(buf[:cut])
                                        found_end = True
                                        break
                                    if len(buf) > 128:
                                        gz_out.write(buf[:-128])
                                        carry = buf[-128:]
                                    else:
                                        carry = buf
                            if not found_end:
                                raise IOError("Did not reach !platform_table_end in GPL family.soft.gz stream")
                        else:
                            is_partial = resp.status_code == 206 and existing_bytes > 0
                            mode = "ab" if is_partial else "wb"
                            if not is_partial:
                                existing_bytes = 0
                            expected_chunk_len = resp.headers.get("Content-Length")
                            content_encoding = resp.headers.get("Content-Encoding", "").strip().lower()
                            written = 0
                            with open(part_path, mode) as out:
                                for chunk in resp.iter_content(chunk_size=262144):
                                    if chunk:
                                        out.write(chunk)
                                        written += len(chunk)
                            if (
                                expected_chunk_len is not None
                                and int(expected_chunk_len) > 0
                                and not content_encoding
                                and written != int(expected_chunk_len)
                            ):
                                raise IOError(
                                    f"Incomplete chunked transfer (will Range-resume from {(existing_bytes + written)/1e6:.1f} MB): "
                                    f"got {written} of {expected_chunk_len} bytes"
                                )

                ok, msg = verify_file_integrity(part_path, ftype)
                if not ok:
                    # Only unlink corrupt file if integrity check fails after full length received
                    part_path.unlink(missing_ok=True)
                    raise IOError(f"Integrity verification failed: {msg}")

                exp_md5 = entry.get("expected_md5")
                if exp_md5:
                    h_md5 = hashlib.md5()
                    with open(part_path, "rb") as fm:
                        for chunk in iter(lambda: fm.read(4 * 1024 * 1024), b""):
                            h_md5.update(chunk)
                    got_md5 = h_md5.hexdigest().lower()
                    if got_md5 != exp_md5.lower():
                        part_path.unlink(missing_ok=True)
                        raise IOError(f"MD5 mismatch: got {got_md5}, expected {exp_md5}")
                    msg = f"{msg} | MD5={got_md5} MATCH"

                digest = sha256_file(part_path)
                os.replace(part_path, dest)
                dt = time.perf_counter() - t0
                meta = {
                    "id": entry["id"],
                    "layer": entry["layer"],
                    "filename": fname,
                    "source_url": url,
                    "bytes": dest.stat().st_size,
                    "sha256": digest,
                    "integrity": msg,
                    "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_sec": round(dt, 2),
                    "status": "downloaded_verified",
                }
                with _CHECKSUM_LOCK:
                    checksums[fname] = meta
                    _save_checksums(checksums)
                logger.info(
                    f"[VERIFIED]  {fname:<46} | {meta['bytes']/1e6:7.2f} MB in {dt:5.1f}s | sha256={digest[:12]}..."
                )
                return meta

            except Exception as exc:
                err = f"{url} [attempt {attempt}/{max_retries}]: {exc}"
                errors.append(err)
                logger.warning(f"[RETRY] {fname}: {err}")
                if attempt < max_retries:
                    time.sleep(min(2.0 ** attempt, 16.0))

    part_path.unlink(missing_ok=True)
    raise RuntimeError(f"All mirrors and retries exhausted for {fname}. Errors: {' ; '.join(errors)}")


def acquire_all_datasets(max_workers: int = 4) -> Dict[str, Any]:
    """Download, verify, and record SHA-256 checksums for all registered datasets."""
    logger = get_logger()
    registry = build_dataset_registry()
    checksums = _load_checksums()
    logger.info(f"Starting raw data acquisition ({len(registry)} files across 5 layers)")
    logger.info(f"TLS CA Bundle: {CA_BUNDLE}")

    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {pool.submit(download_single_entry, entry, checksums): entry for entry in registry}
        for fut in as_completed(fut_map):
            entry = fut_map[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                failures.append({"filename": entry["filename"], "layer": entry["layer"], "error": str(exc)})
                logger.error(f"[FAILED] {entry['filename']}: {exc}")

    if failures:
        hard_fail(
            "Stage0_Downloader",
            f"{len(failures)} of {len(registry)} raw datasets failed acquisition/verification.",
            {"failures": failures},
        )

    # Sort deterministically by registry order
    order = {e["filename"]: idx for idx, e in enumerate(registry)}
    results.sort(key=lambda r: order[r["filename"]])

    total_bytes = sum(r["bytes"] for r in results)
    by_layer: Dict[str, Dict[str, Any]] = {}
    for r in results:
        lyr = r["layer"]
        by_layer.setdefault(lyr, {"n_files": 0, "total_mb": 0.0})
        by_layer[lyr]["n_files"] += 1
        by_layer[lyr]["total_mb"] = round(by_layer[lyr]["total_mb"] + r["bytes"] / 1e6, 3)

    summary = {
        "n_datasets_verified": len(results),
        "total_mb": round(total_bytes / 1e6, 2),
        "by_layer": by_layer,
        "files": results,
    }

    ssot = load_ssot()
    ssot["stages"]["stage0_acquisition"] = summary
    record_sanity_gate(
        ssot,
        "G01_ALL_RAW_FILES_VERIFIED",
        len(results) == len(registry),
        f"All {len(results)}/{len(registry)} raw datasets verified ({summary['total_mb']:.2f} MB total) with SHA-256 checksums locked.",
        "Stage0_Downloader",
    )
    save_ssot(ssot)
    logger.info(f"Completed raw data acquisition: {len(results)} files ({summary['total_mb']:.2f} MB)")
    return summary


if __name__ == "__main__":
    acquire_all_datasets()
