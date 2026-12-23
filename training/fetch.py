"""Fetch and safely extract Market-1501 archive with provenance & integrity checks.

Supports three sources (Guide 01 §4 + Kaggle workflow):
1. Official Google Drive archive via gdown (default file ID 0B8-rUzbwVRk0c054eEozWG9COHM)
2. Local ZIP file (--local-zip) e.g. manually downloaded or mounted from Google Drive
3. Pre-mounted Kaggle dataset directory (--kaggle-dir using an official archive)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from training.dataset import inventory_directory, resolve_market_root

OFFICIAL_MARKET_GDRIVE_ID = "0B8-rUzbwVRk0c054eEozWG9COHM"
OFFICIAL_MARKET_GDRIVE_URL = (
    f"https://drive.google.com/file/d/{OFFICIAL_MARKET_GDRIVE_ID}/view?resourcekey=0-8nyl7K9_x37HlQm34MmrYQ&usp=sharing"
)
OFFICIAL_PROJECT_PAGE = "https://zheng-lab-anu.github.io/Project/project_reid.html"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_html_quota_page(path: Path) -> bool:
    """Detect if gdown wrote a Google Drive HTML quota/interstitial page instead of a ZIP."""
    with path.open("rb") as fh:
        head = fh.read(512).lstrip().lower()
    return (
        head.startswith(b"<!doctype html")
        or head.startswith(b"<html")
        or b"quota exceeded" in head
        or b"google drive" in head
    )


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Validate archive integrity and guard against path traversal before extracting."""
    if _detect_html_quota_page(zip_path):
        raise RuntimeError(
            "Downloaded file appears to be an HTML quota/warning page rather than a ZIP. "
            "Wait and retry, download manually in browser and pass --local-zip, "
            "or mount the official archive privately."
        )
    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(f"Archive is corrupt or not a valid ZIP: {zip_path}")

    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Corrupt ZIP member detected: {bad_member}")
        for info in zf.infolist():
            name = info.filename
            if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts:
                raise RuntimeError(f"Unsafe path in ZIP archive blocked: {name}")
            target = (dest_resolved / name).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise RuntimeError(f"ZIP path escapes destination directory: {name}")
        zf.extractall(dest_dir)


def _download_gdrive(file_id: str, out_zip: Path) -> None:
    try:
        import gdown  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("gdown is required to download from Google Drive.") from exc

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    if file_id == OFFICIAL_MARKET_GDRIVE_ID:
        url += "&resourcekey=0-8nyl7K9_x37HlQm34MmrYQ"
    result = gdown.download(url=url, output=str(out_zip), quiet=False)
    if result is None or not out_zip.exists() or out_zip.stat().st_size == 0:
        raise RuntimeError(
            f"gdown failed to fetch Google Drive file ID {file_id}. "
            "Download manually and pass --local-zip, or mount the official archive privately."
        )


def _record_provenance(
    market_root: Path,
    *,
    source_type: str,
    source_ref: str,
    archive_path: Path | None,
    provenance_out: Path,
) -> dict[str, object]:
    train_recs, train_unexp, _, train_dups = inventory_directory(
        market_root / "bounding_box_train", compute_sha256=False
    )
    train_pids = {r.pid for r in train_recs if r.pid > 0}
    record: dict[str, object] = {
        "dataset": "Market-1501",
        "license_note": "Research-only. Do NOT commit images, screenshots, or contact sheets.",
        "official_project_page": OFFICIAL_PROJECT_PAGE,
        "source_type": source_type,
        "source_ref": source_ref,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_bytes": archive_path.stat().st_size if archive_path else None,
        "archive_sha256": _sha256(archive_path) if archive_path else None,
        "market_root": market_root.name,
        "train_valid_images": len(train_recs),
        "train_positive_pids": len(train_pids),
        "train_unexpected_files": len(train_unexp),
        "train_duplicate_groups_note": (
            "Full SHA-256 duplicate audit runs in training.split."
            if not train_dups
            else len(train_dups)
        ),
        "query_and_test_inspected": False,
    }
    provenance_out.parent.mkdir(parents=True, exist_ok=True)
    provenance_out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch & verify Market-1501 dataset.")
    parser.add_argument("--root", default="private/market", help="Target directory.")
    parser.add_argument(
        "--gdrive-id",
        default=OFFICIAL_MARKET_GDRIVE_ID,
        help="Google Drive file ID (default: official Market-1501-v15.09.15.zip).",
    )
    parser.add_argument("--local-zip", default=None, help="Path to an existing local ZIP.")
    parser.add_argument(
        "--kaggle-dir",
        default=None,
        help="Path to a pre-mounted Market-1501 directory (e.g. /kaggle/input/market-1501).",
    )
    parser.add_argument(
        "--provenance-out",
        default="reports/data_provenance.json",
        help="Where to write dataset provenance JSON.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download/re-extract.")
    args = parser.parse_args(argv)

    dest = Path(args.root)
    prov_out = Path(args.provenance_out)

    # 1. Explicit Kaggle / pre-mounted directory.
    if args.kaggle_dir:
        found = resolve_market_root(args.kaggle_dir)
        print(f"Using pre-mounted Market-1501 directory: {found}")
        prov = _record_provenance(
            found,
            source_type="kaggle_or_premounted_dir",
            source_ref=str(args.kaggle_dir),
            archive_path=None,
            provenance_out=prov_out,
        )
        print(json.dumps(prov, indent=2))
        return 0

    # 2. Already extracted at --root.
    if not args.force and dest.exists():
        try:
            found = resolve_market_root(dest)
            print(f"Market-1501 already present at: {found}")
            prov = _record_provenance(
                found,
                source_type="existing_local_dir",
                source_ref=str(dest),
                archive_path=None,
                provenance_out=prov_out,
            )
            print(json.dumps(prov, indent=2))
            return 0
        except FileNotFoundError:
            pass

    # 3. Local ZIP or Google Drive download.
    if args.local_zip:
        zip_path = Path(args.local_zip)
        if not zip_path.is_file():
            raise FileNotFoundError(f"Local ZIP not found: {zip_path}")
        source_type = "local_zip"
        source_ref = str(zip_path.name)
    else:
        zip_path = dest.parent / "Market-1501-v15.09.15.zip"
        if args.force or not zip_path.exists():
            print(f"Downloading Market-1501 from Google Drive ID {args.gdrive_id}...")
            _download_gdrive(args.gdrive_id, zip_path)
        source_type = "google_drive_gdown"
        source_ref = (
            OFFICIAL_MARKET_GDRIVE_URL
            if args.gdrive_id == OFFICIAL_MARKET_GDRIVE_ID
            else f"gdrive:{args.gdrive_id}"
        )

    if args.force and dest.exists():
        shutil.rmtree(dest)
    print(f"Validating and extracting {zip_path.name} -> {dest} ...")
    safe_extract_zip(zip_path, dest)
    found = resolve_market_root(dest)
    prov = _record_provenance(
        found,
        source_type=source_type,
        source_ref=source_ref,
        archive_path=zip_path,
        provenance_out=prov_out,
    )
    print(json.dumps(prov, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
