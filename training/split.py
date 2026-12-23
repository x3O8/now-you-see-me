"""Deterministic identity partitioning of Market-1501 bounding_box_train only.

Guide 01 §4.3:
- Sort the 751 positive training IDs
- Permute with numpy.random.default_rng(42)
- Assign 551 fit, 80 selection, 120 calibration (validation = selection U calibration)
- Commit fit.txt, selection.txt, calibration.txt, validation.txt, and manifest.json
- Assert disjointness and exact union
- Audit duplicate SHA-256 content across partitions
- NEVER inspect query or bounding_box_test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from training.dataset import inventory_directory, resolve_market_root

EXPECTED_TRAIN_POSITIVE_PIDS = 751
FIT_COUNT = 551
SELECTION_COUNT = 80
CALIBRATION_COUNT = 120


def _write_id_list(path: Path, pids: list[int]) -> str:
    content = "".join(f"{pid}\n" for pid in pids)
    path.write_bytes(content.encode("utf-8"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _manifest_digest(file_hashes: dict[str, str]) -> str:
    canonical = json.dumps(file_hashes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_splits(splits_dir: str | Path, *, expected_digest: str | None = None) -> dict:
    """Check the actual CV-3 lists, their audit and the digest bound to a prior stage."""
    root = Path(splits_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if expected_digest is not None and manifest["manifest_digest"] != expected_digest:
        raise RuntimeError("Splits manifest digest mismatch with the frozen release.")
    counts = {"fit": FIT_COUNT, "selection": SELECTION_COUNT,
              "calibration": CALIBRATION_COUNT, "validation": SELECTION_COUNT + CALIBRATION_COUNT}
    hashes = {}
    groups = {}
    for name, size in counts.items():
        path = root / f"{name}.txt"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        ids = load_pid_list(path)
        if len(ids) != size or len(set(ids)) != size or min(ids) <= 0:
            raise RuntimeError(f"Expected {size} distinct positive IDs in {path.name}.")
        groups[name] = set(ids)
    if hashes != manifest["file_sha256"] or _manifest_digest(hashes) != manifest["manifest_digest"]:
        raise RuntimeError("Splits manifest digest mismatch with PID files.")
    if (groups["validation"] != groups["selection"] | groups["calibration"]
            or groups["fit"] & groups["validation"]):
        raise RuntimeError("Overlapping partitions or invalid validation union.")
    if manifest["cross_partition_duplicate_hashes_count"]:
        raise RuntimeError("Duplicate image content across partitions. Inspect the split audit.")
    return manifest


def create_splits(
    market_root: str | Path,
    out_dir: str | Path,
    *,
    seed: int = 42,
    fit_count: int = FIT_COUNT,
    selection_count: int = SELECTION_COUNT,
    calibration_count: int = CALIBRATION_COUNT,
    verify_images: bool = False,
    strict_expected_count: bool = True,
) -> dict[str, object]:
    """Partition positive training PIDs into disjoint fit/selection/calibration lists."""
    resolved = resolve_market_root(market_root)
    train_dir = resolved / "bounding_box_train"
    records, unexpected, corrupt, duplicates = inventory_directory(
        train_dir, compute_sha256=True, verify_images=verify_images
    )

    pos_records = [r for r in records if r.pid > 0]
    neg_records = [r for r in records if r.pid <= 0]
    sorted_pids = sorted({r.pid for r in pos_records})

    total_requested = fit_count + selection_count + calibration_count
    if strict_expected_count and len(sorted_pids) != EXPECTED_TRAIN_POSITIVE_PIDS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_POSITIVE_PIDS} positive training PIDs, "
            f"found {len(sorted_pids)}. Inspect dataset provenance."
        )
    if len(sorted_pids) != total_requested:
        raise ValueError(
            f"Partition counts ({fit_count}+{selection_count}+{calibration_count}="
            f"{total_requested}) do not match observed positive PIDs ({len(sorted_pids)})."
        )

    rng = np.random.default_rng(seed)
    permuted = rng.permutation(np.array(sorted_pids, dtype=np.int64)).tolist()

    fit_pids = sorted(int(x) for x in permuted[:fit_count])
    selection_pids = sorted(
        int(x) for x in permuted[fit_count : fit_count + selection_count]
    )
    calibration_pids = sorted(
        int(x) for x in permuted[fit_count + selection_count :]
    )
    validation_pids = sorted(set(selection_pids) | set(calibration_pids))

    # Strict disjointness and exact union checks.
    fit_set, sel_set, cal_set = set(fit_pids), set(selection_pids), set(calibration_pids)
    assert fit_set.isdisjoint(sel_set), "fit and selection PIDs overlap!"
    assert fit_set.isdisjoint(cal_set), "fit and calibration PIDs overlap!"
    assert sel_set.isdisjoint(cal_set), "selection and calibration PIDs overlap!"
    assert (fit_set | sel_set | cal_set) == set(sorted_pids), "Union mismatch!"

    pid_to_part: dict[int, str] = {}
    for p in fit_pids:
        pid_to_part[p] = "fit"
    for p in selection_pids:
        pid_to_part[p] = "selection"
    for p in calibration_pids:
        pid_to_part[p] = "calibration"

    # Images per camera per partition.
    cam_counts: dict[str, dict[str, int]] = {
        "fit": {},
        "selection": {},
        "calibration": {},
    }
    img_counts: Counter[str] = Counter()
    part_cam_counter: dict[str, Counter[int]] = {
        "fit": Counter(),
        "selection": Counter(),
        "calibration": Counter(),
    }
    for rec in pos_records:
        part = pid_to_part[rec.pid]
        img_counts[part] += 1
        part_cam_counter[part][rec.camera] += 1
    for part in ("fit", "selection", "calibration"):
        cam_counts[part] = {
            f"c{cam}": int(part_cam_counter[part].get(cam, 0)) for cam in range(1, 7)
        }

    # Check duplicate SHA-256 content across partitions (potential leakage!).
    sha_to_parts: dict[str, set[str]] = defaultdict(set)
    for rec in pos_records:
        if rec.sha256:
            sha_to_parts[rec.sha256].add(pid_to_part[rec.pid])
    cross_partition_dup_hashes = sorted(
        h for h, parts in sha_to_parts.items() if len(parts) > 1
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    file_hashes = {
        "fit.txt": _write_id_list(out / "fit.txt", fit_pids),
        "selection.txt": _write_id_list(out / "selection.txt", selection_pids),
        "calibration.txt": _write_id_list(out / "calibration.txt", calibration_pids),
        "validation.txt": _write_id_list(out / "validation.txt", validation_pids),
    }

    manifest_digest = _manifest_digest(file_hashes)

    manifest: dict[str, object] = {
        "seed": seed,
        "rng": "numpy.random.default_rng",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "total_train_valid_files": len(records),
        "non_positive_train_files_excluded": len(neg_records),
        "positive_pids_total": len(sorted_pids),
        "partition_pid_counts": {
            "fit": len(fit_pids),
            "selection": len(selection_pids),
            "calibration": len(calibration_pids),
            "validation": len(validation_pids),
        },
        "partition_image_counts": {
            "fit": int(img_counts["fit"]),
            "selection": int(img_counts["selection"]),
            "calibration": int(img_counts["calibration"]),
        },
        "images_per_camera": cam_counts,
        "unexpected_files": unexpected,
        "corrupt_files": corrupt,
        "duplicate_content_groups_count": len(duplicates),
        "cross_partition_duplicate_hashes_count": len(cross_partition_dup_hashes),
        "cross_partition_duplicate_examples": {
            h: duplicates[h] for h in cross_partition_dup_hashes[:10]
        },
        "file_sha256": file_hashes,
        "manifest_digest": manifest_digest,
        "query_and_test_accessed": False,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_pid_list(path: str | Path) -> list[int]:
    """Read newline-separated integer PID list."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [int(line.strip()) for line in lines if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create disjoint Market-1501 PID splits.")
    parser.add_argument("--root", default="private/market", help="Market-1501 root.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="splits", help="Output splits directory.")
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Fully decode every training image to flag corrupt files.",
    )
    args = parser.parse_args(argv)

    manifest = create_splits(
        args.root,
        args.out,
        seed=args.seed,
        verify_images=args.verify_images,
        strict_expected_count=True,
    )
    print(
        json.dumps(
            {
                "manifest_digest": manifest["manifest_digest"],
                "partition_pid_counts": manifest["partition_pid_counts"],
                "partition_image_counts": manifest["partition_image_counts"],
                "cross_partition_duplicate_hashes_count": manifest[
                    "cross_partition_duplicate_hashes_count"
                ],
                "unexpected_files": len(manifest["unexpected_files"]),  # type: ignore[arg-type]
                "corrupt_files": len(manifest["corrupt_files"]),  # type: ignore[arg-type]
            },
            indent=2,
        )
    )
    verify_splits(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
