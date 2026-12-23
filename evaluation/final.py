"""Sealed final evaluator requiring release/frozen.json and checksum verification.

Guide 01 §4.5 & §6:
- Verify SHA-256 of ONNX models, splits manifest, and preprocess spec before opening test data.
- Verify official query (3,368) and bounding_box_test (750 positive PIDs) counts.
- Verify PID disjointness between training (751) and official test (750); stop on mismatch.
- Run standard image-level Market-1501 retrieval (full gallery, ignore -1, keep 0000).
- Run official open-set identification (seed 44, hide 250/750, k=3 primary, k=1/5 sensitivity,
  and matched-size test matching calibration gallery size per camera) + 1,000-rep bootstrap CIs.
- Never tune thresholds here!
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from core.preprocess import preprocess_hash
from evaluation.market import evaluate_market_retrieval, extract_embeddings_onnx
from evaluation.openset import (
    bootstrap_outcomes,
    build_official_open_episode,
    compute_outcomes,
    score_episode,
)
from training.dataset import inventory_directory, resolve_market_root
from training.split import EXPECTED_TRAIN_POSITIVE_PIDS, verify_splits

EXPECTED_OFFICIAL_QUERIES = 3368
EXPECTED_OFFICIAL_TEST_PIDS = 750


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_manifest(
    manifest_path: Path,
    splits_dir: Path,
) -> dict[str, Any]:
    """Validate frozen manifest checksums, preprocessing hash, and split digest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen manifest not found: {manifest_path}. Run evaluation.calibrate first."
        )
    frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
    current_prep_hash = preprocess_hash()
    if frozen["preprocess_hash"] != current_prep_hash:
        raise RuntimeError(
            f"Preprocess hash mismatch! Manifest={frozen['preprocess_hash']}, "
            f"current={current_prep_hash}."
        )

    split_manifest = verify_splits(splits_dir, expected_digest=frozen["splits_manifest_digest"])
    if frozen["splits_calibration_sha256"] != split_manifest["file_sha256"]["calibration.txt"]:
        raise RuntimeError("Frozen calibration list mismatch.")

    release_dir = manifest_path.parent
    for name, entry in frozen["models"].items():
        onnx_path = release_dir / entry["onnx_file"]
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model missing for '{name}': {onnx_path}")
        actual = _sha256_file(onnx_path)
        if actual != entry["onnx_sha256"]:
            raise RuntimeError(
                f"Checksum mismatch for {onnx_path}: expected {entry['onnx_sha256']}, got {actual}."
            )
    return frozen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run sealed final evaluation from frozen manifest.")
    parser.add_argument("--manifest", default="release/frozen.json")
    parser.add_argument("--root", default="private/market")
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--cache-dir", default="private/cache")
    parser.add_argument("--open-seed", type=int, default=44)
    parser.add_argument("--hide-count", type=int, default=250)
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    splits_dir = Path(args.splits)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    frozen = verify_frozen_manifest(manifest_path, splits_dir)
    data_root = resolve_market_root(args.root)

    # Audit official test split counts and disjointness vs training PIDs.
    train_recs, _, _, _ = inventory_directory(
        data_root / "bounding_box_train", compute_sha256=False
    )
    query_recs, q_unexp, _, _ = inventory_directory(
        data_root / "query", compute_sha256=False
    )
    test_recs, t_unexp, _, _ = inventory_directory(
        data_root / "bounding_box_test", compute_sha256=False
    )

    train_pids = {r.pid for r in train_recs if r.pid > 0}
    test_pos_pids = {r.pid for r in test_recs if r.pid > 0}
    query_pos_pids = {r.pid for r in query_recs if r.pid > 0}
    overlap = train_pids & (test_pos_pids | query_pos_pids)

    if overlap:
        raise RuntimeError(f"LEAKAGE DETECTED: {len(overlap)} PIDs overlap train and test!")
    if len(train_pids) != EXPECTED_TRAIN_POSITIVE_PIDS:
        raise RuntimeError("Unexpected number of positive training identities.")
    if query_pos_pids != test_pos_pids or any(r.pid <= 0 for r in query_recs):
        raise RuntimeError("Official queries must cover exactly the positive test identities.")
    if len(query_recs) != EXPECTED_OFFICIAL_QUERIES:
        raise RuntimeError(
            f"Expected {EXPECTED_OFFICIAL_QUERIES} official query images, "
            f"found {len(query_recs)}. Stop and inspect provenance!"
        )
    if len(test_pos_pids) != EXPECTED_OFFICIAL_TEST_PIDS:
        raise RuntimeError(
            f"Expected {EXPECTED_OFFICIAL_TEST_PIDS} positive test identities, "
            f"found {len(test_pos_pids)}. Stop and inspect provenance!"
        )

    # Build identical episodes across BOTH models.
    cal_sizes = frozen["calibration_gallery_sizes_by_cam"]
    ep_k3 = build_official_open_episode(
        query_recs, test_recs, views_per_target=3, seed=args.open_seed, hide_count=args.hide_count
    )
    ep_k1 = build_official_open_episode(
        query_recs, test_recs, views_per_target=1, seed=args.open_seed, hide_count=args.hide_count
    )
    ep_k5 = build_official_open_episode(
        query_recs, test_recs, views_per_target=5, seed=args.open_seed, hide_count=args.hide_count
    )
    ep_matched = build_official_open_episode(
        query_recs,
        test_recs,
        views_per_target=3,
        seed=args.open_seed,
        hide_count=args.hide_count,
        matched_size_per_cam=cal_sizes,
    )

    release_dir = manifest_path.parent
    model_results: dict[str, Any] = {}

    for name, entry in frozen["models"].items():
        onnx_path = release_dir / entry["onnx_file"]
        tau = float(entry["distance_limit"])
        print(f"Evaluating '{name}' ({onnx_path.name}, tau={tau:.6f}) on official test...")

        q_emb = extract_embeddings_onnx(onnx_path, query_recs, cache_dir=args.cache_dir)
        g_emb = extract_embeddings_onnx(onnx_path, test_recs, cache_dir=args.cache_dir)

        standard = evaluate_market_retrieval(
            query_embeddings=q_emb,
            query_pids=[r.pid for r in query_recs],
            query_cams=[r.camera for r in query_recs],
            query_filenames=[r.filename for r in query_recs],
            gallery_embeddings=g_emb,
            gallery_pids=[r.pid for r in test_recs],
            gallery_cams=[r.camera for r in test_recs],
            gallery_filenames=[r.filename for r in test_recs],
            block_size=64,
        )

        # Build filename->embedding lookup for positive test & query images.
        emb_map: dict[str, Any] = {}
        for i, rec in enumerate(query_recs):
            emb_map[rec.filename] = q_emb[i]
        for i, rec in enumerate(test_recs):
            emb_map[rec.filename] = g_emb[i]

        scored_k3 = score_episode(ep_k3, emb_map)
        open_k3 = compute_outcomes(scored_k3, tau)
        open_k3_ci = bootstrap_outcomes(scored_k3, tau, n_bootstrap=1000, seed=args.open_seed)

        open_k1 = compute_outcomes(score_episode(ep_k1, emb_map), tau)
        open_k5 = compute_outcomes(score_episode(ep_k5, emb_map), tau)

        scored_matched = score_episode(ep_matched, emb_map)
        open_matched = compute_outcomes(scored_matched, tau)
        open_matched_ci = bootstrap_outcomes(
            scored_matched, tau, n_bootstrap=1000, seed=args.open_seed
        )

        model_results[name] = {
            "model_version": entry["model_version"],
            "onnx_sha256": entry["onnx_sha256"],
            "distance_limit": tau,
            "budget_fallback_reject_all": entry["budget_fallback_reject_all"],
            "standard_full_gallery_retrieval": standard,
            "open_set_primary_k3": {**open_k3, "bootstrap_95": open_k3_ci},
            "open_set_matched_size_k3": {**open_matched, "bootstrap_95": open_matched_ci},
            "open_set_sensitivity_fixed_tau": {
                "k1": open_k1,
                "k5": open_k5,
            },
        }
        print(
            f"[{name}] Rank-1={standard['rank1']*100:.2f}% mAP={standard['mAP']*100:.2f}% | "
            f"Open(k=3) stranger_acc={open_k3['strangers_accepted_rate']*100:.2f}% "
            f"({open_k3['strangers_accepted_count']}/{open_k3['strangers_total']}) "
            f"known_rej={open_k3['known_rejected_rate']*100:.2f}% "
            f"({open_k3['known_rejected_count']}/{open_k3['known_total']}) "
            f"misid={open_k3['known_misidentified_rate']*100:.2f}% "
            f"({open_k3['known_misidentified_count']}/{open_k3['known_total']})"
        )

    final_report = {
        "frozen_manifest_sha256": _sha256_file(manifest_path),
        "preprocess_hash": frozen["preprocess_hash"],
        "splits_manifest_digest": frozen["splits_manifest_digest"],
        "official_counts": {
            "train_positive_pids": len(train_pids),
            "query_images": len(query_recs),
            "query_unexpected_files": len(q_unexp),
            "test_gallery_images": len(test_recs),
            "test_positive_pids": len(test_pos_pids),
            "test_unexpected_files": len(t_unexp),
            "train_test_pid_overlap": len(overlap),
        },
        "episodes_audit": {
            "primary_k3": ep_k3.audit,
            "k1": ep_k1.audit,
            "k5": ep_k5.audit,
            "matched_size_k3": ep_matched.audit,
        },
        "models": model_results,
    }
    out_json = reports_dir / "final_results.json"
    out_json.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote final report: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
