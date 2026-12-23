"""Calibrate open-set distance limits independently per exported ONNX encoder.

Guide 01 §6.C:
- Use only the 120 calibration IDs (seed 43, primary k=3 views per target).
- Sweep all unique nearest distances plus a reject-all sentinel below zero.
- Among thresholds with empirical stranger acceptance <= budget (primary 5%),
  maximize correct known identification and break ties by smaller threshold.
- Also report validation points at 1% and 10% budgets, full curve JSON + CSV,
  and sensitivity across k=1, 3, 5 views with the k=3 threshold held fixed.
- Write release/frozen.json binding graph hashes, preprocess hash, split hash, and tau.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from core.preprocess import PREPROCESS_SPEC, preprocess_hash
from evaluation.market import extract_embeddings_onnx
from evaluation.openset import (
    ScoredProbe,
    bootstrap_outcomes,
    build_calibration_episode,
    compute_outcomes,
    score_episode,
)
from training.dataset import inventory_directory, resolve_market_root
from training.split import load_pid_list, verify_splits

REJECT_ALL_SENTINEL = -1e-6


def select_threshold(
    scored: list[ScoredProbe],
    budget: float = 0.05,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Sweep unique nearest distances + reject-all sentinel; pick optimal tau <= budget.

    Returns:
        (chosen_point, full_curve, budget_fallback_used)
    """
    if not 0 <= budget <= 1:
        raise ValueError("Calibration budget must be between zero and one.")
    if {s.is_stranger for s in scored} != {False, True}:
        raise ValueError("Calibration requires both known and stranger probes.")
    if any(s.nearest_target_id is None or s.nearest_distance is None
           or not 0 <= s.nearest_distance <= 2 for s in scored):
        raise ValueError("Each calibration probe needs a valid nearest target and cosine distance.")
    unique_dists = sorted(
        {float(item.nearest_distance) for item in scored if item.nearest_distance is not None}
    )
    candidates = [REJECT_ALL_SENTINEL] + unique_dists

    curve: list[dict[str, Any]] = []
    best_point: dict[str, Any] | None = None
    for tau in candidates:
        outcome = compute_outcomes(scored, tau)
        curve.append(outcome)
        if outcome["strangers_accepted_rate"] <= budget + 1e-15:
            if best_point is None:
                best_point = outcome
            else:
                # Maximize correct_identification_rate; tie-break by smaller threshold.
                if outcome["correct_identification_rate"] > best_point[
                    "correct_identification_rate"
                ] + 1e-15 or (
                    abs(
                        outcome["correct_identification_rate"]
                        - best_point["correct_identification_rate"]
                    )
                    <= 1e-15
                    and outcome["threshold"] < best_point["threshold"]
                ):
                    best_point = outcome

    if best_point is None:
        # Should not happen because sentinel accepts zero strangers.
        best_point = curve[0]
        return best_point, curve, True

    fallback = (
        best_point["threshold"] == REJECT_ALL_SENTINEL
        and best_point["correct_identification_count"] == 0
    )
    return best_point, curve, fallback


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_curve_csv(curve: list[dict[str, Any]], path: Path) -> None:
    if not curve:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(curve[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(curve)


def _save_curve_plot(curves: dict[str, list[dict[str, Any]]], chosen: dict[str, float], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, curve in curves.items():
        xs = [c["strangers_accepted_rate"] * 100.0 for c in curve]
        ys = [c["known_rejected_rate"] * 100.0 for c in curve]
        ax.plot(xs, ys, label=f"{name} (tau={chosen[name]:.4f})")
    ax.axvline(5.0, linestyle="--", color="gray", label="5% stranger budget")
    ax.set_xlabel("Strangers accepted (%)")
    ax.set_ylabel("Known rejected (%)")
    ax.set_title("Calibration Trade-off Curve (120 IDs, k=3 views)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate open-set thresholds on calibration split.")
    parser.add_argument("--partition", choices=["calibration"], default="calibration")
    parser.add_argument("--models", nargs="+", default=["baseline", "best"])
    parser.add_argument("--release-dir", default="release")
    parser.add_argument("--root", default="private/market")
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--cache-dir", default="private/cache")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--active-model", default="best")
    args = parser.parse_args(argv)

    release_dir = Path(args.release_dir)
    reports_dir = Path(args.reports_dir)
    splits_dir = Path(args.splits)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_manifest_path = release_dir / "model_manifest.json"
    model_manifest = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    split_manifest = verify_splits(splits_dir, expected_digest=model_manifest["splits_manifest_digest"])
    if model_manifest["preprocess_hash"] != preprocess_hash():
        raise RuntimeError("Exported preprocessing spec differs from calibration.")

    # Load ONLY calibration IDs from bounding_box_train.
    data_root = resolve_market_root(args.root)
    cal_pids = set(load_pid_list(splits_dir / "calibration.txt"))
    all_train, _, _, _ = inventory_directory(
        data_root / "bounding_box_train", compute_sha256=False
    )
    cal_records = [r for r in all_train if r.pid in cal_pids]

    if {r.pid for r in cal_records} != cal_pids:
        raise RuntimeError("Calibration identities missing from training data.")

    # Build deterministic episodes for k=1, 3 (primary), 5 views.
    ep_k1 = build_calibration_episode(cal_records, views_per_target=1, seed=args.seed)
    ep_k3 = build_calibration_episode(cal_records, views_per_target=3, seed=args.seed)
    ep_k5 = build_calibration_episode(cal_records, views_per_target=5, seed=args.seed)

    results: dict[str, Any] = {}
    curves_for_plot: dict[str, list[dict[str, Any]]] = {}
    chosen_taus: dict[str, float] = {}
    frozen_models: dict[str, Any] = {}

    for name in args.models:
        entry = model_manifest["models"][name]
        onnx_path = release_dir / entry["onnx_file"]
        actual_sha = _sha256_file(onnx_path)
        if actual_sha != entry["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {onnx_path} vs model_manifest.json!")

        embs = extract_embeddings_onnx(onnx_path, cal_records, cache_dir=args.cache_dir)
        emb_map = {rec.filename: embs[i] for i, rec in enumerate(cal_records)}

        scored_k3 = score_episode(ep_k3, emb_map)
        primary_pt, curve, fallback = select_threshold(scored_k3, budget=args.budget)
        tau = float(primary_pt["threshold"])
        chosen_taus[name] = tau
        curves_for_plot[name] = curve

        pt_01, _, fb_01 = select_threshold(scored_k3, budget=0.01)
        pt_10, _, fb_10 = select_threshold(scored_k3, budget=0.10)
        ci95 = bootstrap_outcomes(scored_k3, tau, n_bootstrap=1000, seed=args.seed)

        # Sensitivity across k=1 and k=5 using fixed k=3 threshold!
        sens_k1 = compute_outcomes(score_episode(ep_k1, emb_map), tau)
        sens_k5 = compute_outcomes(score_episode(ep_k5, emb_map), tau)

        _write_curve_csv(curve, reports_dir / f"calibration_curve_{name}.csv")
        results[name] = {
            "model_version": entry["model_version"],
            "onnx_sha256": actual_sha,
            "policy_budget": args.budget,
            "chosen_threshold": tau,
            "budget_fallback_reject_all": fallback,
            "primary_k3": {**primary_pt, "bootstrap_95": ci95},
            "budget_1pct": {**pt_01, "budget_fallback_reject_all": fb_01},
            "budget_5pct": {**primary_pt, "budget_fallback_reject_all": fallback},
            "budget_10pct": {**pt_10, "budget_fallback_reject_all": fb_10},
            "sensitivity_fixed_tau": {
                "k1": {"audit": ep_k1.audit, "outcomes": sens_k1},
                "k3": {"audit": ep_k3.audit, "outcomes": primary_pt},
                "k5": {"audit": ep_k5.audit, "outcomes": sens_k5},
            },
            "curve_points": len(curve),
        }
        frozen_models[name] = {
            "model_version": entry["model_version"],
            "onnx_file": entry["onnx_file"],
            "onnx_sha256": actual_sha,
            "size_bytes": entry["size_bytes"],
            "precision": entry["precision"],
            "embedding_dim": entry["embedding_dim"],
            "preprocess_hash": entry["preprocess_hash"],
            "distance_limit": tau,
            "policy_budget": args.budget,
            "budget_fallback_reject_all": fallback,
            "calibration_strangers_accepted_rate": primary_pt["strangers_accepted_rate"],
            "calibration_known_rejected_rate": primary_pt["known_rejected_rate"],
            "calibration_known_misidentified_rate": primary_pt["known_misidentified_rate"],
            "calibration_correct_identification_rate": primary_pt[
                "correct_identification_rate"
            ],
        }

        print(
            f"[{name}] tau={tau:.6f} | stranger_acc={primary_pt['strangers_accepted_count']}"
            f"/{primary_pt['strangers_total']} ({primary_pt['strangers_accepted_rate']*100:.2f}%) "
            f"| known_rej={primary_pt['known_rejected_count']}/{primary_pt['known_total']} "
            f"({primary_pt['known_rejected_rate']*100:.2f}%) | "
            f"misid={primary_pt['known_misidentified_count']}/{primary_pt['known_total']} | "
            f"correct={primary_pt['correct_identification_count']}/{primary_pt['known_total']}"
        )

    _save_curve_plot(curves_for_plot, chosen_taus, reports_dir / "calibration_curves.png")

    cal_report = {
        "partition": args.partition,
        "seed": args.seed,
        "primary_views_per_target": 3,
        "policy": f"max correct known identification subject to stranger_acceptance <= {args.budget}",
        "episode_audit_k3": ep_k3.audit,
        "splits_manifest_digest": split_manifest["manifest_digest"],
        "preprocess_hash": preprocess_hash(),
        "models": results,
    }
    (reports_dir / "calibration_report.json").write_text(
        json.dumps(cal_report, indent=2) + "\n", encoding="utf-8"
    )

    if args.active_model not in frozen_models:
        raise ValueError(
            f"active_model '{args.active_model}' not in calibrated models {list(frozen_models)}."
        )

    frozen = {
        "schema_version": "cv3-frozen-manifest-v1",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "active_model": args.active_model,
        "preprocess_spec": PREPROCESS_SPEC,
        "preprocess_hash": preprocess_hash(),
        "aggregation": "min_distance_per_target",
        "distance_metric": "cosine_distance_1_minus_dot",
        "score_formula": "1 - distance",
        "accept_rule": "distance <= distance_limit",
        "splits_manifest_digest": split_manifest["manifest_digest"],
        "splits_calibration_sha256": split_manifest["file_sha256"]["calibration.txt"],
        "calibration_seed": args.seed,
        "calibration_views_per_target": 3,
        "calibration_gallery_sizes_by_cam": ep_k3.audit["gallery_counts_by_probe_cam"],
        "policy_budget": args.budget,
        "models": frozen_models,
    }
    (release_dir / "frozen.json").write_text(
        json.dumps(frozen, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote frozen release manifest: {release_dir / 'frozen.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
