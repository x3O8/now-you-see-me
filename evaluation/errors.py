"""Select 5 genuine top-1 mismatches from the frozen run and render LOCAL error panels.

Guide 01 §8 & Guide 02 §2:
- Pick first 5 distinct wrong query IDs in filename order from frozen evaluation.
- Render query | mistaken prediction | true reference panels strictly to private/review/
  (NEVER commit Market-1501 pixels or contact sheets to Git!).
- Write text-only caption records to reports/failure_records.json and .md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from evaluation.final import verify_frozen_manifest
from evaluation.market import evaluate_market_retrieval, extract_embeddings_onnx
from training.dataset import inventory_directory, resolve_market_root


def _render_panel(
    query_path: Path,
    pred_path: Path,
    true_path: Path,
    caption: str,
    out_path: Path,
) -> None:
    """Create a side-by-side 3-image local review panel (query | predicted | true)."""
    w, h = 192, 384
    pad = 16
    header_h = 56
    canvas = Image.new("RGB", (w * 3 + pad * 4, h + header_h + pad * 2), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 14), caption, fill=(20, 20, 20))

    items = [
        ("QUERY", query_path),
        ("WRONG TOP-1", pred_path),
        ("TRUE CROSS-CAM", true_path),
    ]
    for idx, (label, path) in enumerate(items):
        x0 = pad + idx * (w + pad)
        y0 = header_h
        with Image.open(path) as img:
            resized = img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        canvas.paste(resized, (x0, y0))
        draw.text((x0, header_h - 18), label, fill=(60, 60, 60))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 5 local failure panels & text records.")
    parser.add_argument("--manifest", default="release/frozen.json")
    parser.add_argument("--root", default="private/market")
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--out", default="private/review")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--cache-dir", default="private/cache")
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    frozen = verify_frozen_manifest(manifest_path, Path(args.splits))
    active = frozen["active_model"]
    entry = frozen["models"][active]
    onnx_path = manifest_path.parent / entry["onnx_file"]
    tau = float(entry["distance_limit"])

    data_root = resolve_market_root(args.root)
    query_recs, _, _, _ = inventory_directory(data_root / "query", compute_sha256=False)
    test_recs, _, _, _ = inventory_directory(
        data_root / "bounding_box_test", compute_sha256=False
    )

    q_emb = extract_embeddings_onnx(onnx_path, query_recs, cache_dir=args.cache_dir)
    g_emb = extract_embeddings_onnx(onnx_path, test_recs, cache_dir=args.cache_dir)

    res = evaluate_market_retrieval(
        query_embeddings=q_emb,
        query_pids=[r.pid for r in query_recs],
        query_cams=[r.camera for r in query_recs],
        query_filenames=[r.filename for r in query_recs],
        gallery_embeddings=g_emb,
        gallery_pids=[r.pid for r in test_recs],
        gallery_cams=[r.camera for r in test_recs],
        gallery_filenames=[r.filename for r in test_recs],
        collect_failures=True,
    )

    q_by_name = {r.filename: r.path for r in query_recs}
    g_by_name = {r.filename: r.path for r in test_recs}

    selected: list[dict[str, Any]] = []
    seen_pids: set[int] = set()
    for fail in res["failures"]:
        if fail["query_pid"] in seen_pids:
            continue
        seen_pids.add(fail["query_pid"])
        selected.append(fail)
        if len(selected) >= args.count:
            break

    out_dir = Path(args.out)
    records_out: list[dict[str, Any]] = []
    for i, fail in enumerate(selected, start=1):
        panel_name = f"error_{i:02d}_q{fail['query_pid']:04d}_c{fail['query_cam']}.png"
        caption = (
            f"Case {i} | Q: {fail['query_pid']:04d}/c{fail['query_cam']} -> "
            f"Pred: {fail['pred_pid']:04d}/c{fail['pred_cam']} "
            f"(d={fail['pred_distance']:.4f}, tau={tau:.4f}) | "
            f"True rank={fail['true_rank']} (d={fail['true_distance']:.4f})"
        )
        _render_panel(
            q_by_name[fail["query_filename"]],
            g_by_name[fail["pred_filename"]],
            g_by_name[fail["true_filename"]],
            caption,
            out_dir / panel_name,
        )
        records_out.append(
            {
                "case": i,
                "query_filename": fail["query_filename"],
                "query_pid": fail["query_pid"],
                "query_cam": fail["query_cam"],
                "returned_filename": fail["pred_filename"],
                "returned_pid": fail["pred_pid"],
                "returned_cam": fail["pred_cam"],
                "returned_distance": round(fail["pred_distance"], 6),
                "would_accept_at_tau": bool(fail["pred_distance"] <= tau),
                "distance_limit": tau,
                "true_filename": fail["true_filename"],
                "true_cam": fail["true_cam"],
                "true_distance": round(fail["true_distance"], 6),
                "true_rank": fail["true_rank"],
                "local_panel_file_do_not_commit": panel_name,
                "visible_cue": "PENDING manual inspection (do NOT tune on these examples)",
                "hypothesis_and_next_check": "PENDING",
                "video_timestamp": "PENDING",
            }
        )

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "failure_records.json").write_text(
        json.dumps(
            {
                "model_version": entry["model_version"],
                "distance_limit": tau,
                "selection_rule": "first 5 distinct wrong top-1 query IDs in filename order",
                "image_panels_notice": "Local-only in private/review/; never commit Market pixels.",
                "cases": records_out,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# Five Captioned Failure Records (Text Only)",
        "",
        f"Model: `{entry['model_version']}` | Threshold: `{tau:.6f}`",
        "Local panels saved to `private/review/` (ignored by Git — never commit Market-1501 pixels).",
        "",
        "| Case | Query ID / cam | Returned ID / cam | Distance / limit / true rank | Visible cue, hypothesis & next check | Video time |",
        "|---|---|---|---|---|---|",
    ]
    for rec in records_out:
        md_lines.append(
            f"| {rec['case']} | `{rec['query_pid']:04d}` / c{rec['query_cam']} | "
            f"`{rec['returned_pid']:04d}` / c{rec['returned_cam']} | "
            f"{rec['returned_distance']:.4f} / {tau:.4f} / #{rec['true_rank']} | "
            f"{rec['visible_cue']} | {rec['video_timestamp']} |"
        )
    (reports_dir / "failure_records.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(records_out)} local panels to {out_dir} and text records to {reports_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
