"""Pure Market-1501 image-level cross-camera retrieval evaluation.

Guide 01 §4.4 & §6.A:
- Ignore gallery PID -1 (junk)
- Retain gallery PID 0000 (distractors)
- Exclude gallery entries satisfying same PID AND same camera as the query
- Retain other identities captured on the same camera as valid competitors
- Retain all cross-camera positives
- Process 64 queries per block in float32 cosine distance
- Sort ascending and break ties by filename
- AP convention: non-interpolated mean(j / r_j) over relevant images j = 1..R
- Skip and count queries with zero valid cross-camera positives
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from core.preprocess import preprocess_batch, preprocess_hash
from core.similarity import cosine_distance_matrix
from training.dataset import MarketRecord, inventory_directory, resolve_market_root, sha256_file
from training.split import load_pid_list, verify_splits


def build_selection_queries_and_gallery(
    records: list[MarketRecord],
) -> tuple[list[MarketRecord], list[MarketRecord], dict[str, Any]]:
    """Build fixed selection query/gallery split using first sorted filename per (pid, cam).

    Guide 01 §4.4:
    - Pick first filename in sorted order per available (pid, cam) pair.
    - Remove all selected queries from the selection gallery.
    - If a sparse PID loses all cross-camera positives, reduce its queries (dropping
      later cameras in sorted order and returning those files to the gallery).
    - Record all reduced and skipped cases.
    """
    by_pid_cam: dict[int, dict[int, list[MarketRecord]]] = defaultdict(lambda: defaultdict(list))
    for rec in sorted(records, key=lambda r: r.filename):
        if rec.pid > 0:
            by_pid_cam[rec.pid][rec.camera].append(rec)

    queries: list[MarketRecord] = []
    gallery: list[MarketRecord] = []
    skipped_pids: list[int] = []
    reduced_pids: list[dict[str, Any]] = []

    for pid in sorted(by_pid_cam):
        cams_sorted = sorted(by_pid_cam[pid].keys())
        if len(cams_sorted) < 2:
            # Single-camera PID cannot have cross-camera positives.
            gallery.extend(by_pid_cam[pid][cams_sorted[0]])
            skipped_pids.append(pid)
            continue

        selected_cams = list(cams_sorted)
        original_len = len(selected_cams)
        while selected_cams:
            q_map = {c: by_pid_cam[pid][c][0] for c in selected_cams}
            q_names = {r.filename for r in q_map.values()}
            remaining_by_cam = {
                c: [r for r in by_pid_cam[pid][c] if r.filename not in q_names]
                for c in cams_sorted
            }
            all_ok = True
            for c in selected_cams:
                has_cross_cam = any(
                    len(remaining_by_cam[other_c]) > 0
                    for other_c in cams_sorted
                    if other_c != c
                )
                if not has_cross_cam:
                    all_ok = False
                    break
            if all_ok:
                break
            # Return last selected camera's first image to the gallery and retry.
            selected_cams.pop()

        if not selected_cams:
            for c in cams_sorted:
                gallery.extend(by_pid_cam[pid][c])
            skipped_pids.append(pid)
            continue

        if len(selected_cams) < original_len:
            reduced_pids.append(
                {
                    "pid": pid,
                    "available_cameras": cams_sorted,
                    "kept_query_cameras": selected_cams,
                }
            )

        selected_set = set(selected_cams)
        q_filenames = set()
        for c in selected_cams:
            q_rec = by_pid_cam[pid][c][0]
            queries.append(q_rec)
            q_filenames.add(q_rec.filename)
        for c in cams_sorted:
            for rec in by_pid_cam[pid][c]:
                if not (c in selected_set and rec.filename in q_filenames):
                    gallery.append(rec)

    queries.sort(key=lambda r: r.filename)
    gallery.sort(key=lambda r: r.filename)
    audit = {
        "selection_query_count": len(queries),
        "selection_gallery_count": len(gallery),
        "skipped_pids_count": len(skipped_pids),
        "skipped_pids": skipped_pids,
        "reduced_pids_count": len(reduced_pids),
        "reduced_pids": reduced_pids,
    }
    return queries, gallery, audit


def evaluate_market_retrieval(
    query_embeddings: np.ndarray,
    query_pids: Sequence[int],
    query_cams: Sequence[int],
    query_filenames: Sequence[str],
    gallery_embeddings: np.ndarray,
    gallery_pids: Sequence[int],
    gallery_cams: Sequence[int],
    gallery_filenames: Sequence[str],
    *,
    block_size: int = 64,
    collect_failures: bool = False,
) -> dict[str, Any]:
    """Compute standard Market-1501 Rank-1, Rank-5, Rank-10, and non-interpolated mAP.

    Deterministic tie-breaking: sort gallery by (distance ascending, filename ascending).
    """
    q_emb = np.asarray(query_embeddings, dtype=np.float32)
    g_emb = np.asarray(gallery_embeddings, dtype=np.float32)
    n_q = len(query_pids)
    n_g = len(gallery_pids)

    if q_emb.shape[0] != n_q or g_emb.shape[0] != n_g:
        raise ValueError("Embedding row count does not match metadata length.")

    g_pids_arr = np.asarray(gallery_pids, dtype=np.int64)
    g_cams_arr = np.asarray(gallery_cams, dtype=np.int64)
    g_fnames = list(gallery_filenames)

    # Sort gallery canonically by filename ONCE so stable mergesort breaks equal-distance
    # ties identically by filename ascending!
    canon_order = np.array(sorted(range(n_g), key=lambda i: g_fnames[i]), dtype=np.int64)
    g_emb_c = g_emb[canon_order]
    g_pids_c = g_pids_arr[canon_order]
    g_cams_c = g_cams_arr[canon_order]
    g_fnames_c = [g_fnames[i] for i in canon_order]

    # Pre-filter junk PID == -1 once globally (never valid in gallery).
    non_junk_mask = g_pids_c != -1
    g_emb_c = g_emb_c[non_junk_mask]
    g_pids_c = g_pids_c[non_junk_mask]
    g_cams_c = g_cams_c[non_junk_mask]
    g_fnames_c = [g_fnames_c[i] for i, keep in enumerate(non_junk_mask) if keep]

    aps: list[float] = []
    r1_hits = 0
    r5_hits = 0
    r10_hits = 0
    skipped_queries = 0
    failures: list[dict[str, Any]] = []

    for start in range(0, n_q, max(1, block_size)):
        end = min(n_q, start + max(1, block_size))
        dist_block = cosine_distance_matrix(q_emb[start:end], g_emb_c)

        for local_i in range(end - start):
            qi = start + local_i
            q_pid = int(query_pids[qi])
            q_cam = int(query_cams[qi])
            dists = dist_block[local_i]

            # Exclude same PID AND same camera only; keep 0000 distractors & other PIDs on q_cam.
            valid = ~((g_pids_c == q_pid) & (g_cams_c == q_cam))
            v_dists = dists[valid]
            v_pids = g_pids_c[valid]
            if collect_failures:
                v_cams = g_cams_c[valid]
                v_indices = np.flatnonzero(valid)

            # Mergesort preserves pre-sorted filename order on equal distances.
            order = np.argsort(v_dists, kind="mergesort")
            matches = v_pids[order] == q_pid
            n_pos = int(np.sum(matches))
            if n_pos == 0:
                skipped_queries += 1
                continue

            ranks = np.flatnonzero(matches) + 1  # 1-based r_j
            js = np.arange(1, n_pos + 1, dtype=np.float64)
            ap = float(np.mean(js / ranks.astype(np.float64)))
            aps.append(ap)

            first_rank = int(ranks[0])
            if first_rank == 1:
                r1_hits += 1
            if first_rank <= 5:
                r5_hits += 1
            if first_rank <= 10:
                r10_hits += 1

            if collect_failures and first_rank != 1:
                top_local = int(order[0])
                true_local = int(order[first_rank - 1])
                top_orig = int(v_indices[top_local])
                true_orig = int(v_indices[true_local])
                failures.append(
                    {
                        "query_filename": str(query_filenames[qi]),
                        "query_pid": q_pid,
                        "query_cam": q_cam,
                        "pred_filename": g_fnames_c[top_orig],
                        "pred_pid": int(v_pids[top_local]),
                        "pred_cam": int(v_cams[top_local]),
                        "pred_distance": float(v_dists[top_local]),
                        "true_filename": g_fnames_c[true_orig],
                        "true_pid": int(v_pids[true_local]),
                        "true_cam": int(v_cams[true_local]),
                        "true_distance": float(v_dists[true_local]),
                        "true_rank": first_rank,
                    }
                )

    valid_queries = len(aps)
    result: dict[str, Any] = {
        "ap_convention": "non_interpolated_mean_j_over_rj",
        "tie_break": "distance_asc_then_filename_asc",
        "valid_queries": valid_queries,
        "skipped_queries_no_positive": skipped_queries,
        "gallery_size_after_junk_removal": int(len(g_pids_c)),
        "rank1": float(r1_hits / valid_queries) if valid_queries else 0.0,
        "rank5": float(r5_hits / valid_queries) if valid_queries else 0.0,
        "rank10": float(r10_hits / valid_queries) if valid_queries else 0.0,
        "mAP": float(np.mean(aps)) if valid_queries else 0.0,
        "rank1_hits": r1_hits,
    }
    if collect_failures:
        failures.sort(key=lambda item: item["query_filename"])
        result["failures"] = failures
    return result


def extract_embeddings_onnx(
    onnx_path: str | Path,
    records: list[MarketRecord],
    *,
    batch_size: int = 64,
    intra_op_threads: int = 0,
    cache_dir: str | Path | None = None,
) -> np.ndarray:
    """Extract L2-normalized float32 embeddings with CPU ONNX Runtime and optional cache."""
    import onnxruntime as ort  # type: ignore[import-untyped]

    model_path = Path(onnx_path)
    p_hash = preprocess_hash()
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    cache_path: Path | None = None
    if cache_dir is not None and records:
        key_payload = json.dumps(
            {
                "model_sha256": model_sha,
                "preprocess_hash": p_hash,
                "files": [(r.filename, sha256_file(r.path)) for r in records],
            },
            sort_keys=True,
        )
        key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:16]
        cache_path = Path(cache_dir) / f"emb_{model_path.stem}_{key}.npy"
        if cache_path.is_file():
            cached = np.load(cache_path)
            if cached.shape == (len(records), 512) and cached.dtype == np.float32 and np.isfinite(cached).all():
                return cached

    opts = ort.SessionOptions()
    if intra_op_threads > 0:
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    chunks: list[np.ndarray] = []
    for start in range(0, len(records), batch_size):
        batch = preprocess_batch([r.path for r in records[start : start + batch_size]])
        out = sess.run(["embedding"], {"input": batch})[0].astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise RuntimeError("Nonfinite ONNX embedding output detected.")
        chunks.append(out)
    arr = (
        np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
        if chunks
        else np.empty((0, 512), dtype=np.float32)
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, arr)
    return arr


def _extract_embeddings_torch_baseline(
    records: list[MarketRecord], batch_size: int = 64
) -> np.ndarray:
    import torch
    from training.model import EmbeddingWrapper, build_resnet18_backbone

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmbeddingWrapper(build_resnet18_backbone(pretrained=True)).to(device).eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = preprocess_batch([r.path for r in records[start : start + batch_size]])
            x = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
            chunks.append(model(x).cpu().numpy().astype(np.float32))
    return (
        np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
        if chunks
        else np.empty((0, 512), dtype=np.float32)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Market-1501 retrieval on selection.")
    parser.add_argument("--partition", choices=["selection"], default="selection")
    parser.add_argument("--model", choices=["baseline", "best"], default="baseline")
    parser.add_argument("--onnx", default=None, help="Optional ONNX file to evaluate.")
    parser.add_argument("--root", default="private/market")
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--cache-dir", default="private/cache")
    args = parser.parse_args(argv)

    data_root = resolve_market_root(args.root)
    verify_splits(args.splits)
    sel_pids = set(load_pid_list(Path(args.splits) / "selection.txt"))
    all_train, _, _, _ = inventory_directory(
        data_root / "bounding_box_train", compute_sha256=False
    )
    sel_recs = [r for r in all_train if r.pid in sel_pids]
    queries, gallery, audit = build_selection_queries_and_gallery(sel_recs)

    if args.onnx:
        q_emb = extract_embeddings_onnx(args.onnx, queries, cache_dir=args.cache_dir)
        g_emb = extract_embeddings_onnx(args.onnx, gallery, cache_dir=args.cache_dir)
        runtime = f"onnx:{Path(args.onnx).name}"
    elif args.model == "baseline":
        q_emb = _extract_embeddings_torch_baseline(queries)
        g_emb = _extract_embeddings_torch_baseline(gallery)
        runtime = "pytorch:IMAGENET1K_V1"
    else:
        raise ValueError("Pass --onnx release/best.onnx to evaluate the fine-tuned model.")

    metrics = evaluate_market_retrieval(
        query_embeddings=q_emb,
        query_pids=[r.pid for r in queries],
        query_cams=[r.camera for r in queries],
        query_filenames=[r.filename for r in queries],
        gallery_embeddings=g_emb,
        gallery_pids=[r.pid for r in gallery],
        gallery_cams=[r.camera for r in gallery],
        gallery_filenames=[r.filename for r in gallery],
        block_size=64,
    )
    report = {
        "partition": args.partition,
        "model": args.model,
        "runtime": runtime,
        "preprocess_hash": preprocess_hash(),
        "selection_audit": audit,
        "metrics": metrics,
    }
    out_path = Path(args.reports_dir) / f"{args.model}_{args.partition}_retrieval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
