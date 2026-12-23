"""CPU ONNX threading & end-to-end HTTP latency/throughput benchmark worksheet.

Guide 01 §7 & §8:
- Compare 1, 2, and 4 CPU threads on ONNX Runtime
- Run 20 warmups then 200 requests at concurrency 1 and 4
- Time decode, embedding, search, and HTTP separately
- Record CPU, OS, RAM, artifact bytes, peak memory, p50/p95, throughput
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import time
import tracemalloc
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

from core.preprocess import preprocess_pil
from core.similarity import cosine_distance_vector, rank_unique_targets


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), p)), 3)


def _make_sample_jpeg(seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(256, 128, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def bench_onnx_threads(
    onnx_path: Path,
    *,
    threads_list: list[int] = [1, 2, 4],
    warmup: int = 20,
    iters: int = 200,
    gallery_size: int = 1500,
) -> list[dict[str, Any]]:
    import onnxruntime as ort  # type: ignore[import-untyped]

    jpg_bytes = _make_sample_jpeg(7)
    rng = np.random.default_rng(42)
    raw_g = rng.standard_normal((gallery_size, 512)).astype(np.float32)
    gallery = raw_g / np.linalg.norm(raw_g, axis=1, keepdims=True)
    target_ids = [f"t{i // 3:04d}" for i in range(gallery_size)]
    image_ids = [f"i{i:05d}" for i in range(gallery_size)]

    results: list[dict[str, Any]] = []
    for n_threads in threads_list:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = n_threads
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

        # Warmups
        for _ in range(warmup):
            x = preprocess_pil(jpg_bytes)[None, ...]
            z = sess.run(["embedding"], {"input": x})[0][0]
            _ = rank_unique_targets(cosine_distance_vector(z, gallery), target_ids, image_ids, 5)

        t_decode, t_embed, t_search, t_total = [], [], [], []
        t_start_all = time.perf_counter()
        for _ in range(iters):
            t0 = time.perf_counter()
            x = preprocess_pil(jpg_bytes)[None, ...]
            t1 = time.perf_counter()
            z = sess.run(["embedding"], {"input": x})[0][0]
            t2 = time.perf_counter()
            dists = cosine_distance_vector(z, gallery)
            _ = rank_unique_targets(dists, target_ids, image_ids, 5)
            t3 = time.perf_counter()
            t_decode.append((t1 - t0) * 1000.0)
            t_embed.append((t2 - t1) * 1000.0)
            t_search.append((t3 - t2) * 1000.0)
            t_total.append((t3 - t0) * 1000.0)
        elapsed_all = time.perf_counter() - t_start_all

        results.append(
            {
                "intra_op_threads": n_threads,
                "warmup": warmup,
                "iterations": iters,
                "gallery_images": gallery_size,
                "decode_p50_ms": _pct(t_decode, 50),
                "decode_p95_ms": _pct(t_decode, 95),
                "embed_p50_ms": _pct(t_embed, 50),
                "embed_p95_ms": _pct(t_embed, 95),
                "search_p50_ms": _pct(t_search, 50),
                "search_p95_ms": _pct(t_search, 95),
                "total_p50_ms": _pct(t_total, 50),
                "total_p95_ms": _pct(t_total, 95),
                "images_per_sec": round(iters / max(1e-9, elapsed_all), 2),
            }
        )
    return results


def bench_http(
    base_url: str,
    *,
    warmup: int = 20,
    requests_count: int = 200,
    concurrency_levels: list[int] = [1, 4],
) -> list[dict[str, Any]]:
    payload = _make_sample_jpeg(11)
    url = f"{base_url.rstrip('/')}/identify"

    out: list[dict[str, Any]] = []
    # Reuse the same connection pool for warmup and measured requests.
    with httpx.Client(timeout=30.0) as client:
        def _one_call(_: int) -> tuple[int, float]:
            t0 = time.perf_counter()
            resp = client.post(url, files={"image": ("probe.jpg", payload, "image/jpeg")})
            return resp.status_code, (time.perf_counter() - t0) * 1000.0

        for conc in concurrency_levels:
            latencies: list[float] = []
            statuses: dict[int, int] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                for code, _ in pool.map(_one_call, range(warmup)):
                    if code != 200:
                        raise RuntimeError(f"Identify warmup failed with HTTP {code}")
                t0_all = time.perf_counter()
                for code, ms in pool.map(_one_call, range(requests_count)):
                    statuses[code] = statuses.get(code, 0) + 1
                    if code == 200:
                        latencies.append(ms)
                wall_s = time.perf_counter() - t0_all
            out.append({
                "concurrency": conc,
                "requests": requests_count,
                "successful_requests": len(latencies),
                "status_counts": statuses,
                "http_p50_ms": _pct(latencies, 50) if latencies else None,
                "http_p95_ms": _pct(latencies, 95) if latencies else None,
                "req_per_sec": round(len(latencies) / max(1e-9, wall_s), 2),
            })
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark CPU ONNX threads and HTTP latency.")
    parser.add_argument("--onnx", default=None, help="Path to release/best.onnx for direct sweep.")
    parser.add_argument("--url", default=None, help="Optional live gateway URL (http://127.0.0.1:8080).")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out", default="reports/benchmark.json")
    args = parser.parse_args(argv)

    tracemalloc.start()
    report: dict[str, Any] = {
        "system": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
        },
        "onnx_thread_sweep": [],
        "http_benchmark": [],
    }
    if args.onnx:
        p = Path(args.onnx)
        report["artifact_bytes"] = p.stat().st_size
        report["onnx_thread_sweep"] = bench_onnx_threads(
            p, warmup=args.warmup, iters=args.iters
        )
    if args.url:
        report["http_benchmark"] = bench_http(
            args.url, warmup=args.warmup, requests_count=args.iters
        )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    report["python_peak_traced_mb"] = round(peak / (1024 * 1024), 2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
