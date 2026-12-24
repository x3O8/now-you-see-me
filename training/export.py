"""Export baseline & fine-tuned ResNet-18 encoders to self-contained FP32 ONNX with parity gate.

Guide 01 §5 Export gate:
- Export eval-mode FP32 with dynamic batch and fixed spatial dimensions (3, 256, 128)
- Self-contained single ONNX graph (no external .onnx.data files)
- Validate graph with onnx.checker
- Run same 32 selection images in PyTorch and ONNX Runtime CPU
- Verify unit norms, max feature error <= 1e-4, pairwise distances, and top-5 agreement
- Write release/model_manifest.json and reports/export_parity.json
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.preprocess import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PREPROCESS_SPEC,
    preprocess_batch,
    preprocess_hash,
)
from core.similarity import cosine_distance_matrix
from training.dataset import inventory_directory, resolve_market_root
from training.model import EmbeddingWrapper, build_resnet18_backbone, build_resnet_backbone
from training.split import load_pid_list, verify_splits


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_model_to_onnx(wrapper: EmbeddingWrapper, out_path: Path, opset: int = 17) -> None:
    """Export eval-mode FP32 graph with dynamic batch axis as a single self-contained file."""
    import onnx  # type: ignore[import-untyped]

    wrapper.eval().cpu()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(2, 3, IMAGE_HEIGHT, IMAGE_WIDTH, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["embedding"],
        "dynamic_axes": {"input": {0: "batch"}, "embedding": {0: "batch"}},
        "opset_version": opset,
        "do_constant_folding": True,
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (dummy,), str(out_path), **export_kwargs)

    # Ensure strictly self-contained (inline any external data if exporter emitted it).
    external_file = out_path.with_suffix(out_path.suffix + ".data")
    model_proto = onnx.load(str(out_path), load_external_data=True)
    onnx.save_model(model_proto, str(out_path), save_as_external_data=False)
    if external_file.exists():
        external_file.unlink()
    onnx.checker.check_model(str(out_path))


def verify_onnx_parity(
    wrapper: EmbeddingWrapper,
    onnx_path: Path,
    batch_np: np.ndarray,
    *,
    tol: float = 1e-4,
    norm_tol: float = 1e-5,
) -> dict[str, Any]:
    """Compare PyTorch vs ONNX Runtime CPU outputs on identical preprocessed images."""
    import onnxruntime as ort  # type: ignore[import-untyped]

    wrapper.eval().cpu()
    with torch.inference_mode():
        pt_out = wrapper(torch.from_numpy(batch_np)).numpy().astype(np.float32)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["embedding"], {"input": batch_np})[0].astype(np.float32)

    if pt_out.shape != ort_out.shape:
        raise RuntimeError(f"Shape mismatch: PyTorch {pt_out.shape} vs ORT {ort_out.shape}")
    if not np.all(np.isfinite(ort_out)):
        raise RuntimeError("ONNX Runtime output contains nonfinite values.")

    pt_norms = np.linalg.norm(pt_out, axis=1)
    ort_norms = np.linalg.norm(ort_out, axis=1)
    max_norm_err = float(np.max(np.abs(ort_norms - 1.0)))
    max_feat_err = float(np.max(np.abs(pt_out - ort_out)))

    pt_dist = cosine_distance_matrix(pt_out, pt_out)
    ort_dist = cosine_distance_matrix(ort_out, ort_out)
    max_dist_err = float(np.max(np.abs(pt_dist - ort_dist)))

    # Top-5 neighbor agreement (excluding self on diagonal).
    n = len(batch_np)
    k = min(5, max(0, n - 1))
    agree_hits = 0
    total_slots = n * k
    for i in range(n):
        pd = pt_dist[i].copy()
        od = ort_dist[i].copy()
        pd[i] = np.inf
        od[i] = np.inf
        pt_top = set(np.argsort(pd, kind="mergesort")[:k].tolist())
        ort_top = set(np.argsort(od, kind="mergesort")[:k].tolist())
        agree_hits += len(pt_top & ort_top)
    top5_agreement = agree_hits / total_slots if total_slots else 1.0

    # Also test dynamic batch=1 path!
    ort_b1 = sess.run(["embedding"], {"input": batch_np[:1]})[0].astype(np.float32)
    b1_err = float(np.max(np.abs(ort_b1[0] - ort_out[0])))

    passed = (
        max_feat_err <= tol
        and max_norm_err <= norm_tol
        and max_dist_err <= tol
        and b1_err <= tol
    )
    return {
        "n_images": int(n),
        "tolerance": tol,
        "norm_tolerance": norm_tol,
        "pt_norm_min": round(float(pt_norms.min()), 7),
        "pt_norm_max": round(float(pt_norms.max()), 7),
        "ort_norm_min": round(float(ort_norms.min()), 7),
        "ort_norm_max": round(float(ort_norms.max()), 7),
        "max_norm_err": float(max_norm_err),
        "max_feature_abs_err": float(max_feat_err),
        "max_pairwise_dist_abs_err": float(max_dist_err),
        "batch1_vs_batchN_abs_err": float(b1_err),
        "top5_agreement": round(float(top5_agreement), 6),
        "passed": bool(passed),
    }


def _load_wrapper(model_name: str, best_ckpt: Path | None, split_digest: str) -> tuple[EmbeddingWrapper, dict[str, Any]]:
    if model_name == "baseline":
        backbone = build_resnet18_backbone(pretrained=True)
        return EmbeddingWrapper(backbone), {
            "source": "torchvision.models.resnet18(IMAGENET1K_V1)",
            "checkpoint": None,
            "trained_epochs": 0,
        }
    if model_name == "best":
        if best_ckpt is None or not best_ckpt.is_file():
            raise FileNotFoundError(
                f"Best checkpoint not found: {best_ckpt}. Run training.train first."
            )
        ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        if ckpt.get("splits_manifest_digest") != split_digest:
            raise ValueError("Best checkpoint split digest mismatch. Re-train before export.")
        arch = str(ckpt.get("arch", "resnet18"))
        last_stride = int(ckpt.get("last_stride", 2))
        use_bnneck = bool(ckpt.get("use_bnneck", False))
        pooling = str(ckpt.get("pooling", "avg"))
        ibn_a = bool(ckpt.get("ibn_a", False))
        part_stripes = int(ckpt.get("part_stripes", 0))
        flip_tta = bool(ckpt.get("flip_tta", False))
        part_pool = None
        if part_stripes > 0:
            from training.model import PartFusionPool, ResNet18FmapWrapper

            raw_bb = build_resnet_backbone(
                arch=arch,
                pretrained=False,
                last_stride=last_stride,
                pooling="avg",
                ibn_a=ibn_a,
            )
            backbone = ResNet18FmapWrapper(raw_bb)
            part_pool = PartFusionPool(num_stripes=part_stripes, pooling=pooling)
            part_pool_state = ckpt.get("part_pool_state")
            if part_pool_state is None:
                raise ValueError("Checkpoint has part_stripes>0 but missing part_pool_state.")
            part_pool.load_state_dict(part_pool_state)
        else:
            backbone = build_resnet_backbone(
                arch=arch,
                pretrained=False,
                last_stride=last_stride,
                pooling=pooling,
                ibn_a=ibn_a,
            )
        backbone.load_state_dict(ckpt["backbone_state"])
        bnneck = None
        if use_bnneck:
            bnneck = torch.nn.BatchNorm1d(512)
            bnneck_state = ckpt.get("bnneck_state")
            if bnneck_state is None:
                raise ValueError("Checkpoint has use_bnneck=True but missing bnneck_state.")
            bnneck.load_state_dict(bnneck_state)
        return EmbeddingWrapper(backbone, bnneck=bnneck, part_pool=part_pool, flip_tta=flip_tta), {
            "source": (
                f"fine-tuned {arch}{'-ibn-a' if ibn_a else ''} BoT (pooling={pooling}, parts={part_stripes}, flip_tta={flip_tta}, BNNeck + metric loss)"
                if use_bnneck
                else f"fine-tuned {arch}{'-ibn-a' if ibn_a else ''} (pooling={pooling}, parts={part_stripes}, flip_tta={flip_tta}, CE + batch-hard triplet)"
            ),
            "arch": arch,
            "last_stride": last_stride,
            "use_bnneck": use_bnneck,
            "pooling": pooling,
            "ibn_a": ibn_a,
            "part_stripes": part_stripes,
            "flip_tta": flip_tta,
            "checkpoint_epoch": int(ckpt.get("epoch", -1)),
            "selection_map": float(ckpt.get("selection_map", -1.0)),
            "selection_rank1": float(ckpt.get("selection_rank1", -1.0)),
            "seed": int(ckpt.get("seed", 42)),
        }
    raise ValueError(f"Unsupported model name: {model_name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export baseline/best encoders to FP32 ONNX.")
    parser.add_argument("--models", nargs="+", default=["baseline", "best"])
    parser.add_argument("--best-ckpt", default="checkpoints/r18/best.pt")
    parser.add_argument("--root", default="private/market")
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--out", default="release")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--parity-count", type=int, default=32)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--model-version-prefix", default="cv3-r18")
    args = parser.parse_args(argv)

    data_root = resolve_market_root(args.root)
    split_digest = verify_splits(Path(args.splits))["manifest_digest"]
    sel_pids = set(load_pid_list(Path(args.splits) / "selection.txt"))
    all_train, _, _, _ = inventory_directory(
        data_root / "bounding_box_train", compute_sha256=False
    )
    sel_recs = [r for r in all_train if r.pid in sel_pids][: args.parity_count]
    if args.parity_count < 2 or len(sel_recs) != args.parity_count:
        raise RuntimeError("Not enough selection images for export parity check.")
    batch_np = preprocess_batch([r.path for r in sel_recs])

    out_dir = Path(args.out)
    reports_dir = Path(args.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    p_hash = preprocess_hash()
    manifest_models: dict[str, Any] = {}
    parity_report: dict[str, Any] = {}

    for name in args.models:
        print(f"Exporting '{name}' to ONNX FP32...")
        wrapper, meta = _load_wrapper(name, Path(args.best_ckpt), split_digest)
        onnx_path = out_dir / f"{name}.onnx"
        export_model_to_onnx(wrapper, onnx_path, opset=args.opset)
        parity = verify_onnx_parity(wrapper, onnx_path, batch_np, tol=args.tol)
        digest = sha256_file(onnx_path)
        size_bytes = onnx_path.stat().st_size
        version = f"{args.model_version_prefix}-{name}-{digest[:12]}"

        manifest_models[name] = {
            "model_version": version,
            "onnx_file": onnx_path.name,
            "sha256": digest,
            "size_bytes": size_bytes,
            "precision": "FP32",
            "embedding_dim": 512,
            "opset": args.opset,
            "preprocess_hash": p_hash,
            "parity_passed": parity["passed"],
            "meta": meta,
        }
        parity_report[name] = parity
        print(json.dumps({"model": name, "sha256": digest[:16], "parity": parity}, indent=2))
        if not parity["passed"]:
            raise RuntimeError(
                f"Export parity gate FAILED for '{name}': "
                f"max_feat_err={parity['max_feature_abs_err']} (tol={args.tol})"
            )

    manifest = {
        "schema_version": "cv3-model-manifest-v1",
        "splits_manifest_digest": split_digest,
        "preprocess_spec": PREPROCESS_SPEC,
        "preprocess_hash": p_hash,
        "aggregation": "min_distance_per_target",
        "distance_metric": "cosine_distance_1_minus_dot",
        "models": manifest_models,
    }
    (out_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (reports_dir / "export_parity.json").write_text(
        json.dumps(parity_report, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
