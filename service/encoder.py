"""CPU ONNX Runtime encoder adapter with strict bundle hash verification and warmup."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from core.preprocess import IMAGE_HEIGHT, IMAGE_WIDTH, preprocess_hash, preprocess_pil
from core.similarity import l2_normalize
from service.config import EMBEDDING_DIM


class EncoderProtocol(Protocol):
    """Interface shared by production ONNX encoder and test fixtures."""

    model_version: str
    distance_limit: float
    model_sha256: str
    preprocess_sha256: str
    embedding_dim: int

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        ...


@dataclass(frozen=True)
class LoadedBundleInfo:
    model_version: str
    onnx_path: Path
    onnx_sha256: str
    distance_limit: float
    preprocess_sha256: str
    embedding_dim: int


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_load_bundle(manifest_path: Path, release_dir: Path) -> LoadedBundleInfo:
    """Validate frozen release manifest, preprocess hash, and ONNX file SHA-256."""
    if not manifest_path.is_file():
        raise RuntimeError(
            "Model release manifest is missing (release/frozen.json). "
            "Export and calibrate the trained model (or copy the Kaggle release bundle) "
            "before starting inference."
        )
    try:
        frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Model release manifest is invalid JSON.") from exc

    expected_prep = preprocess_hash()
    manifest_prep = frozen.get("preprocess_hash")
    if manifest_prep != expected_prep:
        raise RuntimeError(
            "Preprocessing specification mismatch between service and frozen manifest. "
            "Recalibrate and re-export as one versioned bundle."
        )

    active = frozen.get("active_model")
    models = frozen.get("models") or {}
    if not active or active not in models:
        raise RuntimeError("Frozen manifest does not define a valid active_model entry.")

    entry = models[active]
    onnx_file = entry.get("onnx_file", "")
    # Disallow path traversal in manifest entries.
    if not onnx_file or Path(onnx_file).name != onnx_file:
        raise RuntimeError("Invalid onnx_file entry in frozen manifest.")
    onnx_path = release_dir / onnx_file
    if not onnx_path.is_file():
        raise RuntimeError(
            f"ONNX weights file '{onnx_file}' is missing from release directory. "
            "No untrained stand-in is bundled."
        )

    actual_sha = _sha256_file(onnx_path)
    expected_sha = entry.get("onnx_sha256")
    if not expected_sha or actual_sha != expected_sha:
        raise RuntimeError(
            f"ONNX checksum mismatch for '{onnx_file}'. Refusing to serve tampered or mismatched weights."
        )

    dim = int(entry.get("embedding_dim", -1))
    if dim != EMBEDDING_DIM:
        raise RuntimeError(f"Expected embedding_dim={EMBEDDING_DIM}, got {dim}.")

    tau = float(entry["distance_limit"])
    if not np.isfinite(tau):
        raise RuntimeError("Frozen distance_limit is not finite.")

    return LoadedBundleInfo(
        model_version=str(entry["model_version"]),
        onnx_path=onnx_path,
        onnx_sha256=actual_sha,
        distance_limit=tau,
        preprocess_sha256=expected_prep,
        embedding_dim=dim,
    )


class OnnxCpuEncoder:
    """Single CPU ONNX Runtime session warmed on startup."""

    def __init__(self, bundle: LoadedBundleInfo, intra_op_threads: int = 2) -> None:
        import onnxruntime as ort  # type: ignore[import-untyped]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(bundle.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

        self.model_version = bundle.model_version
        self.distance_limit = bundle.distance_limit
        self.model_sha256 = bundle.onnx_sha256
        self.preprocess_sha256 = bundle.preprocess_sha256
        self.embedding_dim = bundle.embedding_dim

        # Warm up on deterministic zero tensor and verify shape + finite output.
        dummy = np.zeros((1, 3, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)
        out = self._session.run([self._output_name], {self._input_name: dummy})[0]
        if out.shape != (1, self.embedding_dim) or not np.all(np.isfinite(out)):
            raise RuntimeError(
                f"ONNX warmup failed: unexpected output shape {out.shape} or nonfinite values."
            )

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Preprocess RGB PIL images via core.preprocess and return unit-norm float32 [N, 512]."""
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        batch = np.ascontiguousarray(
            np.stack([preprocess_pil(img) for img in images], axis=0),
            dtype=np.float32,
        )
        raw = self._session.run([self._output_name], {self._input_name: batch})[0]
        arr = np.asarray(raw, dtype=np.float32)
        if arr.shape != (len(images), self.embedding_dim):
            raise RuntimeError(
                f"ONNX output shape mismatch: expected {(len(images), self.embedding_dim)}, got {arr.shape}."
            )
        return l2_normalize(arr)
