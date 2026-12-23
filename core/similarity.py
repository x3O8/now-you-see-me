"""Normalized cosine distance and exact per-target ranking utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

EPS = 1e-12


def l2_normalize(vectors: np.ndarray, eps: float = EPS) -> np.ndarray:
    """L2-normalize 1-D or 2-D float32 vectors, rejecting zero or nonfinite inputs."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot normalize an empty vector array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding contains NaN or infinite values.")

    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if not np.isfinite(norm) or norm <= eps:
            raise ValueError(f"Embedding has invalid L2 norm: {norm!r}")
        out = arr / np.float32(norm)
    elif arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms <= eps):
            bad = int(np.sum(~np.isfinite(norms) | (norms <= eps)))
            raise ValueError(f"{bad} embedding row(s) have zero or nonfinite L2 norm.")
        out = arr / norms.astype(np.float32)
    else:
        raise ValueError(f"Expected 1-D or 2-D array, got shape {arr.shape}.")

    if not np.all(np.isfinite(out)):
        raise ValueError("Normalized embedding contains nonfinite values.")
    return np.ascontiguousarray(out, dtype=np.float32)


def cosine_distance_vector(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Compute exact cosine distances d = clamp(1 - z @ G^T, 0, 2) in float32.

    Assumes query (D,) and gallery (M, D) are unit-normalized.
    """
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    g = np.asarray(gallery, dtype=np.float32)
    if g.ndim != 2:
        raise ValueError(f"Gallery must be 2-D (M, D), got shape {g.shape}.")
    if g.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    if g.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch: query has {q.shape[0]}, gallery has {g.shape[1]}."
        )
    dots = g @ q
    dists = np.clip(np.float32(1.0) - dots, np.float32(0.0), np.float32(2.0))
    return np.asarray(dists, dtype=np.float32)


def cosine_distance_matrix(queries: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Compute exact float32 cosine distances (Q, M) = clamp(1 - Q @ G^T, 0, 2)."""
    q = np.asarray(queries, dtype=np.float32)
    g = np.asarray(gallery, dtype=np.float32)
    if q.ndim != 2 or g.ndim != 2:
        raise ValueError(f"Expected 2-D matrices, got {q.shape} and {g.shape}.")
    if q.shape[1] != g.shape[1]:
        raise ValueError(f"Dimension mismatch: {q.shape[1]} vs {g.shape[1]}.")
    dots = q @ g.T
    return np.clip(np.float32(1.0) - dots, np.float32(0.0), np.float32(2.0)).astype(
        np.float32, copy=False
    )


@dataclass(frozen=True)
class RankedTarget:
    """Single enrolled target ranked by its minimum cosine distance across exemplars."""

    target_id: str
    distance: float
    winning_image_id: str


def rank_unique_targets(
    distances: np.ndarray,
    target_ids: Sequence[str],
    image_ids: Sequence[str],
    top_k: int | None = 5,
) -> list[RankedTarget]:
    """Reduce per-exemplar distances to per-target minimum and sort deterministically.

    Tie-breaking:
    1. Smaller cosine distance
    2. Stable lexicographical target_id
    For equal distance within the same target, smaller image_id wins deterministically.
    """
    n = len(distances)
    if n != len(target_ids) or n != len(image_ids):
        raise ValueError("distances, target_ids, and image_ids must have equal length.")
    if n == 0:
        return []

    best: dict[str, tuple[float, str]] = {}
    for idx in range(n):
        tid = str(target_ids[idx])
        iid = str(image_ids[idx])
        dist = float(distances[idx])
        prev = best.get(tid)
        if prev is None or dist < prev[0] or (dist == prev[0] and iid < prev[1]):
            best[tid] = (dist, iid)

    ordered = sorted(best.items(), key=lambda item: (item[1][0], item[0]))
    if top_k is not None:
        ordered = ordered[: max(0, top_k)]
    return [
        RankedTarget(target_id=tid, distance=dist, winning_image_id=iid)
        for tid, (dist, iid) in ordered
    ]
