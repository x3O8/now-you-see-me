"""Immutable exact NumPy search snapshot for lock-free concurrent reads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.similarity import cosine_distance_vector, rank_unique_targets


@dataclass(frozen=True)
class SearchResultCandidate:
    target_id: str
    name: str
    score: float
    distance: float
    winning_image_id: str
    thumbnail_url: str


@dataclass(frozen=True)
class SearchSnapshot:
    """Contiguous unit-vector matrix and aligned immutable row metadata."""

    model_version: str
    matrix: np.ndarray  # shape (M, 512), float32, unit normalized
    target_ids: tuple[str, ...]
    image_ids: tuple[str, ...]
    target_names: dict[str, str]
    target_count: int
    image_count: int

    @classmethod
    def empty(cls, model_version: str, dim: int = 512) -> "SearchSnapshot":
        return cls(
            model_version=model_version,
            matrix=np.empty((0, dim), dtype=np.float32),
            target_ids=(),
            image_ids=(),
            target_names={},
            target_count=0,
            image_count=0,
        )

    def with_added_target(
        self,
        *,
        target_id: str,
        target_name: str,
        image_ids: list[str],
        embeddings: np.ndarray,
    ) -> "SearchSnapshot":
        """Return a new immutable snapshot containing the newly enrolled target."""
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        if emb.shape[0] != len(image_ids):
            raise ValueError("image_ids length must match embeddings rows.")
        if self.matrix.shape[0] == 0:
            next_matrix = emb.copy()
        else:
            next_matrix = np.ascontiguousarray(
                np.vstack([self.matrix, emb]), dtype=np.float32
            )
        next_target_ids = self.target_ids + tuple([target_id] * len(image_ids))
        next_image_ids = self.image_ids + tuple(image_ids)
        next_names = dict(self.target_names)
        next_names[target_id] = target_name
        return SearchSnapshot(
            model_version=self.model_version,
            matrix=next_matrix,
            target_ids=next_target_ids,
            image_ids=next_image_ids,
            target_names=next_names,
            target_count=len(next_names),
            image_count=len(next_image_ids),
        )

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[SearchResultCandidate]:
        """Single matrix-vector cosine distance search, reduced to unique targets."""
        if self.image_count == 0 or self.target_count == 0:
            return []
        dists = cosine_distance_vector(query_vec, self.matrix)
        ranked = rank_unique_targets(dists, self.target_ids, self.image_ids, top_k=top_k)
        return [
            SearchResultCandidate(
                target_id=item.target_id,
                name=self.target_names[item.target_id],
                score=1.0 - item.distance,
                distance=item.distance,
                winning_image_id=item.winning_image_id,
                thumbnail_url=f"/thumbnails/{item.winning_image_id}",
            )
            for item in ranked
        ]
