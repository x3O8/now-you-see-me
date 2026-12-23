"""Shared preprocessing, similarity, and decision logic for evaluation and serving."""

from core.decision import DecisionResult, decide, similarity_score
from core.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PREPROCESS_SPEC,
    preprocess_hash,
    preprocess_pil,
)
from core.similarity import (
    EPS,
    cosine_distance_matrix,
    cosine_distance_vector,
    l2_normalize,
    rank_unique_targets,
)

__all__ = [
    "DecisionResult",
    "EPS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "IMAGE_HEIGHT",
    "IMAGE_WIDTH",
    "PREPROCESS_SPEC",
    "cosine_distance_matrix",
    "cosine_distance_vector",
    "decide",
    "l2_normalize",
    "preprocess_hash",
    "preprocess_pil",
    "rank_unique_targets",
    "similarity_score",
]
