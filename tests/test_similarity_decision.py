"""Tests for exact cosine distance, target deduplication, tie-breaking, and decision rule."""

from __future__ import annotations

import numpy as np
import pytest

from core.decision import decide, similarity_score
from core.similarity import cosine_distance_vector, l2_normalize, rank_unique_targets


def test_equal_opposite_orthogonal_distances():
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    g = np.array(
        [
            [1.0, 0.0, 0.0],   # equal -> 0
            [-1.0, 0.0, 0.0],  # opposite -> 2
            [0.0, 1.0, 0.0],   # orthogonal -> 1
        ],
        dtype=np.float32,
    )
    dists = cosine_distance_vector(q, g)
    np.testing.assert_allclose(dists, [0.0, 2.0, 1.0], atol=1e-6)


def test_l2_normalize_rejects_zero_and_nonfinite():
    with pytest.raises(ValueError):
        l2_normalize(np.zeros(512, dtype=np.float32))
    bad = np.ones(4, dtype=np.float32)
    bad[2] = np.nan
    with pytest.raises(ValueError):
        l2_normalize(bad)
    inf = np.ones(4, dtype=np.float32)
    inf[0] = np.inf
    with pytest.raises(ValueError):
        l2_normalize(inf)


def test_five_images_one_target_occupies_one_slot_and_stable_ties():
    # Target t1 has 5 images; best is i3 (distance 0.12). t2 ties t3 at distance 0.25.
    distances = np.array([0.8, 0.5, 0.12, 0.4, 0.9, 0.25, 0.25], dtype=np.float32)
    target_ids = ["t1", "t1", "t1", "t1", "t1", "t3", "t2"]
    image_ids = ["i1", "i2", "i3", "i4", "i5", "i6", "i7"]

    ranked = rank_unique_targets(distances, target_ids, image_ids, top_k=5)
    assert len(ranked) == 3
    assert ranked[0].target_id == "t1"
    assert ranked[0].winning_image_id == "i3"
    assert ranked[0].distance == pytest.approx(0.12)
    # Tie break by target_id ascending -> t2 before t3.
    assert [r.target_id for r in ranked[1:]] == ["t2", "t3"]


def test_decision_boundary_equality_acceptance():
    assert decide("t1", 0.30, 0.30).decision == "match"
    assert decide("t1", 0.30, 0.30).accepted_target_id == "t1"
    assert decide("t1", 0.300001, 0.30).decision == "new"
    assert decide("t1", 0.300001, 0.30).accepted_target_id is None
    assert decide(None, None, 0.30).decision == "new"
    assert similarity_score(0.0) == 1.0
    assert similarity_score(1.0) == 0.0
    assert similarity_score(2.0) == -1.0
