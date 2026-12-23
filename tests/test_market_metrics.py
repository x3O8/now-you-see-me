"""Hand-checked Market-1501 retrieval AP & junk removal unit tests (Guide 01 §6.A)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evaluation.market import build_selection_queries_and_gallery, evaluate_market_retrieval
from training.dataset import MarketRecord


def _vec_for_distance(dist: float) -> np.ndarray:
    """Return unit 2-D vector with cosine distance `dist` to [1, 0]."""
    c = 1.0 - dist
    s = float(np.sqrt(max(0.0, 1.0 - c * c)))
    return np.array([c, s], dtype=np.float32)


def test_hand_checked_ap_fixture_and_junk_invariance():
    # Query: PID 1, cam 1, embedding [1, 0].
    q_emb = np.array([[1.0, 0.0]], dtype=np.float32)
    # Gallery after junk removal:
    #   rank 1: distractor 0000 (d=0.10)
    #   rank 2: true PID 1, cam 2 (d=0.20)
    #   rank 3: other identity PID 2, cam 1 (d=0.30)  <-- same camera, DIFFERENT person -> kept!
    #   rank 4: true PID 1, cam 3 (d=0.40)
    # Expected AP = (1/2 + 2/4) / 2 = 0.5, Rank-1 = 0.0.
    base_gallery = [
        (0, 2, "0000_c2s1_0001_00.jpg", 0.10),
        (1, 2, "0001_c2s1_0002_00.jpg", 0.20),
        (2, 1, "0002_c1s1_0003_00.jpg", 0.30),
        (1, 3, "0001_c3s1_0004_00.jpg", 0.40),
    ]
    res_clean = evaluate_market_retrieval(
        query_embeddings=q_emb,
        query_pids=[1],
        query_cams=[1],
        query_filenames=["0001_c1s1_0000_00.jpg"],
        gallery_embeddings=np.stack([_vec_for_distance(g[3]) for g in base_gallery]),
        gallery_pids=[g[0] for g in base_gallery],
        gallery_cams=[g[1] for g in base_gallery],
        gallery_filenames=[g[2] for g in base_gallery],
    )
    assert res_clean["mAP"] == pytest.approx(0.5, abs=1e-6)
    assert res_clean["rank1"] == pytest.approx(0.0, abs=1e-6)

    # Inject EVEN CLOSER same-PID same-camera item (d=0.01) AND junk PID -1 (d=0.00).
    # Results must remain COMPLETELY unchanged!
    dirty_gallery = base_gallery + [
        (1, 1, "0001_c1s1_9999_00.jpg", 0.01),
        (-1, 2, "-1_c2s1_9998_00.jpg", 0.00),
    ]
    res_dirty = evaluate_market_retrieval(
        query_embeddings=q_emb,
        query_pids=[1],
        query_cams=[1],
        query_filenames=["0001_c1s1_0000_00.jpg"],
        gallery_embeddings=np.stack([_vec_for_distance(g[3]) for g in dirty_gallery]),
        gallery_pids=[g[0] for g in dirty_gallery],
        gallery_cams=[g[1] for g in dirty_gallery],
        gallery_filenames=[g[2] for g in dirty_gallery],
    )
    assert res_dirty["mAP"] == pytest.approx(res_clean["mAP"], abs=1e-9)
    assert res_dirty["rank1"] == pytest.approx(res_clean["rank1"], abs=1e-9)
    assert res_dirty["gallery_size_after_junk_removal"] == 5  # -1 removed, same-PID-same-cam filtered per query


def test_selection_query_builder_handles_sparse_and_single_cam_pids():
    recs = [
        # PID 1: only 1 image in c1 and 1 in c2 -> must reduce to 1 query so cross-cam positive remains!
        MarketRecord(Path("a"), "0001_c1s1_0001_00.jpg", 1, 1, 1, 1, 0),
        MarketRecord(Path("b"), "0001_c2s1_0002_00.jpg", 1, 2, 1, 2, 0),
        # PID 2: only 1 camera -> must be skipped!
        MarketRecord(Path("c"), "0002_c1s1_0001_00.jpg", 2, 1, 1, 1, 0),
        MarketRecord(Path("d"), "0002_c1s1_0002_00.jpg", 2, 1, 1, 2, 0),
    ]
    queries, gallery, audit = build_selection_queries_and_gallery(recs)
    assert [q.filename for q in queries] == ["0001_c1s1_0001_00.jpg"]
    assert any(g.filename == "0001_c2s1_0002_00.jpg" for g in gallery)
    assert audit["reduced_pids_count"] == 1
    assert audit["skipped_pids_count"] == 1
