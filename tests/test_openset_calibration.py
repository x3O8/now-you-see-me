"""Tests for open-set episode builders, outcomes math, threshold sweep, and bootstrap CIs."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.calibrate import REJECT_ALL_SENTINEL, select_threshold
from evaluation.openset import (
    ScoredProbe,
    bootstrap_outcomes,
    build_calibration_episode,
    build_official_open_episode,
    compute_outcomes,
)
from training.dataset import MarketRecord


def test_open_set_debugging_example_at_tau_030():
    # Exact Guide 01 §6.C debugging example:
    # tau=0.30: stranger d=0.29 falsely accepted; known d=0.31 rejected;
    # known d=0.20 wrong ID misidentified; known d=0.30 correct accepted.
    scored = [
        ScoredProbe("s1.jpg", 99, 1, True, "0001", 0.29),
        ScoredProbe("k1.jpg", 1, 1, False, "0001", 0.31),
        ScoredProbe("k2.jpg", 2, 1, False, "0003", 0.20),
        ScoredProbe("k3.jpg", 3, 1, False, "0003", 0.30),
    ]
    out = compute_outcomes(scored, 0.30)
    assert out["strangers_accepted_count"] == 1
    assert out["strangers_total"] == 1
    assert out["known_rejected_count"] == 1
    assert out["known_misidentified_count"] == 1
    assert out["correct_identification_count"] == 1
    assert out["known_total"] == 3
    assert out["review_queue_false_links"] == 2
    assert (
        out["known_rejected_rate"]
        + out["known_misidentified_rate"]
        + out["correct_identification_rate"]
    ) == pytest.approx(1.0)


def test_select_threshold_respects_budget_and_sentinel_fallback():
    # Case 1: clean separation -> picks smallest tau maximizing correct known under 5%.
    scored_good = [
        ScoredProbe("k1", 1, 1, False, "0001", 0.15),
        ScoredProbe("k2", 2, 1, False, "0002", 0.22),
        ScoredProbe("s1", 91, 1, True, "0001", 0.50),
    ]
    best, curve, fallback = select_threshold(scored_good, budget=0.05)
    assert not fallback
    assert best["threshold"] == pytest.approx(0.22)
    assert best["correct_identification_count"] == 2
    assert best["strangers_accepted_count"] == 0
    assert curve[0]["threshold"] == REJECT_ALL_SENTINEL

    # Case 2: stranger closer than every known probe -> conservative reject-all fallback!
    scored_bad = [
        ScoredProbe("s1", 91, 1, True, "0001", 0.05),
        ScoredProbe("k1", 1, 1, False, "0001", 0.20),
    ]
    best_fb, _, fallback_used = select_threshold(scored_bad, budget=0.05)
    assert fallback_used is True
    assert best_fb["threshold"] == REJECT_ALL_SENTINEL
    assert best_fb["correct_identification_count"] == 0


def test_calibration_and_official_open_episodes_and_bootstrap():
    recs = []
    for pid in range(1, 13):
        for cam in (1, 2, 3):
            for idx in (1, 2):
                recs.append(
                    MarketRecord(
                        Path(f"{pid}_{cam}_{idx}.jpg"),
                        f"{pid:04d}_c{cam}s1_{idx:04d}_00.jpg",
                        pid,
                        cam,
                        1,
                        idx,
                        0,
                    )
                )
    ep = build_calibration_episode(recs, views_per_target=3, seed=43)
    assert ep.audit["eligible_pids"] == 12
    assert ep.audit["hidden_stranger_pids"] == 4
    assert ep.audit["retained_known_pids"] == 8
    hidden_set = set(ep.hidden_pids)
    for cam, g_items in ep.galleries_by_cam.items():
        # No hidden ID and no probe-camera view may appear in this camera's gallery.
        assert all(g.pid not in hidden_set for g in g_items)
        assert all(g.camera != cam for g in g_items)

    # Official open episode with matched-size cap.
    q_recs = [r for r in recs if r.frame == 1]
    g_recs = [r for r in recs if r.frame == 2] + [
        MarketRecord(Path("j.jpg"), "-1_c1s1_0009_00.jpg", -1, 1, 1, 9, 0),
        MarketRecord(Path("d.jpg"), "0000_c2s1_0009_00.jpg", 0, 2, 1, 9, 0),
    ]
    ep_off = build_official_open_episode(
        q_recs,
        g_recs,
        views_per_target=3,
        seed=44,
        hide_count=4,
        matched_size_per_cam={"c1": {"unique_targets": 3, "gallery_images": 6}},
    )
    assert ep_off.audit["gallery_counts_by_probe_cam"]["c1"]["unique_targets"] <= 3
    for g_items in ep_off.galleries_by_cam.values():
        assert all(g.pid > 0 for g in g_items)

    ci = bootstrap_outcomes(
        [
            ScoredProbe("s1", 91, 1, True, "0001", 0.5),
            ScoredProbe("s2", 92, 1, True, "0001", 0.1),
            ScoredProbe("k1", 1, 1, False, "0001", 0.1),
            ScoredProbe("k2", 2, 1, False, "0002", 0.4),
        ],
        tau=0.25,
        n_bootstrap=200,
        seed=42,
    )
    lo, hi = ci["strangers_accepted_rate_ci95"]
    assert 0.0 <= lo <= hi <= 1.0
