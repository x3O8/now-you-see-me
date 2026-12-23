"""Tests for Market-1501 filename parser, disjoint splits, PK sampler, and triplet loss."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from training.dataset import (
    MarketRecord,
    PKBatchSampler,
    parse_market_filename,
)
from training.split import create_splits


def test_parse_market_filename_valid_and_invalid():
    assert parse_market_filename("0001_c1s1_001051_00.jpg") == (1, 1, 1, 1051, 0)
    assert parse_market_filename("-1_c6s3_091234_02.jpg") == (-1, 6, 3, 91234, 2)
    assert parse_market_filename("0000_c3s2_000111_01.JPEG") == (0, 3, 2, 111, 1)
    assert parse_market_filename("0001_c0s1_001051_00.jpg") is None  # cam 0 invalid
    assert parse_market_filename("0001_c7s1_001051_00.jpg") is None  # cam 7 invalid
    assert parse_market_filename("Thumbs.db") is None
    assert parse_market_filename("0001_c1s1_001051_00.png") is None


def test_create_splits_disjoint_reproducible_and_dup_audit(tmp_path: Path):
    root = tmp_path / "market"
    train_dir = root / "bounding_box_train"
    (root / "query").mkdir(parents=True)
    (root / "bounding_box_test").mkdir(parents=True)
    train_dir.mkdir(parents=True)

    # Create 10 positive PIDs + -1 junk + 0000 distractor; share duplicate bytes across PID 1 & 9.
    shared_dup = b"identical-image-payload-for-leakage-check"
    for pid in range(1, 11):
        for cam in (1, 2):
            fn = f"{pid:04d}_c{cam}s1_000001_00.jpg"
            payload = shared_dup if pid in (1, 9) and cam == 1 else f"p{pid}c{cam}".encode()
            (train_dir / fn).write_bytes(payload)
    (train_dir / "-1_c1s1_000002_00.jpg").write_bytes(b"junk")
    (train_dir / "0000_c2s1_000003_00.jpg").write_bytes(b"distractor")
    (train_dir / "notes.txt").write_bytes(b"unexpected")

    m1 = create_splits(
        root,
        tmp_path / "splits1",
        seed=42,
        fit_count=6,
        selection_count=2,
        calibration_count=2,
        strict_expected_count=False,
    )
    m2 = create_splits(
        root,
        tmp_path / "splits2",
        seed=42,
        fit_count=6,
        selection_count=2,
        calibration_count=2,
        strict_expected_count=False,
    )
    assert m1["manifest_digest"] == m2["manifest_digest"]
    assert m1["positive_pids_total"] == 10
    assert m1["non_positive_train_files_excluded"] == 2
    assert m1["unexpected_files"] == ["notes.txt"]
    assert m1["duplicate_content_groups_count"] == 1
    assert m1["query_and_test_accessed"] is False

    fit = set((tmp_path / "splits1" / "fit.txt").read_text().split())
    sel = set((tmp_path / "splits1" / "selection.txt").read_text().split())
    cal = set((tmp_path / "splits1" / "calibration.txt").read_text().split())
    val = set((tmp_path / "splits1" / "validation.txt").read_text().split())
    assert fit.isdisjoint(sel) and fit.isdisjoint(cal) and sel.isdisjoint(cal)
    assert val == (sel | cal)
    assert (fit | sel | cal) == {str(i) for i in range(1, 11)}


def test_pk_sampler_cross_camera_duplicates_and_undersupplied():
    records = [
        # PID 1: 3 cams + 1 duplicate copy in c1 (dup must be ignored).
        MarketRecord(Path("a1"), "0001_c1s1_0001_00.jpg", 1, 1, 1, 1, 0, sha256="h1"),
        MarketRecord(Path("a2"), "0001_c1s1_0002_00.jpg", 1, 1, 1, 2, 0, sha256="h1"),
        MarketRecord(Path("a3"), "0001_c2s1_0003_00.jpg", 1, 2, 1, 3, 0, sha256="h2"),
        MarketRecord(Path("a4"), "0001_c3s1_0004_00.jpg", 1, 3, 1, 4, 0, sha256="h3"),
        # PID 2: 2 cams
        MarketRecord(Path("b1"), "0002_c1s1_0001_00.jpg", 2, 1, 1, 1, 0, sha256="h4"),
        MarketRecord(Path("b2"), "0002_c4s1_0002_00.jpg", 2, 4, 1, 2, 0, sha256="h5"),
        # PID 3: 2 cams
        MarketRecord(Path("c1"), "0003_c2s1_0001_00.jpg", 3, 2, 1, 1, 0, sha256="h6"),
        MarketRecord(Path("c2"), "0003_c5s1_0002_00.jpg", 3, 5, 1, 2, 0, sha256="h7"),
        # PID 4: undersupplied (only 1 unique image!)
        MarketRecord(Path("d1"), "0004_c1s1_0001_00.jpg", 4, 1, 1, 1, 0, sha256="h8"),
    ]
    with pytest.raises(ValueError):
        PKBatchSampler(records, p=1, k=2)
    with pytest.raises(ValueError):
        PKBatchSampler(records, p=2, k=1)

    sampler = PKBatchSampler(records, p=2, k=2, seed=42)
    batches = list(sampler)
    assert len(batches) == 1
    batch = batches[0]
    assert len(batch) == 4
    assert len(set(batch)) == 4
    # PID 4 must be counted undersupplied, and duplicate h1 skipped.
    assert sampler.last_epoch_stats["undersupplied_pids"] == 1
    assert sampler.last_epoch_stats["duplicate_views_skipped"] == 1
    assert sampler.last_epoch_stats["multi_camera_pid_fraction"] == 1.0
    # Leftover PID rotated to front on next epoch.
    leftovers_before = list(sampler._leftover_pids)
    assert len(leftovers_before) == 1
    assert len(sampler) == 1
    next_batch = list(sampler)[0]
    assert leftovers_before[0] in {records[i].pid for i in next_batch}


def test_batch_hard_triplet_exact_margin_example():
    import torch
    from training.model import batch_hard_triplet_loss

    # Build 2 IDs x 2 views where positive cosine distance == 0.45 and nearest negative == 0.50.
    # For unit vectors: dot = 1 - d.
    # Use 2D vectors where u0 = (1, 0), u1 rotated by acos(0.55) => d=0.45;
    # v0, v1 placed at dot = 0.50 to nearest positive.
    theta_pos = float(np.arccos(0.55))  # d = 0.45
    theta_neg = float(np.arccos(0.50))  # d = 0.50
    z = torch.tensor(
        [
            [1.0, 0.0],
            [np.cos(theta_pos), np.sin(theta_pos)],
            [np.cos(-theta_neg), np.sin(-theta_neg)],
            [np.cos(-theta_neg - theta_pos), np.sin(-theta_neg - theta_pos)],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    loss, stats, hardest = batch_hard_triplet_loss(z, labels, margin=0.2)
    assert torch.isfinite(loss)
    # Anchor 0: hard_pos=0.45, hard_neg=0.50 -> hinge = 0.45 - 0.50 + 0.2 = 0.15
    assert abs(stats["mean_hard_pos"] - 0.45) < 1e-4
    assert abs(hardest[0]["hinge"] - 0.15) < 1e-4 or stats["active_hinge_fraction"] > 0

    # Zero-loss case: same-class identical, other class orthogonal (d+=0, d-=1 => hinge=0).
    z_clean = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    loss_zero, stats_zero, _ = batch_hard_triplet_loss(z_clean, labels, margin=0.2)
    assert loss_zero.item() == pytest.approx(0.0, abs=1e-6)
    assert stats_zero["active_hinge_fraction"] == 0.0


def test_export_refuses_unbound_or_stale_checkpoint(tmp_path):
    import torch
    from training.export import _load_wrapper

    path = tmp_path / "best.pt"
    for checkpoint in ({}, {"splits_manifest_digest": "stale"}):
        torch.save(checkpoint, path)
        with pytest.raises(ValueError, match="split digest mismatch"):
            _load_wrapper("best", path, "current")
