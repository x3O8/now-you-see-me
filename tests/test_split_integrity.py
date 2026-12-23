"""Regression tests for sealed evaluation and invalid calibration populations."""

import hashlib
import json

import pytest

from core.preprocess import preprocess_hash
from evaluation.calibrate import select_threshold
from evaluation.final import verify_frozen_manifest
from evaluation.openset import ScoredProbe
from training.split import create_splits, load_pid_list, verify_splits


@pytest.fixture
def split_dir(tmp_path):
    train = tmp_path / "bounding_box_train"
    train.mkdir()
    (tmp_path / "query").mkdir()
    (tmp_path / "bounding_box_test").mkdir()
    for pid in range(1, 752):
        (train / f"{pid:04d}_c1s1_000001_00.jpg").write_bytes(str(pid).encode())
    root = tmp_path / "splits"
    create_splits(tmp_path, root)
    return root


def test_frozen_release_checks_files_even_with_unchanged_manifest(split_dir):
    data = verify_splits(split_dir)
    model = split_dir / "test.onnx"
    model.write_bytes(b"dummy model")
    frozen = split_dir / "frozen.json"
    frozen.write_text(json.dumps({
        "preprocess_hash": preprocess_hash(),
        "splits_manifest_digest": data["manifest_digest"],
        "splits_calibration_sha256": data["file_sha256"]["calibration.txt"],
        "models": {"test": {"onnx_file": model.name,
                            "onnx_sha256": hashlib.sha256(model.read_bytes()).hexdigest()}},
    }))
    verify_frozen_manifest(frozen, split_dir)
    with (split_dir / "calibration.txt").open("a") as f:
        f.write("\n")
    with pytest.raises(RuntimeError, match="digest mismatch"):
        verify_frozen_manifest(frozen, split_dir)


def test_duplicate_bytes_across_partitions_stop_pipeline(split_dir):
    train = split_dir.parent / "bounding_box_train"
    for name in ("fit", "calibration"):
        pid = load_pid_list(split_dir / f"{name}.txt")[0]
        (train / f"{pid:04d}_c1s1_000001_00.jpg").write_bytes(b"duplicate")
    create_splits(split_dir.parent, split_dir)
    with pytest.raises(RuntimeError, match="Duplicate image"):
        verify_splits(split_dir)


def test_threshold_rejects_missing_population_or_invalid_distance():
    known = ScoredProbe("a", 1, 1, False, "0001", 0.12)
    stranger = ScoredProbe("b", 2, 1, True, "0001", float("nan"))
    for probes in ([], [known], [stranger], [known, stranger]):
        with pytest.raises(ValueError):
            select_threshold(probes)
