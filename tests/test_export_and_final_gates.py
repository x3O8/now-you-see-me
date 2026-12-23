"""Tests for bundle hash gates, frozen manifest checks, and safe ZIP extraction."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from core.preprocess import preprocess_hash
from evaluation.final import verify_frozen_manifest
from service.encoder import verify_and_load_bundle
from training.fetch import safe_extract_zip


def test_verify_and_load_bundle_gates(tmp_path: Path):
    rel = tmp_path / "release"
    rel.mkdir()
    weights = rel / "best.onnx"
    weights.write_bytes(b"fake-onnx-payload")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()

    manifest = {
        "active_model": "best",
        "preprocess_hash": preprocess_hash(),
        "models": {
            "best": {
                "model_version": "cv3-test-v1",
                "onnx_file": "best.onnx",
                "onnx_sha256": sha,
                "embedding_dim": 512,
                "distance_limit": 0.35,
            }
        },
    }
    mpath = rel / "frozen.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    # Happy path
    loaded = verify_and_load_bundle(mpath, rel)
    assert loaded.model_version == "cv3-test-v1"
    assert loaded.distance_limit == 0.35

    # Tampered weights -> rejected
    weights.write_bytes(b"tampered!")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        verify_and_load_bundle(mpath, rel)
    weights.write_bytes(b"fake-onnx-payload")

    # Preprocess hash mismatch -> rejected
    bad_prep = dict(manifest)
    bad_prep["preprocess_hash"] = "deadbeef"
    mpath.write_text(json.dumps(bad_prep), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Preprocess"):
        verify_and_load_bundle(mpath, rel)

    # Path traversal in onnx_file -> rejected
    trav = json.loads(json.dumps(manifest))
    trav["models"]["best"]["onnx_file"] = "../evil.onnx"
    mpath.write_text(json.dumps(trav), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Invalid onnx_file"):
        verify_and_load_bundle(mpath, rel)


def test_verify_frozen_manifest_checks_split_digest(tmp_path: Path):
    rel = tmp_path / "release"
    splits = tmp_path / "splits"
    rel.mkdir()
    splits.mkdir()
    onnx = rel / "best.onnx"
    onnx.write_bytes(b"abc")
    sha = hashlib.sha256(b"abc").hexdigest()

    (splits / "manifest.json").write_text(
        json.dumps({"manifest_digest": "digest-1"}), encoding="utf-8"
    )
    mpath = rel / "frozen.json"
    mpath.write_text(
        json.dumps(
            {
                "preprocess_hash": preprocess_hash(),
                "splits_manifest_digest": "digest-2",
                "models": {"best": {"onnx_file": "best.onnx", "onnx_sha256": sha}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Splits manifest digest mismatch"):
        verify_frozen_manifest(mpath, splits)


def test_safe_extract_zip_blocks_html_and_zipslip(tmp_path: Path):
    html_fake = tmp_path / "quota.zip"
    html_fake.write_bytes(b"<!DOCTYPE html><html>Google Drive Quota exceeded</html>")
    with pytest.raises(RuntimeError, match="HTML quota"):
        safe_extract_zip(html_fake, tmp_path / "out1")

    slip = tmp_path / "slip.zip"
    with zipfile.ZipFile(slip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(RuntimeError, match="Unsafe path"):
        safe_extract_zip(slip, tmp_path / "out2")
