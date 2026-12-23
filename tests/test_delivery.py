"""Offline regression checks for release assembly, samples and benchmarking."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation import bench
from release import fetch_weights
from training.fetch import _download_gdrive, OFFICIAL_MARKET_GDRIVE_ID


def test_prepare_release(tmp_path, monkeypatch):
    model = b"fixture"
    entry = {"onnx_file": "best.onnx", "onnx_sha256": hashlib.sha256(model).hexdigest()}
    manifest = tmp_path / "frozen.json"

    def save():
        manifest.write_text(json.dumps({"active_model": "best", "models": {"best": entry}}))

    save()
    with pytest.raises(RuntimeError, match="download_url"):
        fetch_weights.prepare_release(tmp_path)
    entry["download_url"] = "https://example.org/best.onnx"
    save()
    calls = []

    def retrieve(url, dest):
        calls.append(url)
        Path(dest).write_bytes(model)

    monkeypatch.setattr(fetch_weights.urllib.request, "urlretrieve", retrieve)
    assert fetch_weights.prepare_release(tmp_path) == 0
    assert fetch_weights.prepare_release(tmp_path) == 0
    assert calls == [entry["download_url"]]
    (tmp_path / "best.onnx").write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        fetch_weights.prepare_release(tmp_path)


def test_official_download_uses_current_gdown_signature(tmp_path, monkeypatch):
    import gdown

    def download(*, url, output, quiet):
        assert OFFICIAL_MARKET_GDRIVE_ID in url and "resourcekey=" in url
        Path(output).write_bytes(b"fixture")
        return output

    monkeypatch.setattr(gdown, "download", download)
    _download_gdrive(OFFICIAL_MARKET_GDRIVE_ID, tmp_path / "archive.zip")


def test_failed_requests_are_excluded(monkeypatch):
    from contextlib import nullcontext
    client = SimpleNamespace(post=lambda *a, **kw: SimpleNamespace(status_code=503))
    monkeypatch.setattr(bench.httpx, "Client", lambda **kw: nullcontext(client))
    row, = bench.bench_http("http://test", warmup=0, requests_count=2, concurrency_levels=[1])
    assert row["successful_requests"] == row["req_per_sec"] == 0
    assert row["http_p95_ms"] is None
    assert row["status_counts"] == {503: 2}


def test_kaggle_bundle_is_current_and_separates_private_images(tmp_path, monkeypatch):
    import zipfile
    from scripts import build_kaggle_bundle as builder
    from kaggle import cv3_kaggle_pipeline as pipeline

    sources = builder._collect_sources()
    assert pipeline.REPO_SOURCES == sources
    notebook = json.loads((builder.ROOT / "kaggle/cv3_kaggle_notebook.ipynb").read_text(encoding="utf-8"))
    assert notebook == builder._build_notebook(sources)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<kaggle>", "exec")
    monkeypatch.setattr(pipeline, "WORK_DIR", tmp_path)
    for key in ["REPORTS_DIR", "RELEASE_DIR", "SPLITS_DIR", "REVIEW_DIR"]:
        folder = tmp_path / key
        folder.mkdir()
        monkeypatch.setattr(pipeline, key, folder)
    (pipeline.REPORTS_DIR / "results.json").write_text("{}")
    (pipeline.REPORTS_DIR / "photo.jpg").write_bytes(b"private")
    (pipeline.REVIEW_DIR / "error.png").write_bytes(b"private")
    public, private = pipeline.package_outputs()
    with zipfile.ZipFile(public) as z:
        assert z.namelist() == ["reports/results.json"]
    with zipfile.ZipFile(private) as z:
        assert z.namelist() == ["error.png"]
