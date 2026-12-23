"""HTTP contract tests for POST /targets, POST /identify, GET /health, GET /thumbnails."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from service.config import MAX_FILE_BYTES, ServiceSettings
from service.main import create_app
from tests.conftest import (
    FixtureEncoder,
    make_animated_webp_bytes,
    make_image_bytes,
)


def test_unavailable_model_returns_503_json_error(tmp_path: Path):
    settings = ServiceSettings(
        release_dir=tmp_path / "missing_release",
        manifest_path=tmp_path / "missing_release" / "frozen.json",
        db_path=tmp_path / "data" / "cv3.db",
        ort_threads=1,
        max_inference_concurrency=1,
        semaphore_wait_seconds=0.1,
        top_k=5,
    )
    app = create_app(settings)  # NO encoder injected -> must fail readiness honestly!
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 503
        body = r.json()
        assert body["error_code"] == "service_unavailable"
        assert "request_id" in body and body["request_id"]
        assert "X-Request-ID" in r.headers


def test_empty_gallery_and_full_enrol_identify_restart_flow(tmp_path: Path):
    db_path = tmp_path / "data" / "cv3.db"
    settings = ServiceSettings(
        release_dir=tmp_path / "release",
        manifest_path=tmp_path / "release" / "frozen.json",
        db_path=db_path,
        ort_threads=1,
        max_inference_concurrency=2,
        semaphore_wait_seconds=0.5,
        top_k=5,
    )
    encoder = FixtureEncoder(model_version="fixture-v1", distance_limit=0.15)
    app1 = create_app(settings, encoder=encoder)

    with TestClient(app1) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["target_count"] == 0

        # Empty gallery identify -> new with nulls and prompt.
        probe_bytes = make_image_bytes((220, 30, 30), noise_seed=1)
        empty_id = client.post(
            "/identify", files={"image": ("probe.jpg", probe_bytes, "image/jpeg")}
        )
        assert empty_id.status_code == 200
        data = empty_id.json()
        assert data["decision"] == "new"
        assert data["match"] is None
        assert data["score"] is None
        assert data["distance"] is None
        assert data["nearest"] == []
        assert data["message"]

        # Enrol 6 distinct targets (first one with 2 distinct views).
        colors = [
            (220, 30, 30),
            (30, 200, 30),
            (30, 30, 220),
            (220, 220, 30),
            (200, 40, 200),
            (40, 200, 200),
        ]
        for idx, col in enumerate(colors):
            files = [("images", (f"t{idx}_a.jpg", make_image_bytes(col, noise_seed=idx * 10 + 1), "image/jpeg"))]
            if idx == 0:
                files.append(("images", (f"t{idx}_b.jpg", make_image_bytes(col, noise_seed=idx * 10 + 2), "image/jpeg")))
            resp = client.post("/targets", data={"name": f"Object {idx}"}, files=files)
            assert resp.status_code == 201, resp.text
            assert resp.json()["image_count"] == (2 if idx == 0 else 1)

        # Duplicate name (case-folded) -> 409.
        dup = client.post(
            "/targets",
            data={"name": "  object 0  "},
            files=[("images", ("d.jpg", make_image_bytes((10, 10, 10), noise_seed=99), "image/jpeg"))],
        )
        assert dup.status_code == 409
        assert dup.json()["error_code"] == "duplicate_name"

        # Identify returns 5 UNIQUE targets and accepts matching color!
        res1 = client.post(
            "/identify", files={"image": ("probe.jpg", probe_bytes, "image/jpeg")}
        )
        assert res1.status_code == 200
        body1 = res1.json()
        assert len(body1["nearest"]) == 5
        assert len({c["target_id"] for c in body1["nearest"]}) == 5
        assert body1["decision"] == "match"
        assert body1["match"]["name"] == "Object 0"

        # Thumbnail route works for returned winning image & returns 404 for unknown ID.
        thumb = client.get(body1["nearest"][0]["thumbnail_url"])
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/jpeg"
        assert client.get("/thumbnails/00000000-0000-0000-0000-000000000000").status_code == 404
        assert client.get("/thumbnails/not-a-uuid").status_code == 404

    # Restart simulation: brand new app over the same SQLite DB!
    app2 = create_app(settings, encoder=encoder)
    with TestClient(app2) as client2:
        h2 = client2.get("/health")
        assert h2.status_code == 200
        assert h2.json()["target_count"] == 6
        assert h2.json()["image_count"] == 7

        res2 = client2.post(
            "/identify", files={"image": ("probe.jpg", probe_bytes, "image/jpeg")}
        )
        assert res2.status_code == 200
        body2 = res2.json()
        assert [c["target_id"] for c in body2["nearest"]] == [c["target_id"] for c in body1["nearest"]]
        assert abs(body2["distance"] - body1["distance"]) < 1e-6


def test_http_validation_errors(temp_service_app):
    app, _, _ = temp_service_app
    with TestClient(app) as client:
        valid = make_image_bytes((100, 120, 140), noise_seed=1)

        # 0 files -> 422
        assert client.post("/targets", data={"name": "Zero"}).status_code == 422

        # 6 files -> 422
        six_files = [
            ("images", (f"f{i}.jpg", make_image_bytes((100, 100, 100), noise_seed=i), "image/jpeg"))
            for i in range(6)
        ]
        assert client.post("/targets", data={"name": "Six"}, files=six_files).status_code == 422

        # Empty name & >80 char name -> 422
        assert client.post(
            "/targets", data={"name": "   "}, files=[("images", ("a.jpg", valid, "image/jpeg"))]
        ).status_code == 422
        assert client.post(
            "/targets", data={"name": "x" * 81}, files=[("images", ("a.jpg", valid, "image/jpeg"))]
        ).status_code == 422

        # Duplicate view within single request -> 422
        assert client.post(
            "/targets",
            data={"name": "DupViews"},
            files=[
                ("images", ("a.jpg", valid, "image/jpeg")),
                ("images", ("b.jpg", valid, "image/jpeg")),
            ],
        ).status_code == 422

        # Text renamed as JPEG -> 415
        assert client.post(
            "/targets",
            data={"name": "FakeJpg"},
            files=[("images", ("fake.jpg", b"not an image at all", "image/jpeg"))],
        ).status_code == 415

        # Truncated/corrupt JPEG -> 422
        assert client.post(
            "/targets",
            data={"name": "Corrupt"},
            files=[("images", ("bad.jpg", b"\xff\xd8\xff\xe0truncated", "image/jpeg"))],
        ).status_code == 422

        # Animated WebP -> 422
        assert client.post(
            "/targets",
            data={"name": "Anim"},
            files=[("images", ("anim.webp", make_animated_webp_bytes(), "image/webp"))],
        ).status_code == 422

        # Oversized single file (>5 MiB) -> 413
        big = b"\xff\xd8\xff" + b"0" * (MAX_FILE_BYTES + 10)
        assert client.post(
            "/targets",
            data={"name": "Big"},
            files=[("images", ("big.jpg", big, "image/jpeg"))],
        ).status_code == 413

        # Multiple probes on /identify -> 422
        assert client.post(
            "/identify",
            files=[
                ("image", ("p1.jpg", valid, "image/jpeg")),
                ("image", ("p2.jpg", valid, "image/jpeg")),
            ],
        ).status_code == 422
        # Missing probe -> 422
        assert client.post("/identify").status_code == 422


def test_unexpected_files_cannot_bypass_probe_limit(temp_service_app):
    app, _, _ = temp_service_app
    with TestClient(app) as client:
        photo = ("probe.jpg", make_image_bytes((10, 40, 20)), "image/jpeg")
        response = client.post("/identify", files={"image": photo, "extra": photo})
        assert response.status_code == 422
        assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_slot_wait_yields_to_finishing_requests(temp_service_app):
    import asyncio

    app, settings, _ = temp_service_app
    state = app.state.cv3

    async def simulate_contention():
        for _ in range(settings.max_inference_concurrency):
            assert await state.acquire_slot()
        # A synchronous wait would time out before the event loop can release.
        asyncio.get_running_loop().call_soon(state.semaphore.release)
        assert await state.acquire_slot()
        assert not await state.acquire_slot()
        for _ in range(settings.max_inference_concurrency):
            state.semaphore.release()

    asyncio.run(simulate_contention())
