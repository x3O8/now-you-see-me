"""Shared pytest fixtures and deterministic test helpers (explicit test injection only)."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core.preprocess import preprocess_hash
from core.similarity import l2_normalize
from service.config import ServiceSettings
from service.main import create_app


def make_image_bytes(
    color: tuple[int, int, int],
    *,
    size: tuple[int, int] = (64, 96),
    fmt: str = "JPEG",
    noise_seed: int = 0,
    exif_orientation: int | None = None,
) -> bytes:
    """Create a valid distinct image in memory."""
    rng = np.random.default_rng(noise_seed)
    arr = np.full((size[1], size[0], 3), color, dtype=np.int16)
    noise = rng.integers(-12, 13, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    save_kwargs = {}
    if fmt == "JPEG":
        save_kwargs["quality"] = 92
        if exif_orientation is not None:
            exif = Image.Exif()
            exif[0x0112] = exif_orientation
            save_kwargs["exif"] = exif.tobytes()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def make_animated_webp_bytes() -> bytes:
    frames = [
        Image.new("RGB", (32, 32), (255, 0, 0)),
        Image.new("RGB", (32, 32), (0, 0, 255)),
    ]
    buf = BytesIO()
    frames[0].save(
        buf,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    return buf.getvalue()


class FixtureEncoder:
    """Deterministic unit-vector test encoder keyed by image RGB mean color.

    Used exclusively inside pytest via explicit dependency injection.
    """

    def __init__(self, model_version: str = "test-fixture-v1", distance_limit: float = 0.25) -> None:
        self.model_version = model_version
        self.distance_limit = distance_limit
        self.model_sha256 = "0" * 64
        self.preprocess_sha256 = preprocess_hash()
        self.embedding_dim = 512

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        rows = []
        for img in images:
            arr = np.asarray(img.resize((8, 8)).convert("RGB"), dtype=np.float32) / 255.0
            mean_rgb = arr.mean(axis=(0, 1))
            vec = np.zeros(self.embedding_dim, dtype=np.float32)
            vec[0] = mean_rgb[0] + 0.01
            vec[1] = mean_rgb[1] + 0.01
            vec[2] = mean_rgb[2] + 0.01
            # Tiny deterministic hash tail so identical images match identically.
            digest = hashlib.sha256(img.resize((16, 16)).tobytes()).digest()
            for i in range(3, 19):
                vec[i] = (digest[i - 3] / 255.0) * 0.05
            rows.append(vec)
        return l2_normalize(np.stack(rows, axis=0))


@pytest.fixture
def temp_service_app(tmp_path: Path):
    settings = ServiceSettings(
        release_dir=tmp_path / "release",
        manifest_path=tmp_path / "release" / "frozen.json",
        db_path=tmp_path / "data" / "cv3.db",
        ort_threads=1,
        max_inference_concurrency=2,
        semaphore_wait_seconds=0.5,
        top_k=5,
    )
    encoder = FixtureEncoder(model_version="test-fixture-v1", distance_limit=0.15)
    app = create_app(settings, encoder=encoder)
    return app, settings, encoder
