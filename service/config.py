"""Centralized service limits and environment-driven paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

EMBEDDING_DIM = 512
VECTOR_BYTES = EMBEDDING_DIM * 4  # 2,048 bytes little-endian float32

MAX_NAME_LEN = 80
MIN_NAME_LEN = 1
MIN_IMAGES_PER_TARGET = 1
MAX_IMAGES_PER_TARGET = 5
TOP_K_DEFAULT = 5

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB per uploaded file
MAX_MULTIPART_BYTES = 27 * 1024 * 1024  # 27 MiB total request body
MAX_IMAGE_PIXELS = 16_000_000  # 16 megapixels decoded limit
THUMBNAIL_MAX_SIDE = 256

SQLITE_BUSY_TIMEOUT_MS = 5000


@dataclass(frozen=True)
class ServiceSettings:
    release_dir: Path
    manifest_path: Path
    db_path: Path
    ort_threads: int
    max_inference_concurrency: int
    semaphore_wait_seconds: float
    top_k: int

    @classmethod
    def from_env(cls) -> "ServiceSettings":
        release_dir = Path(os.getenv("CV3_RELEASE_DIR", "/app/release"))
        manifest_path = Path(
            os.getenv("CV3_FROZEN_MANIFEST", str(release_dir / "frozen.json"))
        )
        db_path = Path(os.getenv("CV3_DB_PATH", "/data/cv3.db"))
        ort_threads = max(1, int(os.getenv("CV3_ORT_THREADS", "2")))
        max_conc = max(1, int(os.getenv("CV3_MAX_CONCURRENCY", "2")))
        wait_s = max(0.05, float(os.getenv("CV3_SEMAPHORE_WAIT_SEC", "0.5")))
        top_k = max(1, int(os.getenv("CV3_TOP_K", str(TOP_K_DEFAULT))))
        return cls(
            release_dir=release_dir,
            manifest_path=manifest_path,
            db_path=db_path,
            ort_threads=ort_threads,
            max_inference_concurrency=max_conc,
            semaphore_wait_seconds=wait_s,
            top_k=top_k,
        )
