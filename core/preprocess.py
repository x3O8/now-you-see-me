"""Single preprocessing specification shared across training eval, export, and serving.

Matches Guide 01 §5:
- Apply EXIF orientation
- Decode as RGB
- Resize bilinearly with fixed Pillow antialias settings to height 256 x width 128
- Convert to float32 CHW in [0, 1]
- Normalize with ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225)
"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 128
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD_ARR = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

PREPROCESS_SPEC: dict[str, Any] = {
    "version": "cv3-r18-prep-v1",
    "exif_transpose": True,
    "color_mode": "RGB",
    "resize_height": IMAGE_HEIGHT,
    "resize_width": IMAGE_WIDTH,
    "interpolation": "PIL.Image.Resampling.BILINEAR",
    "antialias": True,
    "dtype": "float32",
    "layout": "CHW",
    "scale": "1/255.0",
    "mean": list(IMAGENET_MEAN),
    "std": list(IMAGENET_STD),
    "note": "Fixed pedestrian aspect 256x128 (H x W). Distortion risk for wide objects.",
}


def preprocess_hash(spec: dict[str, Any] | None = None) -> str:
    """Return deterministic SHA-256 hex digest of the canonical preprocessing spec."""
    payload = json.dumps(spec or PREPROCESS_SPEC, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_oriented_rgb(source: str | Path | bytes | Image.Image) -> Image.Image:
    """Load an image, apply EXIF orientation, and return a detached RGB PIL image."""
    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source)
        return img.convert("RGB").copy()
    if isinstance(source, (bytes, bytearray, memoryview)):
        with Image.open(BytesIO(bytes(source))) as opened:
            opened.load()
            oriented = ImageOps.exif_transpose(opened)
            return oriented.convert("RGB").copy()
    with Image.open(source) as opened:
        opened.load()
        oriented = ImageOps.exif_transpose(opened)
        return oriented.convert("RGB").copy()


def resize_rgb(img: Image.Image) -> Image.Image:
    """Resize RGB PIL image to (width=128, height=256) with bilinear resampling."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size == (IMAGE_WIDTH, IMAGE_HEIGHT):
        return img
    return img.resize((IMAGE_WIDTH, IMAGE_HEIGHT), resample=Image.Resampling.BILINEAR)


def rgb_to_normalized_chw(img: Image.Image) -> np.ndarray:
    """Convert an already-resized 256x128 RGB PIL image to float32 CHW tensor."""
    if img.size != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise ValueError(
            f"Expected image size {(IMAGE_WIDTH, IMAGE_HEIGHT)}, got {img.size}"
        )
    arr = np.asarray(img, dtype=np.float32) / np.float32(255.0)
    chw = np.transpose(arr, (2, 0, 1))
    norm = (chw - _MEAN_ARR) / _STD_ARR
    return np.ascontiguousarray(norm, dtype=np.float32)


def preprocess_pil(source: str | Path | bytes | Image.Image) -> np.ndarray:
    """End-to-end evaluation preprocessing returning float32 array of shape (3, 256, 128)."""
    rgb = load_oriented_rgb(source)
    resized = resize_rgb(rgb)
    return rgb_to_normalized_chw(resized)


def preprocess_batch(sources: list[str | Path | bytes | Image.Image]) -> np.ndarray:
    """Preprocess a list of images into a contiguous float32 batch (N, 3, 256, 128)."""
    if not sources:
        return np.empty((0, 3, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)
    return np.ascontiguousarray(
        np.stack([preprocess_pil(s) for s in sources], axis=0),
        dtype=np.float32,
    )
