"""Tests for the canonical preprocessing spec."""

from __future__ import annotations

import numpy as np

from core.preprocess import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    preprocess_hash,
    preprocess_pil,
)
from tests.conftest import make_image_bytes


def test_preprocess_shape_dtype_and_hash_stability():
    raw = make_image_bytes((120, 80, 200), size=(100, 60), fmt="JPEG", exif_orientation=6)
    arr = preprocess_pil(raw)
    assert arr.shape == (3, IMAGE_HEIGHT, IMAGE_WIDTH)
    assert arr.dtype == np.float32
    assert np.all(np.isfinite(arr))
    # Normalized values should stay within plausible ImageNet z-score bounds.
    assert float(arr.min()) > -3.0 and float(arr.max()) < 3.0
    assert preprocess_hash() == preprocess_hash()
    assert len(preprocess_hash()) == 64
