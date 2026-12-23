"""Strict input validation, bounded decoding, metadata stripping, and thumbnailing."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import warnings
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps

from service.config import (
    MAX_FILE_BYTES,
    MAX_IMAGE_PIXELS,
    MAX_NAME_LEN,
    MIN_NAME_LEN,
    THUMBNAIL_MAX_SIDE,
)

# Restrict Pillow globally against decompression bombs.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


class ValidationFailure(Exception):
    """Typed HTTP validation error mapped cleanly to JSON error envelope."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        field: str | None,
        message: str,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.field = field
        self.message = message


@dataclass(frozen=True)
class SanitizedImage:
    """Validated, metadata-stripped RGB image and derived assets."""

    rgb_image: Image.Image
    raw_sha256: str
    pixel_sha256: str
    clean_jpeg_bytes: bytes
    thumbnail_bytes: bytes


def validate_and_normalize_name(raw_name: str | None) -> tuple[str, str]:
    """Trim, Unicode NFC normalize, enforce 1..80 chars, and produce casefold key."""
    if raw_name is None:
        raise ValidationFailure(422, "invalid_name", "name", "Target name is required.")
    normalized = unicodedata.normalize("NFC", raw_name).strip()
    # Reject control characters (C0/C1/DEL).
    if any(unicodedata.category(ch) == "Cc" for ch in normalized):
        raise ValidationFailure(
            422, "invalid_name", "name", "Target name must not contain control characters."
        )
    if len(normalized) < MIN_NAME_LEN or len(normalized) > MAX_NAME_LEN:
        raise ValidationFailure(
            422,
            "invalid_name",
            "name",
            f"Target name must be between {MIN_NAME_LEN} and {MAX_NAME_LEN} characters.",
        )
    name_key = normalized.casefold()
    return normalized, name_key


def _sniff_allowed_format(data: bytes) -> str | None:
    """Check actual magic bytes for JPEG, PNG, or WebP."""
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _strip_metadata_rgb(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation and reconstruct clean RGB image with zero metadata."""
    oriented = ImageOps.exif_transpose(img)
    rgb = oriented.convert("RGB")
    clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    return clean


def _encode_jpeg(img: Image.Image, quality: int) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _make_thumbnail(rgb: Image.Image) -> bytes:
    thumb = rgb.copy()
    thumb.thumbnail((THUMBNAIL_MAX_SIDE, THUMBNAIL_MAX_SIDE), Image.Resampling.BILINEAR)
    return _encode_jpeg(thumb, quality=82)


def decode_and_sanitize_image(data: bytes, field: str) -> SanitizedImage:
    """Validate format, size, pixel cap, animation, integrity, and strip metadata."""
    if not data:
        raise ValidationFailure(422, "empty_image", field, "Uploaded image file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ValidationFailure(
            413,
            "file_too_large",
            field,
            f"Image exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MiB per-file limit.",
        )

    sniffed = _sniff_allowed_format(data)
    if sniffed is None:
        raise ValidationFailure(
            415,
            "unsupported_media_type",
            field,
            "Only valid JPEG, PNG, and WebP images are supported.",
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as img:
                fmt = (img.format or "").upper()
                if fmt not in ALLOWED_FORMATS or fmt != sniffed:
                    raise ValidationFailure(
                        415,
                        "unsupported_media_type",
                        field,
                        "Only valid JPEG, PNG, and WebP images are supported.",
                    )
                width, height = img.size
                if width <= 0 or height <= 0:
                    raise ValidationFailure(
                        422, "invalid_image", field, "Image has invalid dimensions."
                    )
                if width * height > MAX_IMAGE_PIXELS:
                    raise ValidationFailure(
                        422,
                        "image_too_many_pixels",
                        field,
                        f"Decoded image exceeds the {MAX_IMAGE_PIXELS // 1_000_000} megapixel limit.",
                    )
                if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
                    raise ValidationFailure(
                        422,
                        "animated_image_rejected",
                        field,
                        "Animated images are not supported. Upload a still photo.",
                    )
                img.load()
                clean_rgb = _strip_metadata_rgb(img)
    except ValidationFailure:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ValidationFailure(
            422,
            "image_too_many_pixels",
            field,
            f"Decoded image exceeds the {MAX_IMAGE_PIXELS // 1_000_000} megapixel limit.",
        )
    except Exception:
        raise ValidationFailure(
            422,
            "corrupt_image",
            field,
            "Uploaded file could not be decoded as a complete image.",
        )

    raw_sha = hashlib.sha256(data).hexdigest()
    pix_sha = hashlib.sha256(
        f"{clean_rgb.size[0]}x{clean_rgb.size[1]}:".encode("ascii") + clean_rgb.tobytes()
    ).hexdigest()
    clean_bytes = _encode_jpeg(clean_rgb, quality=92)
    thumb_bytes = _make_thumbnail(clean_rgb)

    return SanitizedImage(
        rgb_image=clean_rgb,
        raw_sha256=raw_sha,
        pixel_sha256=pix_sha,
        clean_jpeg_bytes=clean_bytes,
        thumbnail_bytes=thumb_bytes,
    )


def validate_image_id(image_id: str) -> str:
    """Restrict thumbnail lookup ID strictly to generated UUIDv4 format."""
    if not UUID_RE.match(image_id):
        raise ValidationFailure(404, "not_found", "image_id", "Thumbnail not found.")
    return image_id.lower()
