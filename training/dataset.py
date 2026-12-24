"""Market-1501 filename parsing, inventory, dedup checks, and P*K cross-camera sampler."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageOps

# Guide 01 §4.2: parse Market-1501 JPEG basenames matching ^(-?[0-9]+)_c([1-6])
# followed by sequence, frame, and bbox index fields.
# Note: Official Market-1501-v15.09.15 query (6 files) and bounding_box_test (18 files)
# include a known double ".jpg.jpg" extension quirk (e.g. PID 1488).
MARKET_FILENAME_RE = re.compile(
    r"^(-?[0-9]+)_c([1-6])s([0-9]+)_([0-9]+)_([0-9]+)(?:\.jpg)?\.jpe?g$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MarketRecord:
    """Single parsed Market-1501 image entry."""

    path: Path
    filename: str
    pid: int
    camera: int
    sequence: int
    frame: int
    box_idx: int
    sha256: str | None = None


def parse_market_filename(filename: str) -> tuple[int, int, int, int, int] | None:
    """Parse basename into (pid, camera, sequence, frame, box_idx) or None if unexpected."""
    name = Path(filename).name
    match = MARKET_FILENAME_RE.match(name)
    if not match:
        return None
    pid = int(match.group(1))
    camera = int(match.group(2))
    sequence = int(match.group(3))
    frame = int(match.group(4))
    box_idx = int(match.group(5))
    return pid, camera, sequence, frame, box_idx


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_readable_image(path: Path) -> bool:
    """Return True iff the file decodes cleanly as a valid image."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        return False


def inventory_directory(
    directory: str | Path,
    *,
    compute_sha256: bool = True,
    verify_images: bool = False,
) -> tuple[list[MarketRecord], list[str], list[str], dict[str, list[str]]]:
    """Scan a Market-1501 split directory without touching gt_bbox or multi-query extras.

    Returns:
        (valid_records, unexpected_files, corrupt_files, duplicate_groups_by_sha256)
    """
    folder = Path(directory)
    if not folder.is_dir():
        raise FileNotFoundError(f"Market-1501 directory not found: {folder}")

    records: list[MarketRecord] = []
    unexpected: list[str] = []
    corrupt: list[str] = []
    by_hash: dict[str, list[str]] = defaultdict(list)

    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            unexpected.append(entry.name)
            continue
        parsed = parse_market_filename(entry.name)
        if parsed is None:
            unexpected.append(entry.name)
            continue
        if verify_images and not verify_readable_image(entry):
            corrupt.append(entry.name)
            continue
        digest = sha256_file(entry) if compute_sha256 else None
        if digest is not None:
            by_hash[digest].append(entry.name)
        pid, cam, seq, frame, box_idx = parsed
        records.append(
            MarketRecord(
                path=entry,
                filename=entry.name,
                pid=pid,
                camera=cam,
                sequence=seq,
                frame=frame,
                box_idx=box_idx,
                sha256=digest,
            )
        )

    duplicates = {k: v for k, v in by_hash.items() if len(v) > 1}
    return records, unexpected, corrupt, duplicates


def resolve_market_root(root: str | Path) -> Path:
    """Resolve a Market-1501 directory containing bounding_box_train/query/bounding_box_test."""
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"Market-1501 root does not exist: {base}")

    required = {"bounding_box_train", "query", "bounding_box_test"}
    if required.issubset({p.name for p in base.iterdir() if p.is_dir()}):
        return base

    # Search nested folders (common in Kaggle datasets and extracted ZIPs).
    for candidate in sorted(base.rglob("bounding_box_train")):
        parent = candidate.parent
        if parent.is_dir() and required.issubset(
            {p.name for p in parent.iterdir() if p.is_dir()}
        ):
            return parent

    raise FileNotFoundError(
        f"Could not find bounding_box_train, query, and bounding_box_test under {base}."
    )


def deduplicate_records_by_content(records: list[MarketRecord]) -> list[MarketRecord]:
    """Return records retaining the first sorted filename per unique SHA-256 content."""
    seen: set[str] = set()
    unique: list[MarketRecord] = []
    for rec in sorted(records, key=lambda r: r.filename):
        key = rec.sha256 if rec.sha256 is not None else f"path::{rec.filename}"
        if key in seen:
            continue
        seen.add(key)
        unique.append(rec)
    return unique


class PKBatchSampler:
    """Cross-camera P x K sampler with duplicate avoidance, leftover rotation, and audit stats.

    Guide 01 §5:
    - Shuffle fitting IDs, select P distinct IDs per batch
    - Choose K distinct images per ID from different cameras first
    - Fill remaining views from other distinct images of that PID
    - Avoid using identical copies as positive evidence
    - Skip and count undersupplied IDs; rotate leftovers across epochs
    - Verify P >= 2 and K >= 2
    """

    def __init__(
        self,
        records: list[MarketRecord],
        p: int = 8,
        k: int = 4,
        seed: int = 42,
        passes_per_epoch: int = 1,
    ) -> None:
        if p < 2 or k < 2:
            raise ValueError(f"PKBatchSampler requires p >= 2 and k >= 2, got p={p}, k={k}.")
        if passes_per_epoch < 1:
            raise ValueError(f"passes_per_epoch must be >= 1, got {passes_per_epoch}.")
        self.p = int(p)
        self.k = int(k)
        self.passes_per_epoch = int(passes_per_epoch)
        self.rng = np.random.default_rng(seed)
        self.records = list(records)

        # Group record indices per PID, deduplicating identical file content within a PID.
        pid_to_indices: dict[int, list[int]] = defaultdict(list)
        pid_seen_hash: dict[int, set[str]] = defaultdict(set)
        duplicate_skipped = 0
        for idx, rec in enumerate(self.records):
            content_key = rec.sha256 if rec.sha256 is not None else rec.filename
            if content_key in pid_seen_hash[rec.pid]:
                duplicate_skipped += 1
                continue
            pid_seen_hash[rec.pid].add(content_key)
            pid_to_indices[rec.pid].append(idx)

        self.duplicate_views_skipped = duplicate_skipped
        self.eligible_pid_to_indices: dict[int, list[int]] = {}
        self.undersupplied_pids: list[int] = []
        for pid in sorted(pid_to_indices):
            idxs = pid_to_indices[pid]
            if len(idxs) >= self.k:
                self.eligible_pid_to_indices[pid] = idxs
            else:
                self.undersupplied_pids.append(pid)

        if len(self.eligible_pid_to_indices) < 2:
            raise ValueError(
                f"Need at least 2 eligible PIDs with >= {self.k} unique views; "
                f"found {len(self.eligible_pid_to_indices)}."
            )
        if self.p > len(self.eligible_pid_to_indices):
            self.p = len(self.eligible_pid_to_indices)

        self._leftover_pids: list[int] = []
        self.last_epoch_stats: dict[str, int | float] = {}

    def _sample_views_for_pid(self, pid: int) -> tuple[list[int], int]:
        """Select K distinct indices prioritizing distinct cameras first.

        Returns (selected_indices, unique_cameras_count).
        """
        idxs = self.eligible_pid_to_indices[pid]
        by_cam: dict[int, list[int]] = defaultdict(list)
        for i in idxs:
            by_cam[self.records[i].camera].append(i)

        cams = list(by_cam.keys())
        self.rng.shuffle(cams)

        selected: list[int] = []
        remaining: list[int] = []
        for cam in cams:
            cam_idxs = list(by_cam[cam])
            self.rng.shuffle(cam_idxs)
            if len(selected) < self.k:
                selected.append(cam_idxs[0])
                remaining.extend(cam_idxs[1:])
            else:
                remaining.extend(cam_idxs)

        if len(selected) < self.k:
            self.rng.shuffle(remaining)
            needed = self.k - len(selected)
            selected.extend(remaining[:needed])

        unique_cams = len({self.records[i].camera for i in selected})
        return selected, unique_cams

    def __len__(self) -> int:
        # Leftovers are reordered, never added to the eligible identity set.
        return (len(self.eligible_pid_to_indices) // self.p) * self.passes_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        unique_cam_totals = 0
        pid_draws = 0
        multi_cam_draws = 0
        num_batches = 0

        for _ in range(self.passes_per_epoch):
            pids = sorted(self.eligible_pid_to_indices.keys())
            self.rng.shuffle(pids)

            # Rotate leftover PIDs from previous pass/epoch to the front (deduplicated).
            leftover_set = set(self._leftover_pids)
            ordered = list(self._leftover_pids) + [p for p in pids if p not in leftover_set]
            pass_batches = len(ordered) // self.p
            used = ordered[: pass_batches * self.p]
            self._leftover_pids = ordered[pass_batches * self.p :]

            for b in range(pass_batches):
                batch_pids = used[b * self.p : (b + 1) * self.p]
                batch_indices: list[int] = []
                for pid in batch_pids:
                    views, u_cams = self._sample_views_for_pid(pid)
                    batch_indices.extend(views)
                    unique_cam_totals += u_cams
                    pid_draws += 1
                    if u_cams >= 2:
                        multi_cam_draws += 1
                num_batches += 1
                yield batch_indices

        self.last_epoch_stats = {
            "p": self.p,
            "k": self.k,
            "passes_per_epoch": self.passes_per_epoch,
            "eligible_pids": len(self.eligible_pid_to_indices),
            "undersupplied_pids": len(self.undersupplied_pids),
            "duplicate_views_skipped": self.duplicate_views_skipped,
            "leftover_pids_rotated": len(self._leftover_pids),
            "batches": num_batches,
            "mean_unique_cameras_per_pid": (
                round(unique_cam_totals / pid_draws, 4) if pid_draws else 0.0
            ),
            "multi_camera_pid_fraction": (
                round(multi_cam_draws / pid_draws, 4) if pid_draws else 0.0
            ),
        }

    def get_state(self) -> dict[str, object]:
        return {
            "rng_state": self.rng.bit_generator.state,
            "leftover_pids": list(self._leftover_pids),
        }

    def set_state(self, state: dict[str, object]) -> None:
        self.rng.bit_generator.state = state["rng_state"]  # type: ignore[assignment]
        self._leftover_pids = list(state["leftover_pids"])  # type: ignore[arg-type]


def build_train_transform(
    horizontal_flip_prob: float = 0.5,
    random_crop_padding: int = 10,
    color_jitter: float = 0.0,
    random_erasing_prob: float = 0.0,
    random_grayscale_prob: float = 0.0,
    random_erasing_value: str | float = 0.0,
):
    """Build training PIL transform: resize 256x128 -> hflip -> padded crop -> optional jitter/grayscale/erasing."""
    import torch
    from torchvision import transforms as T
    from core.preprocess import IMAGENET_MEAN, IMAGENET_STD, IMAGE_HEIGHT, IMAGE_WIDTH

    ops = [
        # MarketTrainDataset already handles EXIF and RGB before transformation.
        T.Resize(
            (IMAGE_HEIGHT, IMAGE_WIDTH),
            interpolation=T.InterpolationMode.BILINEAR,
            antialias=True,
        ),
    ]
    if horizontal_flip_prob > 0:
        ops.append(T.RandomHorizontalFlip(p=horizontal_flip_prob))
    if random_crop_padding > 0:
        ops.append(T.RandomCrop((IMAGE_HEIGHT, IMAGE_WIDTH), padding=random_crop_padding))
    if color_jitter > 0:
        ops.append(
            T.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter * 0.75,
                saturation=color_jitter * 0.75,
                hue=min(0.05, color_jitter * 0.1),
            )
        )
    if random_grayscale_prob > 0:
        ops.append(T.RandomGrayscale(p=random_grayscale_prob))
    ops.extend(
        [
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    if random_erasing_prob > 0:
        er_val = "random" if str(random_erasing_value) == "random" else float(random_erasing_value)
        ops.append(
            T.RandomErasing(
                p=random_erasing_prob,
                scale=(0.02, 0.33),
                ratio=(0.3, 3.3),
                value=er_val,
            )
        )
    _ = torch  # ensure torch import check happens eagerly
    return T.Compose(ops)


class MarketTrainDataset:
    """PyTorch-compatible dataset for fitting images with dense class remapping."""

    def __init__(
        self,
        records: list[MarketRecord],
        pid_to_label: dict[int, int],
        transform=None,
        *,
        cache_in_ram: bool = False,
    ) -> None:
        self.records = list(records)
        self.pid_to_label = dict(pid_to_label)
        self.transform = transform
        self._cache: list[Image.Image] | None = None
        if cache_in_ram:
            from core.preprocess import IMAGE_HEIGHT, IMAGE_WIDTH

            cached: list[Image.Image] = []
            for rec in self.records:
                with Image.open(rec.path) as img:
                    img.load()
                    rgb = ImageOps.exif_transpose(img).convert("RGB")
                if rgb.size != (IMAGE_WIDTH, IMAGE_HEIGHT):
                    rgb = rgb.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
                cached.append(rgb)
            self._cache = cached

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        if self._cache is not None:
            rgb = self._cache[idx].copy()
        else:
            with Image.open(rec.path) as img:
                img.load()
                rgb = ImageOps.exif_transpose(img).convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            import torch
            from core.preprocess import preprocess_pil

            tensor = torch.from_numpy(preprocess_pil(rgb))
        label = self.pid_to_label[rec.pid]
        return tensor, label, rec.pid, rec.camera, rec.filename
