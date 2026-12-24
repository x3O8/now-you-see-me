"""Train ResNet-18 with identity cross-entropy + batch-hard triplet loss.

Features:
- Tiny-subset overfit sanity check (--overfit-subset) before real training
- Full resumable checkpointing (model, optimizer, scheduler, scaler, RNG, class map, sampler)
- Frozen BatchNorm blocks forced back to eval after every train() transition
- Layer3 unfreezes after configured epoch (default: after epoch 2)
- Evaluates selection mAP each epoch using evaluation.market pure ranking
- Earlier epoch wins ties; early stopping patience 3
- Logs CE loss, triplet loss, active hinge fraction, hard pos/neg distances, LR, VRAM, time
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from core.preprocess import preprocess_pil
from evaluation.market import build_selection_queries_and_gallery, evaluate_market_retrieval
from training.dataset import (
    MarketRecord,
    MarketTrainDataset,
    PKBatchSampler,
    build_train_transform,
    inventory_directory,
    resolve_market_root,
)
from training.model import CenterLoss, ReIDTrainModel, batch_hard_triplet_loss
from training.split import load_pid_list, verify_splits


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_states() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_states(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _extract_embeddings_torch(
    model: ReIDTrainModel,
    records: list[MarketRecord],
    device: torch.device,
    batch_size: int = 64,
    *,
    flip_tta: bool = False,
) -> np.ndarray:
    """Extract L2-normalized float32 embeddings matching exported ONNX graph."""
    model.eval()
    feats: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch_recs = records[start : start + batch_size]
            arr = np.stack([preprocess_pil(r.path) for r in batch_recs], axis=0)
            x = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            z = model.extract_normalized(x)
            if flip_tta:
                zf = model.extract_normalized(torch.flip(x, dims=[3]))
                z = z + zf
                z = z / torch.linalg.norm(z, ord=2, dim=1, keepdim=True).clamp_min(1e-12)
            z_np = z.cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(z_np)):
                raise RuntimeError("Nonfinite embedding encountered during evaluation.")
            feats.append(z_np)
    if not feats:
        return np.empty((0, 512), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(feats, axis=0), dtype=np.float32)


def _evaluate_selection(
    model: ReIDTrainModel,
    query_records: list[MarketRecord],
    gallery_records: list[MarketRecord],
    device: torch.device,
    block_size: int = 64,
    *,
    flip_tta: bool = False,
) -> dict[str, Any]:
    q_emb = _extract_embeddings_torch(model, query_records, device=device, flip_tta=flip_tta)
    g_emb = _extract_embeddings_torch(model, gallery_records, device=device, flip_tta=flip_tta)
    return evaluate_market_retrieval(
        query_embeddings=q_emb,
        query_pids=[r.pid for r in query_records],
        query_cams=[r.camera for r in query_records],
        query_filenames=[r.filename for r in query_records],
        gallery_embeddings=g_emb,
        gallery_pids=[r.pid for r in gallery_records],
        gallery_cams=[r.camera for r in gallery_records],
        gallery_filenames=[r.filename for r in gallery_records],
        block_size=block_size,
    )


class _ModelEMA:
    """Lightweight EMA tracker over inference modules (backbone, part_pool, bnneck)."""

    def __init__(self, model: ReIDTrainModel, decay: float = 0.998) -> None:
        import copy

        self.decay = float(decay)
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: ReIDTrainModel) -> None:
        self.updates += 1
        # Gentle ramp early so random/warmup states don't pollute shadow weights.
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema_model.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.detach(), alpha=1.0 - d)
            else:
                v.copy_(src)


def _build_optimizer(
    model: ReIDTrainModel,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.classifier.parameters() if p.requires_grad]
    if model.bnneck is not None:
        head_params.extend(p for p in model.bnneck.parameters() if p.requires_grad)
    if getattr(model, "part_pool", None) is not None:
        head_params.extend(p for p in model.part_pool.parameters() if p.requires_grad)
    for mod_list_name in ("aux_bns", "aux_classifiers"):
        for mod in getattr(model, mod_list_name, ()):
            head_params.extend(p for p in mod.parameters() if p.requires_grad)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
            {"params": head_params, "lr": head_lr, "name": "head"},
        ],
        weight_decay=weight_decay,
    )


def _build_scheduler(
    optimizer: torch.optim.AdamW,
    epochs: int,
    warmup_epochs: int = 0,
    min_lr_ratio: float = 0.0,
):
    """Build linear warmup + cosine LR decay (or plain CosineAnnealingLR when warmup=0)."""
    if warmup_epochs <= 0 and min_lr_ratio <= 0.0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    total = max(1, int(epochs))
    warmup = max(0, int(warmup_epochs))
    min_r = float(min_lr_ratio)

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        denom = max(1, total - warmup)
        progress = min(1.0, max(0.0, float(epoch_idx - warmup) / float(denom)))
        return min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _run_overfit_sanity(
    fit_records: list[MarketRecord],
    device: torch.device,
    seed: int,
    steps: int = 30,
    *,
    last_stride: int = 2,
    use_bnneck: bool = False,
    pooling: str = "avg",
    ibn_a: bool = False,
    part_stripes: int = 0,
    aux_loss_weight: float = 0.0,
    classifier_type: str = "linear",
    cosface_scale: float = 30.0,
    cosface_margin: float = 0.25,
    unfreeze_all: bool = False,
    label_smoothing: float = 0.0,
    triplet_margin: float = 0.2,
    triplet_weight: float = 1.0,
    triplet_mode: str = "cosine",
) -> dict[str, Any]:
    """Overfit 4 PIDs x 4 images to catch broken labels, frozen stats, or sampler bugs."""
    seed_everything(seed)
    by_pid: dict[int, list[MarketRecord]] = {}
    for rec in fit_records:
        by_pid.setdefault(rec.pid, []).append(rec)
    chosen_pids = sorted(pid for pid, recs in by_pid.items() if len(recs) >= 4)[:4]
    if len(chosen_pids) < 4:
        raise RuntimeError("Need at least 4 fitting PIDs with >=4 images for overfit check.")
    subset = [rec for pid in chosen_pids for rec in by_pid[pid][:4]]
    pid_to_label = {pid: i for i, pid in enumerate(chosen_pids)}

    x = torch.from_numpy(
        np.stack([preprocess_pil(r.path) for r in subset], axis=0)
    ).to(device)
    y = torch.tensor([pid_to_label[r.pid] for r in subset], dtype=torch.long, device=device)

    model = ReIDTrainModel(
        num_classes=len(chosen_pids),
        pretrained=True,
        last_stride=last_stride,
        use_bnneck=use_bnneck,
        pooling=pooling,
        ibn_a=ibn_a,
        part_stripes=part_stripes,
        classifier_type=classifier_type,
        cosface_scale=cosface_scale,
        cosface_margin=cosface_margin,
        unfreeze_all=unfreeze_all,
    ).to(device)
    if not unfreeze_all:
        model.set_trainable_stage(unfreeze_layer3=True)
    optimizer = _build_optimizer(model, backbone_lr=1e-4, head_lr=1e-3, weight_decay=1e-4)

    losses: list[float] = []
    model.train()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits, z, raw_feat, aux_logits = model(x, return_raw=True, return_aux=True, labels=y)
        tri_inp = z if triplet_mode.startswith("cosine") else raw_feat
        tri_loss, tri_stats, _ = batch_hard_triplet_loss(
            tri_inp, y, margin=triplet_margin, mode=triplet_mode
        )
        ce_loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
        aux_loss = 0.0
        if aux_logits and aux_loss_weight > 0.0:
            aux_loss = sum(
                F.cross_entropy(al, y, label_smoothing=label_smoothing) for al in aux_logits
            ) / float(len(aux_logits))
        loss = ce_loss + triplet_weight * tri_loss + aux_loss_weight * aux_loss
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    passed = losses[-1] < losses[0] * 0.5
    result = {
        "steps": steps,
        "initial_loss": round(losses[0], 5),
        "final_loss": round(losses[-1], 5),
        "final_active_hinge": tri_stats["active_hinge_fraction"],
        "passed": passed,
        "note": (
            "Overfit check passed; discard these weights and reset seed before real run."
            if passed
            else "WARNING: Overfit loss did not drop by >50%! Inspect labels/gradients."
        ),
    }
    print(json.dumps(result, indent=2))
    if not passed:
        raise RuntimeError(result["note"])
    return result


def _write_csv_curve(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    fieldnames = [
        "epoch",
        "ce_loss",
        "triplet_loss",
        "total_loss",
        "active_hinge_fraction",
        "mean_hard_pos",
        "mean_hard_neg",
        "backbone_lr",
        "head_lr",
        "selection_rank1",
        "selection_map",
        "epoch_seconds",
        "peak_vram_mb",
        "updates",
        "layer3_unfrozen",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _save_plot(rows: list[dict[str, Any]], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [r["ce_loss"] for r in rows], label="CE")
    axes[0].plot(epochs, [r["triplet_loss"] for r in rows], label="Triplet")
    axes[0].plot(epochs, [r["total_loss"] for r in rows], label="Total", linestyle="--")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[1].plot(epochs, [r["selection_rank1"] for r in rows], label="Selection Rank-1")
    axes[1].plot(epochs, [r["selection_map"] for r in rows], label="Selection mAP")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Metric")
    axes[1].set_title("Selection Retrieval")
    axes[1].legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train CV-3 ResNet-18 metric encoder.")
    parser.add_argument("--config", default="configs/r18.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--root", default=None, help="Override data_root from config.")
    parser.add_argument("--splits", default=None, help="Override splits_dir from config.")
    parser.add_argument("--out-dir", default=None, help="Override out_dir from config.")
    parser.add_argument("--reports-dir", default=None, help="Override reports_dir.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--p", type=int, default=None, help="Override sampler P.")
    parser.add_argument("--k", type=int, default=None, help="Override sampler K.")
    parser.add_argument("--resume", default=None, help="Path to last.pt checkpoint to resume.")
    parser.add_argument(
        "--overfit-subset",
        action="store_true",
        help="Run tiny-subset overfit sanity check and exit.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="cuda, cpu, or auto.",
    )
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    data_root = resolve_market_root(args.root or cfg["data_root"])
    splits_dir = Path(args.splits or cfg["splits_dir"])
    out_dir = Path(args.out_dir or cfg["out_dir"])
    reports_dir = Path(args.reports_dir or cfg.get("reports_dir", "reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    p = int(args.p if args.p is not None else cfg["sampler"]["p"])
    k = int(args.k if args.k is not None else cfg["sampler"]["k"])
    passes_per_epoch = int(cfg["sampler"].get("passes_per_epoch", 1))
    arch = str(cfg.get("model", {}).get("arch", "resnet18"))
    last_stride = int(cfg.get("model", {}).get("last_stride", 2))
    use_bnneck = bool(cfg.get("model", {}).get("use_bnneck", False))
    pooling = str(cfg.get("model", {}).get("pooling", "avg"))
    ibn_a = bool(cfg.get("model", {}).get("ibn_a", False))
    part_stripes = int(cfg.get("model", {}).get("part_stripes", 0))
    flip_tta = bool(cfg.get("model", {}).get("flip_tta", False))
    classifier_type = str(cfg.get("model", {}).get("classifier_type", "linear"))
    cosface_scale = float(cfg.get("model", {}).get("cosface_scale", 30.0))
    cosface_margin = float(cfg.get("model", {}).get("cosface_margin", 0.25))
    epochs = int(args.epochs if args.epochs is not None else cfg["optim"]["epochs"])
    warmup_epochs = int(cfg["optim"].get("warmup_epochs", 0))
    min_lr_ratio = float(cfg["optim"].get("min_lr_ratio", 0.0))
    label_smoothing = float(cfg["optim"].get("label_smoothing", 0.0))
    backbone_lr = float(cfg["optim"]["backbone_lr"])
    head_lr = float(cfg["optim"]["head_lr"])
    weight_decay = float(cfg["optim"]["weight_decay"])
    margin = float(cfg["optim"]["triplet_margin"])
    triplet_weight = float(cfg["optim"].get("triplet_weight", 1.0))
    triplet_mode = str(cfg["optim"].get("triplet_mode", "cosine"))
    aux_loss_weight = float(cfg["optim"].get("aux_loss_weight", 0.0))
    center_loss_weight = float(cfg["optim"].get("center_loss_weight", 0.0))
    center_lr = float(cfg["optim"].get("center_lr", 0.5))
    unfreeze_all = bool(cfg["optim"].get("unfreeze_all", False))
    unfreeze_after = int(cfg["optim"].get("unfreeze_layer3_after_epoch", 2))
    patience = int(cfg["optim"]["early_stop_patience"])
    use_amp_cfg = bool(cfg["optim"].get("use_amp", True))
    num_workers = int(cfg["optim"].get("num_workers", 2))
    cache_in_ram = bool(cfg["optim"].get("cache_in_ram", False))
    persistent_workers = bool(cfg["optim"].get("persistent_workers", False))
    max_epoch_budget_hours = float(cfg["optim"].get("max_epoch_budget_hours", 2.0))
    block_size = int(cfg.get("eval", {}).get("query_block_size", 64))
    color_jitter = float(cfg["augment"].get("color_jitter", 0.0))
    random_erasing_prob = float(cfg["augment"].get("random_erasing_prob", 0.0))
    random_grayscale_prob = float(cfg["augment"].get("random_grayscale_prob", 0.0))
    random_erasing_value = cfg["augment"].get("random_erasing_value", 0.0)
    ema_decay = float(cfg["optim"].get("ema_decay", 0.0))

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = bool(use_amp_cfg and device.type == "cuda")

    # Load ONLY bounding_box_train; query and bounding_box_test stay sealed!
    all_train_recs, _, _, _ = inventory_directory(
        data_root / "bounding_box_train", compute_sha256=True
    )
    split_digest = verify_splits(splits_dir)["manifest_digest"]
    fit_pids = set(load_pid_list(splits_dir / "fit.txt"))
    sel_pids = set(load_pid_list(splits_dir / "selection.txt"))
    assert fit_pids.isdisjoint(sel_pids), "fit and selection PIDs overlap!"

    fit_records = [r for r in all_train_recs if r.pid in fit_pids]
    sel_records = [r for r in all_train_recs if r.pid in sel_pids]
    if not fit_records or not sel_records:
        raise RuntimeError("Empty fit or selection records after applying split lists.")

    if args.overfit_subset:
        _run_overfit_sanity(
            fit_records,
            device=device,
            seed=seed,
            last_stride=last_stride,
            use_bnneck=use_bnneck,
            pooling=pooling,
            ibn_a=ibn_a,
            part_stripes=part_stripes,
            aux_loss_weight=aux_loss_weight,
            classifier_type=classifier_type,
            cosface_scale=cosface_scale,
            cosface_margin=cosface_margin,
            unfreeze_all=unfreeze_all,
            label_smoothing=label_smoothing,
            triplet_margin=margin,
            triplet_weight=triplet_weight,
            triplet_mode=triplet_mode,
        )
        return 0

    seed_everything(seed)
    sorted_fit_pids = sorted(fit_pids)
    pid_to_label = {pid: idx for idx, pid in enumerate(sorted_fit_pids)}
    train_tf = build_train_transform(
        horizontal_flip_prob=float(cfg["augment"]["horizontal_flip_prob"]),
        random_crop_padding=int(cfg["augment"]["random_crop_padding"]),
        color_jitter=color_jitter,
        random_erasing_prob=random_erasing_prob,
        random_grayscale_prob=random_grayscale_prob,
        random_erasing_value=random_erasing_value,
    )
    dataset = MarketTrainDataset(
        fit_records, pid_to_label, transform=train_tf, cache_in_ram=cache_in_ram
    )
    sampler = PKBatchSampler(
        fit_records, p=p, k=k, seed=seed, passes_per_epoch=passes_per_epoch
    )

    sel_queries, sel_gallery, sel_audit = build_selection_queries_and_gallery(sel_records)
    print(
        f"Training on device={device} amp={use_amp} arch={arch} last_stride={last_stride} "
        f"bnneck={use_bnneck} pooling={pooling} ibn_a={ibn_a} parts={part_stripes} "
        f"aux_w={aux_loss_weight} ctr_w={center_loss_weight} cls={classifier_type} ema={ema_decay} "
        f"gray={random_grayscale_prob} er_val={random_erasing_value} "
        f"triplet_mode={triplet_mode} unfreeze_all={unfreeze_all} cache_ram={cache_in_ram} "
        f"workers={num_workers} p={p} k={k} passes={passes_per_epoch} | "
        f"fit_imgs={len(fit_records)} fit_pids={len(sorted_fit_pids)} "
        f"sel_q={len(sel_queries)} sel_g={len(sel_gallery)}"
    )

    model = ReIDTrainModel(
        num_classes=len(sorted_fit_pids),
        arch=arch,
        pretrained=True,
        last_stride=last_stride,
        use_bnneck=use_bnneck,
        pooling=pooling,
        ibn_a=ibn_a,
        part_stripes=part_stripes,
        classifier_type=classifier_type,
        cosface_scale=cosface_scale,
        cosface_margin=cosface_margin,
        unfreeze_all=unfreeze_all,
    ).to(device)
    ema = _ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    center_criterion: CenterLoss | None = None
    center_optimizer: torch.optim.SGD | None = None
    if center_loss_weight > 0.0:
        center_criterion = CenterLoss(num_classes=len(sorted_fit_pids)).to(device)
        center_optimizer = torch.optim.SGD(center_criterion.parameters(), lr=center_lr, weight_decay=0.0)
    layer3_unfrozen = bool(unfreeze_all)
    optimizer = _build_optimizer(model, backbone_lr, head_lr, weight_decay)
    scheduler = _build_scheduler(
        optimizer, epochs=epochs, warmup_epochs=warmup_epochs, min_lr_ratio=min_lr_ratio
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    start_epoch = 1
    best_map = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    hardest_log: list[dict[str, Any]] = []

    # Save effective overrides so a resumed job cannot silently change its sampler or schedule.
    cfg["sampler"].update(p=p, k=k)
    cfg["optim"]["epochs"] = epochs
    cfg["seed"] = seed
    if args.resume:
        # CPU and CUDA generators both store RNG snapshots as CPU byte tensors.
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt.get("splits_manifest_digest") != split_digest:
            raise ValueError("Checkpoint split digest mismatch. Start a fresh run.")
        if ckpt.get("config") != cfg:
            raise ValueError("Training configuration changed. Start a fresh run.")
        if ckpt["class_map"] != pid_to_label:
            raise ValueError("Checkpoint class_map does not match current fit split!")
        layer3_unfrozen = bool(ckpt["layer3_unfrozen"])
        model.set_trainable_stage(unfreeze_layer3=layer3_unfrozen)
        model.backbone.load_state_dict(ckpt["backbone_state"])
        if model.part_pool is not None and ckpt.get("part_pool_state") is not None:
            model.part_pool.load_state_dict(ckpt["part_pool_state"])
        if ckpt.get("aux_bns_state") is not None:
            model.aux_bns.load_state_dict(ckpt["aux_bns_state"])
        if ckpt.get("aux_classifiers_state") is not None:
            model.aux_classifiers.load_state_dict(ckpt["aux_classifiers_state"])
        if model.bnneck is not None and ckpt.get("bnneck_state") is not None:
            model.bnneck.load_state_dict(ckpt["bnneck_state"])
        model.classifier.load_state_dict(ckpt["classifier_state"])
        if center_criterion is not None and ckpt.get("center_state") is not None:
            center_criterion.load_state_dict(ckpt["center_state"])
        optimizer = _build_optimizer(model, backbone_lr, head_lr, weight_decay)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if center_optimizer is not None and ckpt.get("center_optimizer_state") is not None:
            center_optimizer.load_state_dict(ckpt["center_optimizer_state"])
        scheduler = _build_scheduler(
            optimizer, epochs=epochs, warmup_epochs=warmup_epochs, min_lr_ratio=min_lr_ratio
        )
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        sampler.set_state(ckpt["sampler_state"])
        _restore_rng_states(ckpt["rng_states"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_map = float(ckpt["best_map"])
        best_epoch = int(ckpt["best_epoch"])
        no_improve = int(ckpt["no_improve"])
        history = list(ckpt["history"])
        hardest_log = list(ckpt.get("hardest_log", []))
        print(f"Resumed from epoch {ckpt['epoch']} (best_map={best_map:.5f} @ ep {best_epoch})")

    for epoch in range(start_epoch, epochs + 1):
        # Include completed epochs from a resumed run. Leave the best checkpoint intact.
        elapsed = sum(row["epoch_seconds"] for row in history)
        if history and elapsed + history[-1]["epoch_seconds"] > max_epoch_budget_hours * 3600:
            print(f"Stopping before epoch {epoch} to respect the estimated training budget.")
            break
        if not layer3_unfrozen and epoch > unfreeze_after:
            print(f"Epoch {epoch}: unfreezing layer3 and rebuilding optimizer.")
            model.set_trainable_stage(unfreeze_layer3=True)
            layer3_unfrozen = True
            current_backbone_lr = optimizer.param_groups[0]["lr"]
            current_head_lr = optimizer.param_groups[1]["lr"]
            optimizer = _build_optimizer(
                model, current_backbone_lr, current_head_lr, weight_decay
            )
            remaining = max(1, epochs - epoch + 1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining
            )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()

        model.train()
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            prefetch_factor=(2 if num_workers > 0 else None),
        )

        ce_sum = 0.0
        tri_sum = 0.0
        ctr_sum = 0.0
        tot_sum = 0.0
        hinge_sum = 0.0
        hpos_sum = 0.0
        hneg_sum = 0.0
        updates = 0
        epoch_hardest: list[dict[str, Any]] = []

        for images, labels, pids_b, cams_b, fnames_b in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if center_optimizer is not None:
                center_optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type, enabled=use_amp
            ):
                logits, z, raw_feat, aux_logits = model(
                    images, return_raw=True, return_aux=True, labels=labels
                )
                ce_loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
                aux_loss = (
                    sum(
                        F.cross_entropy(al, labels, label_smoothing=label_smoothing)
                        for al in aux_logits
                    )
                    / float(len(aux_logits))
                    if (aux_logits and aux_loss_weight > 0.0)
                    else 0.0
                )
            # Matmul / cdist is autocast even for float inputs. Mine pairs outside AMP in FP32.
            tri_inp = z.float() if triplet_mode.startswith("cosine") else raw_feat.float()
            tri_loss, tri_stats, hardest = batch_hard_triplet_loss(
                tri_inp, labels, margin=margin, mode=triplet_mode
            )
            total_loss = ce_loss + triplet_weight * tri_loss + aux_loss_weight * aux_loss
            ctr_val = 0.0
            if center_criterion is not None and center_loss_weight > 0.0:
                ctr_loss = center_criterion(raw_feat.float(), labels)
                total_loss = total_loss + center_loss_weight * ctr_loss
                ctr_val = float(ctr_loss.detach().item())

            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}, update {updates}.")

            if scaler is not None and use_amp:
                scaler.scale(total_loss).backward()
                if center_criterion is not None and center_optimizer is not None:
                    inv_w = 1.0 / center_loss_weight
                    for param in center_criterion.parameters():
                        if param.grad is not None:
                            param.grad.mul_(inv_w)
                scaler.step(optimizer)
                if center_optimizer is not None:
                    scaler.step(center_optimizer)
                scaler.update()
            else:
                total_loss.backward()
                if center_criterion is not None and center_optimizer is not None:
                    inv_w = 1.0 / center_loss_weight
                    for param in center_criterion.parameters():
                        if param.grad is not None:
                            param.grad.mul_(inv_w)
                optimizer.step()
                if center_optimizer is not None:
                    center_optimizer.step()
            if ema is not None:
                ema.update(model)

            ce_sum += float(ce_loss.detach().item())
            tri_sum += float(tri_loss.detach().item())
            ctr_sum += ctr_val
            tot_sum += float(total_loss.detach().item())
            hinge_sum += tri_stats["active_hinge_fraction"]
            hpos_sum += tri_stats["mean_hard_pos"]
            hneg_sum += tri_stats["mean_hard_neg"]
            if updates == 0:
                for item in hardest:
                    a, pi, ni = item["anchor_idx"], item["pos_idx"], item["neg_idx"]
                    epoch_hardest.append(
                        {
                            "epoch": epoch,
                            "anchor": str(fnames_b[a]),
                            "pos": str(fnames_b[pi]),
                            "neg": str(fnames_b[ni]),
                            "hard_pos_dist": item["hard_pos_dist"],
                            "hard_neg_dist": item["hard_neg_dist"],
                            "hinge": item["hinge"],
                        }
                    )
            updates += 1

        if updates == 0:
            raise RuntimeError("PKBatchSampler produced 0 updates!")

        backbone_lr_now = float(optimizer.param_groups[0]["lr"])
        head_lr_now = float(optimizer.param_groups[1]["lr"])
        scheduler.step()

        sel_metrics = _evaluate_selection(
            model, sel_queries, sel_gallery, device=device, block_size=block_size
        )
        ema_metrics = None
        if ema is not None and epoch >= 15:
            ema_metrics = _evaluate_selection(
                ema.ema_model, sel_queries, sel_gallery, device=device, block_size=block_size
            )
        epoch_sec = time.perf_counter() - t0
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
            if device.type == "cuda"
            else 0.0
        )

        raw_map = float(sel_metrics["mAP"])
        raw_r1 = float(sel_metrics["rank1"])
        ema_map = float(ema_metrics["mAP"]) if ema_metrics is not None else -1.0
        ema_r1 = float(ema_metrics["rank1"]) if ema_metrics is not None else -1.0
        if ema_metrics is not None and ema_map > raw_map:
            chosen_map, chosen_r1, chosen_src, chosen_model = ema_map, ema_r1, "ema", ema.ema_model
        else:
            chosen_map, chosen_r1, chosen_src, chosen_model = raw_map, raw_r1, "raw", model

        row: dict[str, Any] = {
            "epoch": epoch,
            "ce_loss": round(ce_sum / updates, 5),
            "triplet_loss": round(tri_sum / updates, 5),
            "center_loss": round(ctr_sum / updates, 5) if center_criterion is not None else None,
            "total_loss": round(tot_sum / updates, 5),
            "active_hinge_fraction": round(hinge_sum / updates, 4),
            "mean_hard_pos": round(hpos_sum / updates, 4),
            "mean_hard_neg": round(hneg_sum / updates, 4),
            "backbone_lr": round(backbone_lr_now, 8),
            "head_lr": round(head_lr_now, 8),
            "selection_rank1": round(chosen_r1, 5),
            "selection_map": round(chosen_map, 5),
            "raw_selection_map": round(raw_map, 5),
            "ema_selection_map": round(ema_map, 5) if ema_metrics is not None else None,
            "best_source": chosen_src,
            "epoch_seconds": round(epoch_sec, 2),
            "peak_vram_mb": peak_vram_mb,
            "updates": updates,
            "layer3_unfrozen": layer3_unfrozen,
            "sampler_stats": sampler.last_epoch_stats,
        }
        history.append(row)
        hardest_log.extend(epoch_hardest)

        ema_str = f" ema={ema_map:.4f}/{ema_r1:.4f}" if ema_metrics is not None else ""
        ctr_str = f" ctr={row['center_loss']:.1f}" if center_criterion is not None else ""
        print(
            f"Ep {epoch:02d}/{epochs} | ce={row['ce_loss']:.4f} tri={row['triplet_loss']:.4f}{ctr_str} "
            f"hinge={row['active_hinge_fraction']:.2f} d+={row['mean_hard_pos']:.3f} "
            f"d-={row['mean_hard_neg']:.3f} | sel R1={raw_r1:.4f} mAP={raw_map:.4f}{ema_str} "
            f"| {epoch_sec:.1f}s vram={peak_vram_mb:.0f}MB",
            flush=True,
        )

        # Strictly greater -> earlier epoch wins ties!
        cur_map = chosen_map
        improved = cur_map > best_map
        if improved:
            best_map = cur_map
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "best_source": chosen_src,
                    "splits_manifest_digest": split_digest,
                    "selection_map": cur_map,
                    "selection_rank1": chosen_r1,
                    "arch": arch,
                    "last_stride": last_stride,
                    "use_bnneck": use_bnneck,
                    "pooling": pooling,
                    "ibn_a": ibn_a,
                    "part_stripes": part_stripes,
                    "flip_tta": flip_tta,
                    "backbone_state": chosen_model.backbone.state_dict(),
                    "part_pool_state": (
                        chosen_model.part_pool.state_dict()
                        if chosen_model.part_pool is not None
                        else None
                    ),
                    "bnneck_state": (
                        chosen_model.bnneck.state_dict()
                        if chosen_model.bnneck is not None
                        else None
                    ),
                    "seed": seed,
                    "config": cfg,
                    "num_fit_classes": len(sorted_fit_pids),
                },
                out_dir / "best.pt",
            )
        else:
            no_improve += 1

        # Save full resumable state every epoch.
        torch.save(
            {
                "epoch": epoch,
                "arch": arch,
                "last_stride": last_stride,
                "use_bnneck": use_bnneck,
                "pooling": pooling,
                "ibn_a": ibn_a,
                "part_stripes": part_stripes,
                "flip_tta": flip_tta,
                "backbone_state": model.backbone.state_dict(),
                "part_pool_state": (
                    model.part_pool.state_dict() if model.part_pool is not None else None
                ),
                "aux_bns_state": model.aux_bns.state_dict() if part_stripes > 0 else None,
                "aux_classifiers_state": (
                    model.aux_classifiers.state_dict() if part_stripes > 0 else None
                ),
                "bnneck_state": (
                    model.bnneck.state_dict() if model.bnneck is not None else None
                ),
                "splits_manifest_digest": split_digest,
                "classifier_state": model.classifier.state_dict(),
                "center_state": center_criterion.state_dict() if center_criterion is not None else None,
                "optimizer_state": optimizer.state_dict(),
                "center_optimizer_state": (
                    center_optimizer.state_dict() if center_optimizer is not None else None
                ),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if scaler is not None else None,
                "sampler_state": sampler.get_state(),
                "rng_states": _capture_rng_states(),
                "class_map": pid_to_label,
                "layer3_unfrozen": layer3_unfrozen,
                "best_map": best_map,
                "best_epoch": best_epoch,
                "no_improve": no_improve,
                "history": history,
                "hardest_log": hardest_log,
                "config": cfg,
                "seed": seed,
            },
            out_dir / "last.pt",
        )

        # Persist logs after every epoch so nothing is lost on disconnect.
        summary = {
            "seed": seed,
            "splits_manifest_digest": split_digest,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "use_amp": use_amp,
            "arch": arch,
            "pooling": pooling,
            "ibn_a": ibn_a,
            "part_stripes": part_stripes,
            "flip_tta": flip_tta,
            "aux_loss_weight": aux_loss_weight,
            "center_loss_weight": center_loss_weight,
            "center_lr": center_lr,
            "classifier_type": classifier_type,
            "ema_decay": ema_decay,
            "triplet_mode": triplet_mode,
            "torch_version": torch.__version__,
            "best_epoch": best_epoch,
            "best_selection_map": best_map,
            "selection_audit": sel_audit,
            "config": cfg,
            "history": history,
            "hardest_fitting_pairs_sample": hardest_log,
            "estimated_total_hours": round((epoch_sec * epochs) / 3600.0, 4),
        }
        (reports_dir / "training_log.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        _write_csv_curve(history, reports_dir / "training_curve.csv")
        _save_plot(history, reports_dir / "training_curve.png")

        if epoch == 1 and (epoch_sec * epochs) / 3600.0 > max_epoch_budget_hours:
            print(
                f"WARNING: Estimated total runtime {(epoch_sec * epochs) / 3600.0:.2f}h "
                f"exceeds budget {max_epoch_budget_hours:.2f}h."
            )

        if no_improve >= patience:
            print(
                f"Early stopping at epoch {epoch} (no selection mAP improvement "
                f"for {patience} evaluations; best epoch={best_epoch}, mAP={best_map:.5f})."
            )
            break

    # Zero-cost end-of-run flip-TTA diagnostic on best.pt
    best_path = out_dir / "best.pt"
    if best_path.is_file():
        bckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        model.backbone.load_state_dict(bckpt["backbone_state"])
        if model.part_pool is not None and bckpt.get("part_pool_state") is not None:
            model.part_pool.load_state_dict(bckpt["part_pool_state"])
        if model.bnneck is not None and bckpt.get("bnneck_state") is not None:
            model.bnneck.load_state_dict(bckpt["bnneck_state"])
        flip_m = _evaluate_selection(
            model, sel_queries, sel_gallery, device=device, block_size=block_size, flip_tta=True
        )
        print(
            f"=== FLIP_TTA_DIAG === best_src={bckpt.get('best_source', 'raw')} "
            f"ep={bckpt.get('epoch')} single_mAP={bckpt.get('selection_map', 0)*100:.2f}% "
            f"flip_mAP={flip_m['mAP']*100:.2f}% flip_R1={flip_m['rank1']*100:.2f}%",
            flush=True,
        )

    print(f"Done. Best checkpoint: {out_dir / 'best.pt'} (ep {best_epoch}, mAP={best_map:.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
