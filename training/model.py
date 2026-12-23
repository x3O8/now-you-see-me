"""ResNet-18 baseline & fine-tuning encoders and batch-hard triplet loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

EMBEDDING_DIM = 512
EPS = 1e-12


def build_resnet18_backbone(pretrained: bool = True) -> nn.Module:
    """Load torchvision ResNet-18 with fc replaced by Identity (512 pooled features)."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    backbone = resnet18(weights=weights)
    backbone.fc = nn.Identity()
    return backbone


class EmbeddingWrapper(nn.Module):
    """Exportable inference graph: image tensor [B, 3, 256, 128] -> L2-normalized [B, 512]."""

    def __init__(self, backbone: nn.Module, eps: float = EPS) -> None:
        super().__init__()
        self.backbone = backbone
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        norm = torch.linalg.norm(features, ord=2, dim=1, keepdim=True).clamp_min(self.eps)
        return features / norm


class ReIDTrainModel(nn.Module):
    """Fine-tuning wrapper combining 512-D backbone and temporary N-way classifier head."""

    def __init__(
        self,
        num_classes: int,
        *,
        pretrained: bool = True,
        eps: float = EPS,
    ) -> None:
        super().__init__()
        self.backbone = build_resnet18_backbone(pretrained=pretrained)
        self.classifier = nn.Linear(EMBEDDING_DIM, int(num_classes))
        self.eps = float(eps)
        self._unfrozen_layer3 = False
        self.set_trainable_stage(unfreeze_layer3=False)

    def set_trainable_stage(self, *, unfreeze_layer3: bool) -> None:
        """Start with layer4 + classifier trainable; optionally unfreeze layer3 later."""
        self._unfrozen_layer3 = bool(unfreeze_layer3)
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.layer4.parameters():  # type: ignore[union-attr]
            param.requires_grad = True
        if unfreeze_layer3:
            for param in self.backbone.layer3.parameters():  # type: ignore[union-attr]
                param.requires_grad = True
        for param in self.classifier.parameters():
            param.requires_grad = True
        self.enforce_frozen_eval()

    def enforce_frozen_eval(self) -> None:
        """Force frozen blocks (including BatchNorm running stats) into eval mode."""
        self.backbone.conv1.eval()  # type: ignore[union-attr]
        self.backbone.bn1.eval()  # type: ignore[union-attr]
        self.backbone.layer1.eval()  # type: ignore[union-attr]
        self.backbone.layer2.eval()  # type: ignore[union-attr]
        if not self._unfrozen_layer3:
            self.backbone.layer3.eval()  # type: ignore[union-attr]

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.enforce_frozen_eval()
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [B, C], normalized_embeddings [B, 512])."""
        features = self.backbone(x)
        logits = self.classifier(features)
        norm = torch.linalg.norm(features, ord=2, dim=1, keepdim=True).clamp_min(self.eps)
        z = features / norm
        return logits, z


def batch_hard_triplet_loss(
    z: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float], list[dict[str, float | int]]]:
    """Exact batch-hard triplet loss over unit-normalized embeddings (Guide 01 §5).

    Returns:
        (triplet_loss, stats, hardest_pairs)
    """
    if z.ndim != 2:
        raise ValueError(f"Expected 2-D embedding batch, got shape {tuple(z.shape)}.")
    d_mat = (1.0 - z @ z.T).clamp(0.0, 2.0)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    pos = same & ~eye
    neg = ~same
    if not pos.any(dim=1).all():
        raise AssertionError("Every anchor in batch must have at least one non-self positive.")
    if not neg.any(dim=1).all():
        raise AssertionError("Every anchor in batch must have at least one negative.")

    pos_dists = d_mat.masked_fill(~pos, float("-inf"))
    neg_dists = d_mat.masked_fill(~neg, float("inf"))
    hard_pos, hard_pos_idx = pos_dists.max(dim=1)
    hard_neg, hard_neg_idx = neg_dists.min(dim=1)

    hinge = F.relu(hard_pos - hard_neg + float(margin))
    loss = hinge.mean()

    stats = {
        "triplet_loss": float(loss.detach().item()),
        "active_hinge_fraction": float((hinge > 0).float().mean().detach().item()),
        "mean_hard_pos": float(hard_pos.mean().detach().item()),
        "mean_hard_neg": float(hard_neg.mean().detach().item()),
    }
    # Record top-3 hardest anchor pairs (for fitting-set audit only).
    worst = torch.topk(hinge.detach(), k=min(3, len(z))).indices.tolist()
    hardest = [
        {
            "anchor_idx": int(i),
            "pos_idx": int(hard_pos_idx[i].item()),
            "neg_idx": int(hard_neg_idx[i].item()),
            "hard_pos_dist": round(float(hard_pos[i].detach().item()), 5),
            "hard_neg_dist": round(float(hard_neg[i].detach().item()), 5),
            "hinge": round(float(hinge[i].detach().item()), 5),
        }
        for i in worst
    ]
    return loss, stats, hardest
