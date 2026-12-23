"""ResNet-18 baseline & fine-tuning encoders and batch-hard triplet loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

EMBEDDING_DIM = 512
EPS = 1e-12


class GeMPool2d(nn.Module):
    """Generalized Mean Pooling (Radenovic et al.) — ONNX opset 17 friendly."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * float(p))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(1.0, 6.0)
        return x.clamp_min(self.eps).pow(p).mean(dim=(-2, -1), keepdim=True).pow(1.0 / p)


class IBN2d(nn.Module):
    """Instance-Batch Normalization (IBN-a) — splits channels into IN (style) + BN (content).

    Uses static integer slicing for clean ONNX opset 17 export.
    """

    def __init__(self, old_bn: nn.BatchNorm2d | None = None, planes: int = 0, ratio: float = 0.5) -> None:
        super().__init__()
        if old_bn is not None:
            planes = int(old_bn.num_features)
        self.half = int(planes * ratio)
        self.IN = nn.InstanceNorm2d(self.half, affine=True)
        self.BN = nn.BatchNorm2d(planes - self.half)
        if old_bn is not None:
            with torch.no_grad():
                self.IN.weight.copy_(old_bn.weight[: self.half])
                self.IN.bias.copy_(old_bn.bias[: self.half])
                self.BN.weight.copy_(old_bn.weight[self.half :])
                self.BN.bias.copy_(old_bn.bias[self.half :])
                self.BN.running_mean.copy_(old_bn.running_mean[self.half :])
                self.BN.running_var.copy_(old_bn.running_var[self.half :])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1 = self.IN(x[:, : self.half, :, :])
        out2 = self.BN(x[:, self.half :, :, :])
        return torch.cat((out1, out2), dim=1)


def _apply_ibn_a(backbone: nn.Module) -> None:
    """Apply IBN-a to bn1 of every BasicBlock in layer1, layer2, and layer3 (keep layer4 pure BN)."""
    for layer_name in ("layer1", "layer2", "layer3"):
        layer = getattr(backbone, layer_name)
        for block in layer:
            if hasattr(block, "bn1") and isinstance(block.bn1, nn.BatchNorm2d):
                block.bn1 = IBN2d(old_bn=block.bn1)


def build_resnet18_backbone(
    pretrained: bool = True,
    last_stride: int = 2,
    pooling: str = "avg",
    ibn_a: bool = False,
) -> nn.Module:
    """Load torchvision ResNet-18 with fc replaced by Identity (512 pooled features).

    Setting last_stride=1 preserves a 16x8 spatial feature map in layer4 (from 256x128 input)
    with zero extra parameters. Setting pooling='gem' replaces avgpool with learnable GeM.
    Setting ibn_a=True converts layer1-layer3 bn1 into Instance-Batch Norm (IBN-a).
    """
    if last_stride not in (1, 2):
        raise ValueError(f"last_stride must be 1 or 2, got {last_stride}.")
    if pooling not in ("avg", "gem"):
        raise ValueError(f"pooling must be 'avg' or 'gem', got {pooling!r}.")
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    backbone = resnet18(weights=weights)
    if ibn_a:
        _apply_ibn_a(backbone)
    if last_stride == 1:
        backbone.layer4[0].conv1.stride = (1, 1)
        if backbone.layer4[0].downsample is not None:
            backbone.layer4[0].downsample[0].stride = (1, 1)
    if pooling == "gem":
        backbone.avgpool = GeMPool2d(p=3.0)  # type: ignore[assignment]
    backbone.fc = nn.Identity()
    return backbone


class EmbeddingWrapper(nn.Module):
    """Exportable inference graph: image tensor [B, 3, 256, 128] -> L2-normalized [B, 512]."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        bnneck: nn.BatchNorm1d | None = None,
        eps: float = EPS,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.bnneck = bnneck
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if self.bnneck is not None:
            features = self.bnneck(features)
        norm = torch.linalg.norm(features, ord=2, dim=1, keepdim=True).clamp_min(self.eps)
        return features / norm


class CosFaceLinear(nn.Module):
    """Large-margin cosine classifier (Wang et al., CVPR 2018) computed in FP32."""

    def __init__(self, in_features: int, num_classes: int, scale: float = 30.0, margin: float = 0.25) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        self.scale = float(scale)
        self.margin = float(margin)
        self.weight = nn.Parameter(torch.empty(self.num_classes, self.in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            w_f = self.weight.float()
            x_n = F.normalize(x_f, p=2, dim=1, eps=EPS)
            w_n = F.normalize(w_f, p=2, dim=1, eps=EPS)
            cosine = F.linear(x_n, w_n)
            if labels is not None and self.margin > 0.0:
                one_hot = F.one_hot(labels, num_classes=self.num_classes).to(dtype=cosine.dtype)
                cosine = cosine - one_hot * self.margin
            return cosine * self.scale


class ReIDTrainModel(nn.Module):
    """Fine-tuning wrapper combining 512-D backbone, optional BNNeck, and classifier head."""

    def __init__(
        self,
        num_classes: int,
        *,
        pretrained: bool = True,
        eps: float = EPS,
        last_stride: int = 2,
        unfreeze_all: bool = False,
        use_bnneck: bool = False,
        pooling: str = "avg",
        ibn_a: bool = False,
        classifier_type: str = "linear",
        cosface_scale: float = 30.0,
        cosface_margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.last_stride = int(last_stride)
        self.unfreeze_all = bool(unfreeze_all)
        self.use_bnneck = bool(use_bnneck)
        self.pooling = str(pooling)
        self.ibn_a = bool(ibn_a)
        self.classifier_type = str(classifier_type)
        if self.classifier_type not in ("linear", "cosface"):
            raise ValueError(f"Unsupported classifier_type: {self.classifier_type!r}")
        self.backbone = build_resnet18_backbone(
            pretrained=pretrained,
            last_stride=self.last_stride,
            pooling=self.pooling,
            ibn_a=self.ibn_a,
        )
        if self.use_bnneck:
            self.bnneck: nn.BatchNorm1d | None = nn.BatchNorm1d(EMBEDDING_DIM)
            nn.init.constant_(self.bnneck.weight, 1.0)
            nn.init.constant_(self.bnneck.bias, 0.0)
            self.bnneck.bias.requires_grad_(False)
        else:
            self.bnneck = None
        if self.classifier_type == "cosface":
            self.classifier: nn.Module = CosFaceLinear(
                EMBEDDING_DIM, int(num_classes), scale=cosface_scale, margin=cosface_margin
            )
        elif self.use_bnneck:
            self.classifier = nn.Linear(EMBEDDING_DIM, int(num_classes), bias=False)
        else:
            self.classifier = nn.Linear(EMBEDDING_DIM, int(num_classes))
        self.eps = float(eps)
        self._unfrozen_layer3 = self.unfreeze_all
        self.set_trainable_stage(unfreeze_layer3=self.unfreeze_all)

    def set_trainable_stage(self, *, unfreeze_layer3: bool) -> None:
        """Configure trainable blocks; when unfreeze_all=True, keep full backbone trainable."""
        if self.unfreeze_all:
            self._unfrozen_layer3 = True
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            self._unfrozen_layer3 = bool(unfreeze_layer3)
            for param in self.backbone.parameters():
                param.requires_grad = False
            for param in self.backbone.layer4.parameters():  # type: ignore[union-attr]
                param.requires_grad = True
            if unfreeze_layer3:
                for param in self.backbone.layer3.parameters():  # type: ignore[union-attr]
                    param.requires_grad = True
        if self.bnneck is not None:
            self.bnneck.weight.requires_grad_(True)
            self.bnneck.bias.requires_grad_(False)
        for param in self.classifier.parameters():
            param.requires_grad = True
        self.enforce_frozen_eval()

    def enforce_frozen_eval(self) -> None:
        """Force frozen blocks (including BatchNorm running stats) into eval mode."""
        if self.unfreeze_all:
            return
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

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_raw: bool = False,
        labels: torch.Tensor | None = None,
    ):
        """Return (logits [B, C], normalized_metric_embeddings [B, 512][, raw_features]).

        With BNNeck enabled, triplet loss operates on pre-BN pooled features while
        cross-entropy operates on BNNeck outputs (Luo et al., Bag of Tricks for Re-ID).
        """
        features = self.backbone(x)
        cls_features = self.bnneck(features) if self.bnneck is not None else features
        if self.classifier_type == "cosface":
            logits = self.classifier(cls_features, labels=labels)
        else:
            logits = self.classifier(cls_features)
        norm = torch.linalg.norm(features, ord=2, dim=1, keepdim=True).clamp_min(self.eps)
        z = features / norm
        if return_raw:
            return logits, z, features
        return logits, z

    def extract_normalized(self, x: torch.Tensor) -> torch.Tensor:
        """Eval embedding matching EmbeddingWrapper / exported ONNX graph exactly."""
        features = self.backbone(x)
        if self.bnneck is not None:
            features = self.bnneck(features)
        norm = torch.linalg.norm(features, ord=2, dim=1, keepdim=True).clamp_min(self.eps)
        return features / norm


def batch_hard_triplet_loss(
    z: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
    *,
    mode: str = "cosine",
) -> tuple[torch.Tensor, dict[str, float], list[dict[str, float | int]]]:
    """Batch-hard triplet loss supporting cosine/euclidean and hard/soft margin.

    mode:
      - 'cosine': exact legacy cosine distance 1 - z@z.T with hard hinge margin
      - 'cosine_soft': cosine distance with softplus(d+ - d-) (no dead hinges)
      - 'euclidean': Euclidean distance on features with hard hinge margin
      - 'euclidean_soft': Euclidean distance with softplus(d+ - d-) (FastReID/BoT default)
    """
    if z.ndim != 2:
        raise ValueError(f"Expected 2-D embedding batch, got shape {tuple(z.shape)}.")
    if mode not in ("cosine", "cosine_soft", "euclidean", "euclidean_soft"):
        raise ValueError(f"Unsupported triplet mode: {mode!r}")

    if mode.startswith("cosine"):
        d_mat = (1.0 - z @ z.T).clamp(0.0, 2.0)
    else:
        sq = (z * z).sum(dim=1, keepdim=True)
        d_mat = (sq + sq.T - 2.0 * (z @ z.T)).clamp_min(1e-12).sqrt()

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

    if mode.endswith("_soft"):
        hinge = F.softplus(hard_pos - hard_neg)
        active_frac = float((hard_pos > hard_neg).float().mean().detach().item())
    else:
        hinge = F.relu(hard_pos - hard_neg + float(margin))
        active_frac = float((hinge > 0).float().mean().detach().item())
    loss = hinge.mean()

    stats = {
        "triplet_loss": float(loss.detach().item()),
        "active_hinge_fraction": active_frac,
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
