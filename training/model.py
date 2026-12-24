"""ResNet-18 baseline & fine-tuning encoders and batch-hard triplet loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    DenseNet121_Weights,
    EfficientNet_V2_S_Weights,
    RegNet_Y_1_6GF_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    convnext_tiny,
    densenet121,
    efficientnet_v2_s,
    regnet_y_1_6gf,
    resnet18,
    resnet34,
    resnet50,
)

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


class _ProjPoolBackbone(nn.Module):
    """Wraps a feature extractor + optional act + pool + linear projection to 512-D."""

    def __init__(
        self,
        features: nn.Module,
        in_channels: int,
        out_dim: int = EMBEDDING_DIM,
        pooling: str = "avg",
        relu_before_pool: bool = False,
    ) -> None:
        super().__init__()
        self.features = features
        self.act: nn.Module = nn.ReLU(inplace=True) if relu_before_pool else nn.Identity()
        self.pool: nn.Module = GeMPool2d(p=3.0) if pooling == "gem" else nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(int(in_channels), int(out_dim), bias=False)
        nn.init.kaiming_normal_(self.proj.weight, mode="fan_out", nonlinearity="linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.act(x)
        x = self.pool(x).flatten(1)
        return self.proj(x)


SUPPORTED_ARCHS = (
    "resnet18",
    "resnet34",
    "resnet50",
    "densenet121",
    "efficientnet_v2_s",
    "regnet_y_1_6gf",
    "convnext_tiny",
)


def _clear_first_stride2(module: nn.Module) -> None:
    """Set stride=(1,1) on the first Conv2d with stride (2,2) inside a stage."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d) and m.stride == (2, 2):
            m.stride = (1, 1)
            return


def build_resnet_backbone(
    arch: str = "resnet18",
    pretrained: bool = True,
    last_stride: int = 2,
    pooling: str = "avg",
    ibn_a: bool = False,
) -> nn.Module:
    """Load ImageNet-1K torchvision backbone returning 512-D pooled features.

    Supports resnet18, resnet34 (native 512-D, exact backwards compatibility), and
    resnet50, densenet121, efficientnet_v2_s, regnet_y_1_6gf (projected to 512-D).
    """
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch: {arch!r} (expected one of {SUPPORTED_ARCHS}).")
    if last_stride not in (1, 2):
        raise ValueError(f"last_stride must be 1 or 2, got {last_stride}.")
    if pooling not in ("avg", "gem"):
        raise ValueError(f"pooling must be 'avg' or 'gem', got {pooling!r}.")

    if arch in ("resnet18", "resnet34"):
        if arch == "resnet34":
            weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = resnet34(weights=weights)
        else:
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

    if arch == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        raw = resnet50(weights=weights)
        if ibn_a:
            _apply_ibn_a(raw)
        if last_stride == 1:
            raw.layer4[0].conv2.stride = (1, 1)
            if raw.layer4[0].downsample is not None:
                raw.layer4[0].downsample[0].stride = (1, 1)
        features = nn.Sequential(
            raw.conv1, raw.bn1, raw.relu, raw.maxpool, raw.layer1, raw.layer2, raw.layer3, raw.layer4
        )
        return _ProjPoolBackbone(features, in_channels=2048, pooling=pooling, relu_before_pool=False)

    if arch == "densenet121":
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        raw = densenet121(weights=weights)
        if last_stride == 1:
            raw.features.transition3.pool = nn.Identity()  # type: ignore[assignment]
        return _ProjPoolBackbone(raw.features, in_channels=1024, pooling=pooling, relu_before_pool=True)

    if arch == "efficientnet_v2_s":
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        raw = efficientnet_v2_s(weights=weights)
        if last_stride == 1:
            _clear_first_stride2(raw.features[6])
        return _ProjPoolBackbone(raw.features, in_channels=1280, pooling=pooling, relu_before_pool=False)

    if arch == "convnext_tiny":
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        raw = convnext_tiny(weights=weights)
        # Keep ConvNeXt native stride=2 downsampling (8x4 spatial, large 7x7 kernels) and LayerNorm2d.
        features = nn.Sequential(raw.features, raw.avgpool, raw.classifier[0])
        return _ProjPoolBackbone(features, in_channels=768, pooling="avg", relu_before_pool=False)

    # regnet_y_1_6gf
    weights = RegNet_Y_1_6GF_Weights.IMAGENET1K_V2 if pretrained else None
    raw = regnet_y_1_6gf(weights=weights)
    if last_stride == 1:
        for m in raw.trunk_output.block4[0].modules():
            if isinstance(m, nn.Conv2d) and m.stride == (2, 2):
                m.stride = (1, 1)
    features = nn.Sequential(raw.stem, raw.trunk_output)
    return _ProjPoolBackbone(features, in_channels=888, pooling=pooling, relu_before_pool=False)


def build_resnet18_backbone(
    pretrained: bool = True,
    last_stride: int = 2,
    pooling: str = "avg",
    ibn_a: bool = False,
) -> nn.Module:
    """Backwards-compatible wrapper loading ResNet-18."""
    return build_resnet_backbone(
        arch="resnet18",
        pretrained=pretrained,
        last_stride=last_stride,
        pooling=pooling,
        ibn_a=ibn_a,
    )


class PartFusionPool(nn.Module):
    """Global + N horizontal stripe GeM pooling fused cleanly back to 512-D.

    Static vertical slicing works cleanly with ONNX opset 17 since input height is fixed at 256.
    """

    def __init__(
        self,
        num_stripes: int = 2,
        in_channels: int = EMBEDDING_DIM,
        out_dim: int = EMBEDDING_DIM,
        pooling: str = "gem",
    ) -> None:
        super().__init__()
        if num_stripes not in (2, 3, 4):
            raise ValueError(f"num_stripes must be 2, 3, or 4, got {num_stripes}")
        self.num_stripes = int(num_stripes)
        self.pooling = str(pooling)
        if pooling == "gem":
            self.global_pool: nn.Module = GeMPool2d(p=3.0)
            self.stripe_pools = nn.ModuleList([GeMPool2d(p=3.0) for _ in range(self.num_stripes)])
        else:
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.stripe_pools = nn.ModuleList(
                [nn.AdaptiveAvgPool2d((1, 1)) for _ in range(self.num_stripes)]
            )
        self.fuse = nn.Linear(in_channels * (1 + self.num_stripes), out_dim, bias=False)
        nn.init.kaiming_normal_(self.fuse.weight, mode="fan_out", nonlinearity="linear")

    def pool_parts(self, fmap: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        g = self.global_pool(fmap).flatten(1)
        h = fmap.size(-2)
        step = h // self.num_stripes
        parts: list[torch.Tensor] = []
        for i in range(self.num_stripes):
            y0 = i * step
            y1 = h if i == self.num_stripes - 1 else (i + 1) * step
            parts.append(self.stripe_pools[i](fmap[:, :, y0:y1, :]).flatten(1))
        return g, parts

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        g, parts = self.pool_parts(fmap)
        return self.fuse(torch.cat([g, *parts], dim=1))


def build_resnet18_fmap_backbone(
    pretrained: bool = True,
    last_stride: int = 1,
    ibn_a: bool = False,
) -> nn.Module:
    """ResNet-18 returning spatial feature map [B, 512, H, W] (no avgpool/fc)."""
    backbone = build_resnet18_backbone(
        pretrained=pretrained,
        last_stride=last_stride,
        pooling="avg",
        ibn_a=ibn_a,
    )
    backbone.avgpool = nn.Identity()  # type: ignore[assignment]
    backbone.fc = nn.Identity()  # type: ignore[assignment]
    return backbone


class ResNet18FmapWrapper(nn.Module):
    """Wraps ResNet-18 conv stages (skipping avgpool/fc) to return [B, 512, H, W]."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class EmbeddingWrapper(nn.Module):
    """Exportable inference graph: image tensor [B, 3, 256, 128] -> L2-normalized [B, 512]."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        bnneck: nn.BatchNorm1d | None = None,
        part_pool: PartFusionPool | None = None,
        flip_tta: bool = False,
        eps: float = EPS,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.part_pool = part_pool
        self.bnneck = bnneck
        self.flip_tta = bool(flip_tta)
        self.eps = float(eps)

    def _encode_once(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if self.part_pool is not None:
            features = self.part_pool(features)
        if self.bnneck is not None:
            features = self.bnneck(features)
        norm = torch.linalg.norm(features, ord=2, dim=1, keepdim=True).clamp_min(self.eps)
        return features / norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self._encode_once(x)
        if self.flip_tta:
            zf = self._encode_once(torch.flip(x, dims=[3]))
            s = z + zf
            norm = torch.linalg.norm(s, ord=2, dim=1, keepdim=True).clamp_min(self.eps)
            return s / norm
        return z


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


class CenterLoss(nn.Module):
    """Center loss (Wen et al., ECCV 2016; Luo et al., CVPRW 2019 BoT).

    Computes mean_i ||x_i - c_{y_i}||_2^2 in FP32 so it is safe under AMP.
    Callers using weight w should multiply center grads by 1/w before stepping
    the separate SGD center optimizer (zero weight decay), matching reid-strong-baseline.
    """

    def __init__(self, num_classes: int, feat_dim: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.feat_dim = int(feat_dim)
        self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim) * 0.01)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            c_f = self.centers.float()
            selected = c_f.index_select(0, labels)
            return (x_f - selected).pow(2).sum(dim=1).mean()


class ReIDTrainModel(nn.Module):
    """Fine-tuning wrapper combining 512-D backbone, optional part fusion, BNNeck, and classifier head."""

    def __init__(
        self,
        num_classes: int,
        *,
        arch: str = "resnet18",
        pretrained: bool = True,
        eps: float = EPS,
        last_stride: int = 2,
        unfreeze_all: bool = False,
        use_bnneck: bool = False,
        pooling: str = "avg",
        ibn_a: bool = False,
        part_stripes: int = 0,
        classifier_type: str = "linear",
        cosface_scale: float = 30.0,
        cosface_margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.arch = str(arch)
        self.last_stride = int(last_stride)
        self.unfreeze_all = bool(unfreeze_all)
        self.use_bnneck = bool(use_bnneck)
        self.pooling = str(pooling)
        self.ibn_a = bool(ibn_a)
        self.part_stripes = int(part_stripes)
        self.classifier_type = str(classifier_type)
        if self.classifier_type not in ("linear", "cosface"):
            raise ValueError(f"Unsupported classifier_type: {self.classifier_type!r}")
        if self.part_stripes > 0:
            raw_bb = build_resnet_backbone(
                arch=self.arch,
                pretrained=pretrained,
                last_stride=self.last_stride,
                pooling="avg",
                ibn_a=self.ibn_a,
            )
            self.backbone: nn.Module = ResNet18FmapWrapper(raw_bb)
            self.part_pool: PartFusionPool | None = PartFusionPool(
                num_stripes=self.part_stripes, pooling=self.pooling
            )
            self.aux_bns = nn.ModuleList(
                [nn.BatchNorm1d(EMBEDDING_DIM) for _ in range(1 + self.part_stripes)]
            )
            for bn in self.aux_bns:
                nn.init.constant_(bn.weight, 1.0)
                nn.init.constant_(bn.bias, 0.0)
                bn.bias.requires_grad_(False)
            self.aux_classifiers = nn.ModuleList(
                [nn.Linear(EMBEDDING_DIM, int(num_classes), bias=False) for _ in range(1 + self.part_stripes)]
            )
        else:
            self.backbone = build_resnet_backbone(
                arch=self.arch,
                pretrained=pretrained,
                last_stride=self.last_stride,
                pooling=self.pooling,
                ibn_a=self.ibn_a,
            )
            self.part_pool = None
            self.aux_bns = nn.ModuleList()
            self.aux_classifiers = nn.ModuleList()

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
        if self.part_pool is not None:
            for param in self.part_pool.parameters():
                param.requires_grad = True
        for bn in self.aux_bns:
            bn.weight.requires_grad_(True)
            bn.bias.requires_grad_(False)
        for clf in self.aux_classifiers:
            for param in clf.parameters():
                param.requires_grad = True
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
        return_aux: bool = False,
        labels: torch.Tensor | None = None,
    ):
        """Return (logits, z[, raw_features][, aux_logits_list])."""
        aux_logits: list[torch.Tensor] = []
        if self.part_pool is not None:
            fmap = self.backbone(x)
            g, parts = self.part_pool.pool_parts(fmap)
            features = self.part_pool.fuse(torch.cat([g, *parts], dim=1))
            if return_aux:
                for feat_p, bn_p, clf_p in zip([g, *parts], self.aux_bns, self.aux_classifiers):
                    aux_logits.append(clf_p(bn_p(feat_p)))
        else:
            features = self.backbone(x)
        cls_features = self.bnneck(features) if self.bnneck is not None else features
        if self.classifier_type == "cosface":
            logits = self.classifier(cls_features, labels=labels)
        else:
            logits = self.classifier(cls_features)
        norm = torch.linalg.norm(features, ord=2, dim=1, keepdim=True).clamp_min(self.eps)
        z = features / norm
        if return_raw and return_aux:
            return logits, z, features, aux_logits
        if return_raw:
            return logits, z, features
        return logits, z

    def extract_normalized(self, x: torch.Tensor) -> torch.Tensor:
        """Eval embedding matching EmbeddingWrapper / exported ONNX graph exactly."""
        features = self.backbone(x)
        if self.part_pool is not None:
            features = self.part_pool(features)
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
      - 'euclidean_wrt': Weighted Regularized Triplet (Ye et al., TPAMI 2021 AGW)
    """
    if z.ndim != 2:
        raise ValueError(f"Expected 2-D embedding batch, got shape {tuple(z.shape)}.")
    if mode not in ("cosine", "cosine_soft", "euclidean", "euclidean_soft", "euclidean_wrt"):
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

    if mode == "euclidean_wrt":
        pos_w = torch.softmax(pos_dists, dim=1)
        neg_w = torch.softmax(-neg_dists, dim=1)
        w_pos = (pos_w * d_mat.masked_fill(~pos, 0.0)).sum(dim=1)
        w_neg = (neg_w * d_mat.masked_fill(~neg, 0.0)).sum(dim=1)
        hinge = F.softplus(w_pos - w_neg)
        active_frac = float((w_pos > w_neg).float().mean().detach().item())
    elif mode.endswith("_soft"):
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
