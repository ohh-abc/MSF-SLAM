"""Scale, space and task attention preceding the unchanged YOLO DFL decoder."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect

from .dcnv3 import DCNv3


class DynamicReLU(nn.Module):
    """Input-conditioned channel activation max(a1*x+b1, a2*x+b2)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.coefficients = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1),
            nn.ReLU(), nn.Conv2d(hidden, channels * 4, 1),
        )
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        a1, a2, b1, b2 = self.coefficients(x).tanh().chunk(4, dim=1)
        return torch.maximum((1.0 + a1) * x + b1, a2 * x + b2)


class DyHeadBlock(nn.Module):
    """Learned adjacent-scale fusion -> deformable space -> channel/task attention.

    Input and output are lists of BCHW tensors with equal channel counts. Spatial
    dimensions and number of levels are preserved. P2 through P5 are supported
    without any special-case feature resizing rules.
    """

    def __init__(self, channels: int, groups: int = 4, backend: str = "auto") -> None:
        super().__init__()
        if channels <= 0 or groups <= 0 or channels % groups:
            raise ValueError("DyHead channels must be positive and divisible by groups")
        self.channels = channels
        hidden = max(channels // 4, 8)
        # Pairwise source/target descriptors learn cross-scale correlations.
        self.scale_attention = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, 1, 1),
        )
        self.level_bias = nn.Parameter(torch.zeros(3))
        self.spatial_align = DCNv3(channels, groups=groups, backend=backend)
        self.spatial_norm = nn.GroupNorm(1, channels)
        self.spatial_attention = nn.Conv2d(channels, 1, 3, padding=1)
        self.task_attention = DynamicReLU(channels)

    def forward(self, features: Sequence[Tensor]) -> list[Tensor]:
        if not features:
            raise ValueError("DyHeadBlock requires a nonempty list of feature levels")
        if any(x.ndim != 4 or x.shape[1] != self.channels for x in features):
            raise ValueError(f"All DyHead levels must be BCHW with {self.channels} channels")
        pooled = [F.adaptive_avg_pool2d(x, 1) for x in features]
        outputs: list[Tensor] = []
        for level, target in enumerate(features):
            start, end = max(level - 1, 0), min(level + 2, len(features))
            neighbors, logits = [], []
            for source_level in range(start, end):
                source = features[source_level]
                if source_level != level:
                    source = F.interpolate(source, size=target.shape[-2:], mode="bilinear", align_corners=False)
                neighbors.append(source)
                pair = torch.cat((pooled[source_level], pooled[level]), dim=1)
                logits.append(self.scale_attention(pair) + self.level_bias[source_level - level + 1])
            weights = torch.stack(logits, dim=1).softmax(dim=1)
            fused = (torch.stack(neighbors, dim=1) * weights).sum(dim=1)
            aligned = self.spatial_norm(self.spatial_align(fused))
            spatial = aligned * (2.0 * self.spatial_attention(aligned).sigmoid())
            outputs.append(self.task_attention(spatial))
        return outputs


class _TaskGate(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 4, 8)
        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1),
            nn.SiLU(), nn.Conv2d(hidden, channels, 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return x * (2.0 * self.layers(x).sigmoid())


class DyDetect(Detect):
    """DyHead refinement plus independent class/box gates on an upstream Detect.

    ``cv2``, ``cv3``, ``reg_max=16``, anchor-free decoding and DFL remain upstream
    modules. The original per-scale channels are preserved for weight transfer.
    YOLO's detection loss and TaskAlignedAssigner consume the same raw outputs.
    This implementation targets ordinary YOLO11 Detect, not end-to-end YOLOv10.
    """

    def __init__(
        self, nc: int = 80, ch: tuple[int, ...] = (), hidden: int = 64,
        blocks: int = 1, groups: int = 4, backend: str = "auto",
    ) -> None:
        if not ch or blocks < 1 or hidden < 1 or groups < 1 or hidden % groups:
            raise ValueError("DyDetect requires feature channels, >=1 blocks, and hidden divisible by groups")
        super().__init__(nc=nc, ch=ch)
        self.adapters = nn.ModuleList(Conv(c, hidden, 1) for c in ch)
        self.dyhead = nn.ModuleList(DyHeadBlock(hidden, groups, backend) for _ in range(blocks))
        self.restore = nn.ModuleList(nn.Conv2d(hidden, c, 1) for c in ch)
        self.refine_scale = nn.Parameter(torch.full((len(ch),), 0.01))
        self.regression_gates = nn.ModuleList(_TaskGate(c) for c in ch)
        self.classification_gates = nn.ModuleList(_TaskGate(c) for c in ch)

    def forward(self, x: list[Tensor]) -> list[Tensor] | tuple | Tensor:
        if self.end2end:
            raise RuntimeError("DyDetect targets YOLO11's anchor-free Detect; end2end mode is unsupported")
        if len(x) != self.nl:
            raise ValueError(f"DyDetect expects {self.nl} scales, received {len(x)}")
        common = [adapter(feature) for adapter, feature in zip(self.adapters, x)]
        for block in self.dyhead:
            common = block(common)
        refined = [feature + self.refine_scale[i] * self.restore[i](common[i]) for i, feature in enumerate(x)]
        raw = [torch.cat((self.cv2[i](self.regression_gates[i](feature)),
                          self.cv3[i](self.classification_gates[i](feature))), dim=1)
               for i, feature in enumerate(refined)]
        if self.training:
            return raw
        decoded = self._inference(raw)
        return decoded if self.export else (decoded, raw)
