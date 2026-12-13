"""Train-time RepVGG branches with exact BatchNorm folding for inference."""
from __future__ import annotations

import logging
from typing import Optional, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)


class _ConvBN(nn.Module):
    """Named children allow pretrained Conv/BN weights to be copied explicitly."""

    def __init__(self, c1: int, c2: int, k: int, s: int, p: int, g: int, d: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(self.conv(x))


class RepConv(nn.Module):
    """3x3+1x1+optional identity branches, fused exactly using BN running statistics.

    The identity branch exists only when shape and stride permit it. ``d`` denotes
    dilation; the 1x1 branch becomes the center tap of the fused dilated kernel.
    ``switch_to_deploy`` requires eval mode, because batch statistics cannot be
    represented by a fixed inference convolution.
    """

    default_act = nn.SiLU()

    def __init__(
        self, c1: int, c2: int, k: int = 3, s: int = 1,
        p: Optional[int] = None, g: int = 1, d: int = 1,
        act: Union[bool, nn.Module] = True, deploy: bool = False,
    ) -> None:
        super().__init__()
        if k != 3 or min(c1, c2, s, g, d) < 1 or c1 % g or c2 % g:
            raise ValueError("RepConv requires k=3, positive dimensions, and channels divisible by groups")
        p = d if p is None else p
        if p != d:
            raise ValueError("RepConv supports same-padding only (p must equal dilation)")
        self.c1, self.c2, self.k, self.s, self.p, self.g, self.d = c1, c2, k, s, p, g, d
        self.deploy = deploy
        self.act = nn.SiLU() if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        if deploy:
            self.conv = nn.Conv2d(c1, c2, 3, s, p, dilation=d, groups=g, bias=True)
        else:
            self.conv1 = _ConvBN(c1, c2, 3, s, p, g, d)
            self.conv2 = _ConvBN(c1, c2, 1, s, 0, g)
            self.bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(c1) if c1 == c2 and s == 1 else None

    def forward(self, x: Tensor) -> Tensor:
        if self.deploy:
            return self.forward_fuse(x)
        identity = self.bn(x) if self.bn is not None else 0
        return self.act(self.conv1(x) + self.conv2(x) + identity)

    def forward_fuse(self, x: Tensor) -> Tensor:
        return self.act(self.conv(x))

    def _fuse_branch(self, branch: Optional[nn.Module]) -> tuple[Tensor, Tensor]:
        ref = self.conv1.conv.weight
        if branch is None:
            return torch.zeros_like(ref), torch.zeros(self.c2, device=ref.device, dtype=ref.dtype)
        if isinstance(branch, _ConvBN):
            kernel, bn = branch.conv.weight, branch.bn
        elif isinstance(branch, nn.BatchNorm2d):
            kernel = torch.zeros_like(ref)
            channels_per_group = self.c1 // self.g
            index = torch.arange(self.c2, device=ref.device)
            kernel[index, index % channels_per_group, 1, 1] = 1
            bn = branch
        else:
            raise TypeError(f"Unexpected fusion branch {type(branch).__name__}")
        scale = bn.weight / (bn.running_var + bn.eps).sqrt()
        return kernel * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale

    def get_equivalent_kernel_bias(self) -> tuple[Tensor, Tensor]:
        if self.deploy:
            return self.conv.weight, self.conv.bias
        k3, b3 = self._fuse_branch(self.conv1)
        k1, b1 = self._fuse_branch(self.conv2)
        ki, bi = self._fuse_branch(self.bn)
        return k3 + F.pad(k1, (1, 1, 1, 1)) + ki, b3 + b1 + bi

    @torch.no_grad()
    def switch_to_deploy(self) -> "RepConv":
        if self.deploy:
            return self
        if self.training:
            raise RuntimeError("Call RepConv.eval() before fusing its BatchNorm branches")
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            self.c1, self.c2, 3, self.s, self.p, dilation=self.d, groups=self.g, bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        self.conv.weight.copy_(kernel)
        self.conv.bias.copy_(bias)
        del self.conv1, self.conv2, self.bn
        self.deploy = True
        LOGGER.debug("Fused RepConv(%d -> %d, stride=%d)", self.c1, self.c2, self.s)
        return self

    def fuse_conv(self) -> "RepConv":
        return self.switch_to_deploy()

    def fuse_convs(self) -> "RepConv":
        return self.switch_to_deploy()

    def fuse(self) -> "RepConv":
        return self.switch_to_deploy()
