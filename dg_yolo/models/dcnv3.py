"""DCNv3 with official, torchvision and differentiable portable sampling backends.

All backends share group offsets and K-normalized masks. Unlike DCNv2, there is
no learned weight per kernel point: learned 1x1 projections mix the channels.
The InternImage convention is x-major sampling order and (x, y) offsets;
``offset_scale`` scales both the regular dilation grid and the learned offsets.
"""
from __future__ import annotations

import copy
import importlib
import inspect
import logging
import os
from functools import lru_cache
from typing import Callable, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from ultralytics.nn.modules.block import C3k2

LOGGER = logging.getLogger(__name__)
BACKENDS = {"auto", "official", "torchvision", "pytorch", "conv"}


class _BackendUnavailableError(RuntimeError):
    """An operator was not loaded or dispatched; no failed CUDA launch to retry."""


def _is_cuda_execution_error(error: BaseException) -> bool:
    message = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(marker in message for marker in (
        "cuda error:", "out of memory", "illegal memory access", "device-side assert",
        "device side assert", "cublas_status", "cudnn_status", "unspecified launch failure",
    ))


def _backend_is_unavailable(error: BaseException) -> bool:
    """Only positively identified availability failures permit an auto fallback.

    CUDA errors can be asynchronous. An unknown error or failed launch may leave
    the context unusable, and OOM retries can increase peak memory. Preserve those
    original exceptions rather than attempting another CUDA sampling operator.
    """
    if _is_cuda_execution_error(error):
        return False
    message = str(error).lower()
    if isinstance(error, (_BackendUnavailableError, NotImplementedError)):
        return True
    unavailable_markers = (
        "couldn't load custom c++ ops",
        "could not run 'torchvision::deform_conv2d' with arguments from",
        "no such operator torchvision::deform_conv2d",
        "operator torchvision::deform_conv2d does not exist",
        "not compiled with cuda support",
        "not compiled with gpu support",
    )
    if isinstance(error, RuntimeError):
        return any(marker in message for marker in unavailable_markers)
    # Installed official wrappers may expose an unsupported forward ABI.
    return isinstance(error, TypeError) and "forward() takes" in message and "positional argument" in message


@lru_cache(maxsize=1)
def _official_function() -> Optional[type]:
    """Discover already installed InternImage code; never compile or install it.

    An official checkout can be exposed via PYTHONPATH. A nonstandard package
    may be selected using DG_DCNV3_FUNCTION=package.module:DCNv3Function.
    """
    candidates = ["ops_dcnv3.functions:DCNv3Function", "ops_dcnv3.functions.dcnv3_func:DCNv3Function"]
    if os.environ.get("DG_DCNV3_FUNCTION"):
        candidates.insert(0, os.environ["DG_DCNV3_FUNCTION"])
    for path in candidates:
        try:
            module_name, attr = path.split(":", 1)
            function = getattr(importlib.import_module(module_name), attr)
            if callable(getattr(function, "apply", None)):
                return function
        except (ImportError, OSError, AttributeError, ValueError):
            continue
        except RuntimeError as exc:
            if _is_cuda_execution_error(exc):
                raise
            continue
    return None


@lru_cache(maxsize=1)
def _torchvision_function() -> Optional[Callable]:
    try:
        from torchvision.ops import deform_conv2d
        from torchvision.extension import _has_ops
        return deform_conv2d if _has_ops() else None
    except (ImportError, OSError, AttributeError):
        return None
    except RuntimeError as exc:
        if _is_cuda_execution_error(exc):
            raise
        return None


def _regular_grid(kernel_size: int, dilation: int, reference: Tensor) -> Tensor:
    """Kx2 x-major regular grid, identical to InternImage's dilation grid."""
    axis = (torch.arange(kernel_size, device=reference.device, dtype=reference.dtype)
            - kernel_size // 2) * dilation
    gx, gy = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((gx, gy), dim=-1).reshape(kernel_size * kernel_size, 2)


def dcnv3_core_pytorch(
    x: Tensor, offsets: Tensor, masks: Tensor, kernel_size: int,
    stride: int = 1, dilation: int = 1, groups: int = 4, offset_scale: float = 1.0,
) -> Tensor:
    """Exact group-shared bilinear DCNv3 sampling using grid_sample.

    x: NCHW; offsets: B,G,K,2,Hout,Wout with (x,y) coordinate order;
    masks: B,G,K,Hout,Wout, already softmax-normalized along K.
    The same-padding reference center is (x_out*stride, y_out*stride).
    """
    batch, channels, height, width = x.shape
    out_h, out_w = offsets.shape[-2:]
    channels_per_group = channels // groups
    yy, xx = torch.meshgrid(
        torch.arange(out_h, device=x.device, dtype=x.dtype) * stride,
        torch.arange(out_w, device=x.device, dtype=x.dtype) * stride,
        indexing="ij",
    )
    center = torch.stack((xx, yy), dim=-1).reshape(1, 1, out_h, out_w, 1, 2)
    regular = _regular_grid(kernel_size, dilation, x).reshape(1, 1, 1, 1, -1, 2)
    delta = offsets.permute(0, 1, 4, 5, 2, 3)
    samples = center + offset_scale * (regular + delta)
    # align_corners=False: pixel i is at normalized (2*(i+0.5)/size - 1).
    grid_x = (samples[..., 0] + 0.5) * (2.0 / width) - 1.0
    grid_y = (samples[..., 1] + 0.5) * (2.0 / height) - 1.0
    grid = torch.stack((grid_x, grid_y), -1).reshape(batch * groups, out_h * out_w, -1, 2)
    grouped = x.reshape(batch * groups, channels_per_group, height, width)
    sampled = F.grid_sample(grouped, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    weights = masks.permute(0, 1, 3, 4, 2).reshape(batch * groups, 1, out_h * out_w, -1)
    return (sampled * weights).sum(-1).reshape(batch, channels, out_h, out_w)


def dcnv3_core_torchvision(
    x: Tensor, offsets: Tensor, masks: Tensor, kernel_size: int,
    stride: int = 1, dilation: int = 1, groups: int = 4, offset_scale: float = 1.0,
) -> Tensor:
    """Equivalent DCNv3 expressed by deform_conv2d with tied sampling weights.

    torchvision's order is y-major and (y,x), whereas InternImage's is x-major
    and (x,y). The explicit permutation and regular-grid correction also make
    this backend equivalent when offset_scale differs from one.
    """
    operator = _torchvision_function()
    if operator is None:
        raise _BackendUnavailableError("torchvision deform_conv2d is unavailable; select backend='pytorch'")
    batch, channels = x.shape[:2]
    out_h, out_w = offsets.shape[-2:]
    regular = _regular_grid(kernel_size, dilation, x).reshape(1, 1, -1, 2, 1, 1)
    corrected = offset_scale * offsets + (offset_scale - 1.0) * regular
    # B,G,Kx,Ky,XY,H,W -> B,G,Ky,Kx,YX,H,W -> torchvision offset channels.
    corrected = corrected.reshape(batch, groups, kernel_size, kernel_size, 2, out_h, out_w)
    corrected = corrected.transpose(2, 3)[:, :, :, :, [1, 0], :, :]
    tv_offsets = corrected.contiguous().reshape(batch, groups * kernel_size * kernel_size * 2, out_h, out_w)
    tv_masks = masks.reshape(batch, groups, kernel_size, kernel_size, out_h, out_w)
    tv_masks = tv_masks.transpose(2, 3).contiguous().reshape(batch, groups * kernel_size * kernel_size, out_h, out_w)
    # Depthwise weight grouping is independent of the G offset/mask groups.
    weight = torch.ones(channels, 1, kernel_size, kernel_size, device=x.device, dtype=x.dtype)
    return operator(x, tv_offsets, weight, stride=(stride, stride),
                    padding=(dilation * (kernel_size // 2),) * 2,
                    dilation=(dilation, dilation), mask=tv_masks)


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DCNv3(nn.Module):
    """Trainable NCHW DCNv3 with no mandatory compiled extension.

    ``auto`` prefers an installed official CUDA operator on CUDA, then a working
    torchvision operator, then PyTorch grid_sample. Explicit backends fail with
    an informative error instead of silently changing the requested behavior.
    ``conv`` is an export approximation, never an equivalent fusion.
    """

    def __init__(
        self, channels: int, kernel_size: int = 3, stride: int = 1,
        dilation: int = 1, groups: int = 4, offset_scale: float = 1.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if min(channels, groups, kernel_size, stride, dilation) < 1 or channels % groups:
            raise ValueError("DCNv3 requires positive parameters and channels divisible by groups")
        if kernel_size % 2 == 0:
            raise ValueError("DCNv3 supports odd kernel sizes with same padding")
        if backend not in BACKENDS or offset_scale <= 0:
            raise ValueError(f"Expected backend in {sorted(BACKENDS)} and offset_scale > 0")
        self.channels, self.groups = channels, groups
        self.kernel_size, self.stride, self.dilation = kernel_size, stride, dilation
        self.pad = dilation * (kernel_size // 2)
        self.offset_scale, self.backend = float(offset_scale), backend
        self.export_mode: Optional[str] = None
        self._failed_backends: set[str] = set()
        self._logged_backend: Optional[str] = None
        self.debug_checks = False
        points = kernel_size * kernel_size
        self.input_proj = nn.Conv2d(channels, channels, 1)
        self.dw_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, stride, self.pad,
                      dilation=dilation, groups=channels),
            ChannelLayerNorm(channels), nn.GELU(),
        )
        self.offset = nn.Conv2d(channels, groups * points * 2, 1)
        self.mask = nn.Conv2d(channels, groups * points, 1)
        self.output_proj = nn.Conv2d(channels, channels, 1)
        for layer in (self.offset, self.mask):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        for layer in (self.input_proj, self.output_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("static_weight", torch.full((channels, 1, kernel_size, kernel_size), 1.0 / points), persistent=False)

    def set_export_mode(self, mode: Optional[str]) -> "DCNv3":
        if mode is not None and mode not in BACKENDS:
            raise ValueError(f"Unsupported DCNv3 export mode: {mode}")
        self.export_mode = mode
        if mode == "conv":
            LOGGER.warning("DCNv3 conv export discards learned offsets/masks; re-evaluate or fine-tune the exported model")
        return self

    def set_debug_checks(self, enabled: bool = True) -> "DCNv3":
        """Enable strict numerical diagnostics; CUDA checks synchronize the device.

        This changes no parameters or sampling values. Environment variable
        DG_DCNV3_DEBUG=1 also enables it, including on previously saved modules.
        Keep it disabled for ordinary training throughput.
        """
        self.debug_checks = bool(enabled)
        return self

    def _debug_enabled(self) -> bool:
        return getattr(self, "debug_checks", False) or os.environ.get("DG_DCNV3_DEBUG", "").lower() in {
            "1", "true", "yes", "on",
        }

    def _check_sampling_numbers(self, x: Tensor, offsets: Tensor, masks: Tensor, backend: str) -> None:
        """Fail before native sampling on invalid data; never repair or clip it."""
        context = (f"DCNv3 backend={backend}, channels={self.channels}, groups={self.groups}, "
                   f"input_shape={tuple(x.shape)}, device={x.device}")
        for name, tensor in (("projected_features", x), ("offsets", offsets), ("masks", masks)):
            if not bool(torch.isfinite(tensor.detach()).all().item()):
                raise FloatingPointError(f"{context}: non-finite {name}; sampler was not launched")
        # torchvision's backward kernels cast coordinates to integer indices.
        # Coordinates far outside the image are mathematically zero samples, but
        # magnitudes beyond integer range are unsafe to pass to native kernels.
        maximum_offset = float(offsets.detach().abs().amax().item())
        regular_radius = self.dilation * (self.kernel_size // 2)
        reference_extent = self.stride * (max(offsets.shape[-2:]) - 1)
        coordinate_bound = reference_extent + self.offset_scale * (regular_radius + maximum_offset)
        if coordinate_bound >= 2**30:
            raise FloatingPointError(f"{context}: sampling-coordinate bound {coordinate_bound:.3g} "
                                     "exceeds the debug native-index safety range; sampler was not launched")

    def to_static_conv(self) -> nn.Sequential:
        """Return zero-offset/uniform-mask approximation with copied projections.

        With offset_scale=1 this matches the *initial* sampler exactly, while
        trained offsets/masks are discarded. For other scales even the initial
        regular sampling grid is approximated by the unscaled static kernel.
        """
        LOGGER.warning("Replacing DCNv3 by static convolution is approximate and requires fresh validation")
        conv = nn.Conv2d(self.channels, self.channels, self.kernel_size, self.stride,
                         self.pad, dilation=self.dilation, groups=self.channels, bias=False)
        conv = conv.to(device=self.input_proj.weight.device, dtype=self.input_proj.weight.dtype)
        with torch.no_grad():
            conv.weight.copy_(self.static_weight)
        return nn.Sequential(copy.deepcopy(self.input_proj), conv, copy.deepcopy(self.output_proj))

    def _official_core(self, x: Tensor, offsets: Tensor, masks: Tensor) -> Tensor:
        function = _official_function()
        if function is None or not x.is_cuda:
            raise _BackendUnavailableError("Official DCNv3 needs an installed InternImage CUDA extension and a CUDA input")
        batch = x.shape[0]
        out_h, out_w = offsets.shape[-2:]
        nhwc = x.permute(0, 2, 3, 1).contiguous()
        flat_offset = offsets.permute(0, 4, 5, 1, 2, 3).reshape(batch, out_h, out_w, -1).contiguous()
        flat_mask = masks.permute(0, 3, 4, 1, 2).reshape(batch, out_h, out_w, -1).contiguous()
        arguments = (
            nhwc, flat_offset, flat_mask, self.kernel_size, self.kernel_size,
            self.stride, self.stride, self.pad, self.pad, self.dilation, self.dilation,
            self.groups, self.channels // self.groups, self.offset_scale, 256,
        )
        # Older official wrappers predate remove_center; do not impose a newer
        # wrapper ABI on an already installed working CUDA extension.
        signature = inspect.signature(function.forward)
        if "remove_center" in signature.parameters:
            arguments += (0,)
        output = function.apply(*arguments)
        return output.permute(0, 3, 1, 2).contiguous()

    def _sample(self, x: Tensor, offsets: Tensor, masks: Tensor) -> Tensor:
        mode = self.export_mode or self.backend
        if self._debug_enabled():
            self._check_sampling_numbers(x, offsets, masks, mode)
        candidates = [mode] if mode != "auto" else (
            (["official"] if x.is_cuda else []) + ["torchvision", "pytorch"])
        for backend in candidates:
            if backend in self._failed_backends and mode == "auto":
                continue
            try:
                if backend == "official":
                    result = self._official_core(x, offsets, masks)
                elif backend == "torchvision":
                    result = dcnv3_core_torchvision(x, offsets, masks, self.kernel_size,
                                                self.stride, self.dilation, self.groups, self.offset_scale)
                elif backend == "pytorch":
                    result = dcnv3_core_pytorch(x, offsets, masks, self.kernel_size,
                                              self.stride, self.dilation, self.groups, self.offset_scale)
                else:
                    raise RuntimeError(f"Unexpected sampling backend {backend}")
                if self._logged_backend != backend:
                    LOGGER.info("DCNv3 backend: %s (channels=%d, groups=%d)", backend, self.channels, self.groups)
                    self._logged_backend = backend
                return result
            except (RuntimeError, NotImplementedError, OSError, TypeError) as exc:
                if mode == "auto" and backend != "pytorch" and _backend_is_unavailable(exc):
                    self._failed_backends.add(backend)
                    LOGGER.warning("DCNv3 %s unavailable, trying fallback: %s", backend, exc)
                    continue
                LOGGER.error("DCNv3 %s failed (channels=%d, groups=%d, input=%s); "
                             "preserving the original error and stopping without backend fallback",
                             backend, self.channels, self.groups, tuple(x.shape))
                raise
        raise RuntimeError("No usable DCNv3 backend")

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"DCNv3 expects BCHW with C={self.channels}, got {tuple(x.shape)}")
        projected = self.input_proj(x)
        if (self.export_mode or self.backend) == "conv":
            static = F.conv2d(projected, self.static_weight.to(dtype=projected.dtype),
                              stride=self.stride, padding=self.pad, dilation=self.dilation, groups=self.channels)
            return self.output_proj(static)
        features = self.dw_conv(x)
        batch, _, out_h, out_w = features.shape
        points = self.kernel_size * self.kernel_size
        raw_offsets = self.offset(features).reshape(batch, self.groups, points, 2, out_h, out_w)
        raw_masks = self.mask(features).reshape(batch, self.groups, points, out_h, out_w)
        output_dtype = projected.dtype
        # Sampling and softmax stay FP32 under AMP. Projections retain mixed precision.
        compute_dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            masks = raw_masks.to(compute_dtype).softmax(dim=2)
            sampled = self._sample(projected.to(compute_dtype), raw_offsets.to(compute_dtype), masks)
        return self.output_proj(sampled.to(output_dtype))


class DCNv3_C3k2(C3k2):
    """Keep upstream C3k2 weights and refine its output with a DCNv3 residual.

    The small learned residual scale permits useful pretrained transfer without
    discarding the original cv1, cv2 and m children or blocking DCN gradients.
    """

    def __init__(
        self, c1: int, c2: int, n: int = 1, c3k: bool = False,
        e: float = 0.5, g: int = 1, shortcut: bool = True,
        groups: int = 4, backend: str = "auto",
    ) -> None:
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        if c2 % groups:
            raise ValueError(f"DCNv3_C3k2 c2={c2} must be divisible by groups={groups}")
        self.dcn = DCNv3(c2, groups=groups, backend=backend)
        self.residual_scale = nn.Parameter(torch.tensor(0.01))

    def forward(self, x: Tensor) -> Tensor:
        features = super().forward(x)
        return features + self.residual_scale * self.dcn(features)

    def forward_split(self, x: Tensor) -> Tensor:
        """Exporter substitutes C2f.forward_split, so preserve the DCN residual."""
        features = super().forward_split(x)
        return features + self.residual_scale * self.dcn(features)
