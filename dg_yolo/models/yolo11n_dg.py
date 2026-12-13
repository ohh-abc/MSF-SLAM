"""Version-checked Ultralytics extension, architecture switches and COCO transfer.

The installed package is never edited. We extend its parser AST in an isolated
namespace, preserving all upstream channel/depth scaling and special cases.
"""
from __future__ import annotations

import ast
import inspect
import logging
import math
import os
import re
import tempfile
import textwrap
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import nn

from utils.common import ROOT, load_yaml, resolve_path
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn import tasks
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import torch_utils

from .repconv import RepConv
from .dcnv3 import DCNv3, DCNv3_C3k2
from .dyhead import DyDetect, DyHeadBlock

LOGGER = logging.getLogger(__name__)
TESTED_VERSION = "8.3.231"
ABLATIONS = {
    "baseline": dict(repconv=False, dcnv3=False, dyhead=False, p2=False),
    "repconv": dict(repconv=True, dcnv3=False, dyhead=False, p2=False),
    "dcnv3": dict(repconv=False, dcnv3=True, dyhead=False, p2=False),
    "dyhead": dict(repconv=False, dcnv3=False, dyhead=True, p2=False),
    "p2": dict(repconv=False, dcnv3=False, dyhead=False, p2=True),
    "full": dict(repconv=True, dcnv3=True, dyhead=True, p2=True),
}
_REGISTERED = False


class _ParserExtension(ast.NodeTransformer):
    """Add custom modules without copying or simplifying the upstream parser."""
    def __init__(self) -> None:
        self.found: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        self.generic_visit(node)
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in {"base_modules", "repeat_modules"}:
                added = ["RepConv", "DCNv3_C3k2"] if target.id == "base_modules" else ["DCNv3_C3k2"]
                node.value = ast.BinOp(node.value, ast.BitOr(), ast.Set([ast.Name(n, ast.Load()) for n in added]))
                self.found.add(target.id)
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if (isinstance(node.left, ast.Name) and node.left.id == "m" and len(node.ops) == 1
                and isinstance(node.ops[0], ast.Is) and isinstance(node.comparators[0], ast.Name)
                and node.comparators[0].id == "C3k2"):
            node.ops = [ast.In()]
            node.comparators = [ast.Tuple([ast.Name("C3k2", ast.Load()), ast.Name("DCNv3_C3k2", ast.Load())], ast.Load())]
            self.found.add("c3k2")
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        if (isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "m" and len(node.test.comparators) == 1
                and isinstance(node.test.comparators[0], ast.Name) and node.test.comparators[0].id == "AIFI"):
            custom = ast.parse('''
if m is DyDetect:
    args = [args[0], [ch[x] for x in f], *args[1:]]
    m.legacy = legacy
    c2 = ch[f[-1]]
elif m is DCNv3:
    c2 = ch[f]
    args = [c2, *args]
''').body[0]
            custom.orelse[0].orelse = [node]
            self.found.add("heads")
            return custom
        return node


def register_modules() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    if ultralytics.__version__ != TESTED_VERSION:
        raise RuntimeError(f"This parser extension is verified for ultralytics=={TESTED_VERSION}; "
                           f"found {ultralytics.__version__}. Run setup_conda.ps1 to install the pinned release; "
                           "torch/torchvision/CUDA are preserved.")
    original = tasks.parse_model
    tree = ast.parse(inspect.getsource(original))
    extension = _ParserExtension()
    tree = extension.visit(tree)
    expected = {"base_modules", "repeat_modules", "c3k2", "heads"}
    if extension.found != expected:
        raise RuntimeError(f"Ultralytics parser changed: expected {expected}, found {extension.found}")
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace.update(RepConv=RepConv, DCNv3=DCNv3, DCNv3_C3k2=DCNv3_C3k2,
                     DyDetect=DyDetect, DyHeadBlock=DyHeadBlock)
    exec(compile(tree, "<dg_yolo_parse_model>", "exec"), namespace)
    tasks.parse_model = namespace["parse_model"]
    # Expose new names for tooling; leave upstream RepConv identity untouched.
    for name in ("DCNv3", "DCNv3_C3k2", "DyDetect", "DyHeadBlock"):
        setattr(tasks, name, namespace[name])
    # Upstream THOP probing uses torch.empty. Uninitialized values can overflow
    # learned offsets and crash a native deformable sampler before training.
    # Keep the upstream profiling algorithm but initialize its probe tensors.
    original_flops = torch_utils.get_flops
    profile_source = inspect.getsource(original_flops)
    if "torch.empty(" not in profile_source:
        raise RuntimeError("Ultralytics profiling API changed; audit the initialized-input patch.")
    profile_namespace = dict(original_flops.__globals__)
    exec(compile(profile_source.replace("torch.empty(", "torch.zeros("),
                 "<dg_initialized_flops_probe>", "exec"), profile_namespace)
    initialized_flops = profile_namespace["get_flops"]

    def dispatch_flops(model: nn.Module, imgsz: Any = 640) -> float:
        if any(isinstance(module, DCNv3) for module in model.modules()):
            return initialized_flops(model, imgsz)
        return original_flops(model, imgsz)

    torch_utils.get_flops = dispatch_flops
    # Final validation and prediction warm up AutoBackend with torch.empty too.
    # Only replace the artificial allocation for models containing our DCNv3;
    # the upstream loop, dtype/device selection and NMS warmup stay intact.
    original_warmup = AutoBackend.warmup
    warmup_tree = ast.parse(textwrap.dedent(inspect.getsource(original_warmup)))

    class _InitializeWarmupProbe(ast.NodeTransformer):
        replacements = 0

        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "empty"
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"):
                node.func.attr = "zeros"
                self.replacements += 1
            return node

    initialize_probe = _InitializeWarmupProbe()
    warmup_tree = initialize_probe.visit(warmup_tree)
    if initialize_probe.replacements != 1:
        raise RuntimeError("Ultralytics AutoBackend warmup changed; audit the initialized-input patch.")
    ast.fix_missing_locations(warmup_tree)
    warmup_namespace = dict(original_warmup.__globals__)
    exec(compile(warmup_tree, "<dg_initialized_backend_warmup>", "exec"), warmup_namespace)
    initialized_warmup = warmup_namespace["warmup"]

    def dispatch_warmup(self: AutoBackend, imgsz: tuple[int, int, int, int] = (1, 3, 640, 640)) -> None:
        model = getattr(self, "model", None)
        contains_dcn = isinstance(model, nn.Module) and any(
            isinstance(module, DCNv3) or getattr(module, "original_name", None) == "DCNv3"
            for module in model.modules()
        )
        if contains_dcn:
            return initialized_warmup(self, imgsz)
        return original_warmup(self, imgsz)

    AutoBackend.warmup = dispatch_warmup
    _REGISTERED = True


def expand_config(config: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Construct full P2 PAN-FPN or the original three-level YOLO11n neck."""
    d = deepcopy(config)
    if "dg" not in d:
        return d
    flags = dict(d["dg"])
    flags.update({k: v for k, v in overrides.items() if v is not None})
    flags.setdefault("backend", "auto")
    d["dg"] = flags
    backbone = [
        [-1, 1, "Conv", [64, 3, 2]], [-1, 1, "Conv", [128, 3, 2]],
        [-1, 2, "C3k2", [256, False, .25]], [-1, 1, "Conv", [256, 3, 2]],
        [-1, 2, "C3k2", [512, False, .25]], [-1, 1, "Conv", [512, 3, 2]],
        [-1, 2, "C3k2", [512, True]], [-1, 1, "Conv", [1024, 3, 2]],
        [-1, 2, "C3k2", [1024, True]], [-1, 1, "SPPF", [1024, 5]],
        [-1, 2, "C2PSA", [1024]],
    ]
    head = [
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, 6], 1, "Concat", [1]],
        [-1, 2, "C3k2", [512, False]],
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, 4], 1, "Concat", [1]],
        [-1, 2, "C3k2", [256, False]],
    ]
    if flags.get("p2", True):
        head += [
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, 2], 1, "Concat", [1]],
            [-1, 2, "C3k2", [128, False]],  # 19: P2 /4
            [-1, 1, "Conv", [128, 3, 2]], [[-1, 16], 1, "Concat", [1]],
            [-1, 2, "C3k2", [256, False]],  # 22: P3 /8
            [-1, 1, "Conv", [256, 3, 2]], [[-1, 13], 1, "Concat", [1]],
            [-1, 2, "C3k2", [512, False]],  # 25: P4 /16
            [-1, 1, "Conv", [512, 3, 2]], [[-1, 10], 1, "Concat", [1]],
            [-1, 2, "C3k2", [1024, True]],  # 28: P5 /32
        ]
        sources = [19, 22, 25, 28]
    else:
        head += [
            [-1, 1, "Conv", [256, 3, 2]], [[-1, 13], 1, "Concat", [1]],
            [-1, 2, "C3k2", [512, False]],
            [-1, 1, "Conv", [512, 3, 2]], [[-1, 10], 1, "Concat", [1]],
            [-1, 2, "C3k2", [1024, True]],
        ]
        sources = [16, 19, 22]
    if flags.get("repconv", True):
        for idx in (3, 5, 7):
            backbone[idx][2] = "RepConv"
        for layer in head:
            if layer[2] == "Conv" and layer[3][1] == 3:
                layer[2] = "RepConv"
    if flags.get("dcnv3", True):
        for idx in (4, 6, 8):
            backbone[idx][2] = "DCNv3_C3k2"
            # Pad the conventional C3k2 arguments, then custom groups/backend.
            base = backbone[idx][3]
            base.extend([.5] if len(base) == 2 else [])
            base.extend([1, True, int(flags.get("groups", 4)), flags["backend"]])
    if flags.get("dyhead", True):
        head.append([sources, 1, "DyDetect", [d["nc"], int(flags.get("hidden", 64)),
                                              int(flags.get("blocks", 1)), int(flags.get("groups", 4)), flags["backend"]]])
    else:
        head.append([sources, 1, "Detect", [d["nc"]]])
    d.update(backbone=backbone, head=head, scale="n")
    return d


def fuse_repconv(model: nn.Module) -> int:
    count = 0
    model.eval()
    for module in list(model.modules()):
        if isinstance(module, RepConv) and not getattr(module, "deploy", False):
            module.switch_to_deploy()
            count += 1
    return count


def transfer_pretrained(target: nn.Module, source: nn.Module) -> dict[str, int]:
    """Map backbone, PAN levels and P3-P5 regression branches by meaning/shape."""
    src = source.float().state_dict()
    dst = target.state_dict()
    p2 = bool(getattr(target, "yaml", {}).get("dg", {}).get("p2", False))
    source_p2 = bool(getattr(source, "yaml", {}).get("dg", {}).get("p2", False))
    index_map = {i: i for i in range(17)}
    if p2 and not source_p2:
        index_map.update({17: 23, 18: 24, 19: 25, 20: 26, 21: 27, 22: 28, 23: 29})
    elif source_p2 and not p2:
        index_map.update({23: 17, 24: 18, 25: 19, 26: 20, 27: 21, 28: 22, 29: 23})
    else:
        index_map.update({i: i for i in range(17, len(source.model))})
    chosen: dict[str, torch.Tensor] = {}
    touched_rep: set[str] = set()
    for key, tensor in src.items():
        mapped = key
        match = re.match(r"model\.(\d+)\.(.+)", key)
        if not match or int(match[1]) not in index_map:
            continue
        old = int(match[1])
        rest = match[2]
        shift = int(p2) - int(source_p2)
        if old == len(source.model) - 1 and shift:
            scale_key = re.match(r"(cv[23]|adapters|restore|regression_gates|classification_gates)\.(\d+)\.(.*)", rest)
            if scale_key:
                new_scale = int(scale_key[2]) + shift
                if new_scale < 0:
                    continue
                rest = f"{scale_key[1]}.{new_scale}.{scale_key[3]}"
        prefix = f"model.{index_map[old]}."
        module = target.model[index_map[old]]
        original_module = source.model[old]
        if isinstance(module, RepConv) and not isinstance(original_module, RepConv):
            rest = "conv1." + rest
            touched_rep.add(prefix[:-1])
        elif isinstance(original_module, RepConv) and not isinstance(module, RepConv):
            # Transfer the main branch as an initialization; this is not deploy fusion.
            if not rest.startswith("conv1."):
                continue
            rest = rest[len("conv1."):]
        mapped = prefix + rest
        if mapped in dst and dst[mapped].shape == tensor.shape:
            chosen[mapped] = tensor
    target.load_state_dict(chosen, strict=False)
    # Neutral secondary branches preserve the transferred Conv+BN output.
    for name, module in target.named_modules():
        if name in touched_rep:
            with torch.no_grad():
                module.conv2.bn.weight.zero_()
                module.conv2.bn.bias.zero_()
                if module.bn is not None:
                    module.bn.weight.zero_()
                    module.bn.bias.zero_()
    report = {"matched_tensors": len(chosen), "target_tensors": len(dst),
              "matched_parameters_and_buffers": sum(v.numel() for v in chosen.values()),
              "target_parameters_and_buffers": sum(v.numel() for v in dst.values())}
    LOGGER.info("Pretrained transfer: %s; incompatible/new layers remain initialized", report)
    target.transfer_report = report
    return report


class DgDetectionModel(DetectionModel):
    def __init__(self, cfg: str | dict = "configs/yolo11n-dg.yaml", ch: int = 3,
                 nc: int | None = None, verbose: bool = True) -> None:
        register_modules()
        d = load_yaml(cfg) if not isinstance(cfg, dict) else deepcopy(cfg)
        if nc is not None:
            d["nc"] = nc
        super().__init__(expand_config(d), ch=ch, nc=nc, verbose=verbose)

    def load(self, weights: Any, verbose: bool = True) -> None:
        source = weights["model"] if isinstance(weights, dict) else weights
        transfer_pretrained(self, source)

    def fuse(self, verbose: bool = True) -> DgDetectionModel:
        fuse_repconv(self)
        return super().fuse(verbose=verbose)


def _snapshot_optimizer_state(value: Any) -> Any:
    """Copy optimizer tensors to CPU without the upstream FP16 compression."""
    if isinstance(value, torch.Tensor):
        dtype = torch.float32 if value.dtype in {torch.float16, torch.bfloat16} else value.dtype
        return value.detach().to(device="cpu", dtype=dtype, copy=True)
    if isinstance(value, Mapping):
        return {key: _snapshot_optimizer_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot_optimizer_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_optimizer_state(item) for item in value)
    return deepcopy(value)


def _snapshot_fp32_model(model: nn.Module) -> nn.Module:
    """Keep large but finite BN statistics representable in checkpoint storage."""
    return deepcopy(model).float().cpu()


def _assert_finite_checkpoint(checkpoint: Mapping[str, Any]) -> None:
    """Reject invalid snapshots before a healthy checkpoint can be overwritten.

    Snapshots are on CPU, so this performs no extra per-minibatch device sync.
    Parameters and all buffers, including nonpersistent ones, are checked.
    No value is clipped, replaced or repaired.
    """
    failures: list[str] = []

    def check_tensor(path: str, tensor: torch.Tensor) -> None:
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(torch.isfinite(tensor).all().item()):
            failures.append(path)

    for key in ("model", "ema"):
        model = checkpoint.get(key)
        if isinstance(model, nn.Module):
            for name, tensor in model.named_parameters():
                check_tensor(f"{key}.{name}", tensor)
            for name, tensor in model.named_buffers():
                check_tensor(f"{key}.{name}", tensor)

    def check_tree(path: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            check_tensor(path, value)
        elif isinstance(value, float) and not math.isfinite(value):
            failures.append(path)
        elif isinstance(value, Mapping):
            for key, item in value.items():
                check_tree(f"{path}.{key}", item)
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                check_tree(f"{path}.{index}", item)

    check_tree("optimizer", checkpoint.get("optimizer"))
    check_tree("scaler", checkpoint.get("scaler"))
    if failures:
        shown = ", ".join(failures[:8])
        raise FloatingPointError(f"Refusing to save non-finite checkpoint tensors ({len(failures)}): {shown}; "
                                 "existing checkpoint files were preserved")


def _atomic_checkpoint_write(path: str | Path, data: bytes) -> int:
    """Write a complete sibling temporary file, then atomically replace its target."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                                 dir=str(destination.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            count = stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        return count
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                LOGGER.warning("Could not remove temporary checkpoint %s", temporary, exc_info=True)


def _serialize_checked_checkpoint(checkpoint: Mapping[str, Any], buffer: Any) -> None:
    _assert_finite_checkpoint(checkpoint)
    torch.save(checkpoint, buffer)


def _save_checked_checkpoint(checkpoint: Mapping[str, Any], destination: str | Path) -> None:
    import io

    buffer = io.BytesIO()
    _serialize_checked_checkpoint(checkpoint, buffer)
    _atomic_checkpoint_write(destination, buffer.getvalue())


@lru_cache(maxsize=None)
def _clone_precision_method(original: Any, operation: str) -> Any:
    """Isolate the pinned upstream policy while changing only storage precision."""
    if ultralytics.__version__ != TESTED_VERSION:
        raise RuntimeError(f"FP32 checkpoint policy requires ultralytics=={TESTED_VERSION}")
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    counts: dict[str, int] = {}

    class _PrecisionExtension(ast.NodeTransformer):
        def mark(self, name: str) -> None:
            counts[name] = counts.get(name, 0) + 1

        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if operation == "save":
                if isinstance(node.func, ast.Attribute) and node.func.attr == "half":
                    receiver = node.func.value
                    if not (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name)
                            and receiver.func.id == "deepcopy" and len(receiver.args) == 1):
                        raise RuntimeError("Upstream EMA snapshot changed; audit the FP32 checkpoint policy")
                    self.mark("ema")
                    return ast.copy_location(ast.Call(ast.Name("_snapshot_fp32_model", ast.Load()),
                                                      receiver.args, []), node)
                if isinstance(node.func, ast.Name) and node.func.id == "convert_optimizer_state_dict_to_fp16":
                    receiver = node.args[0]
                    if not (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name)
                            and receiver.func.id == "deepcopy" and len(receiver.args) == 1):
                        raise RuntimeError("Upstream optimizer snapshot changed; audit the FP32 checkpoint policy")
                    self.mark("optimizer")
                    return ast.copy_location(ast.Call(ast.Name("_snapshot_optimizer_state", ast.Load()),
                                                      receiver.args, []), node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == "write_bytes":
                    self.mark("atomic")
                    return ast.copy_location(ast.Call(ast.Name("_atomic_checkpoint_write", ast.Load()),
                                                      [node.func.value, *node.args], node.keywords), node)
            elif operation == "strip" and isinstance(node.func, ast.Attribute) and node.func.attr == "half":
                self.mark("model")
                node.func.attr = "float"
            if (operation in {"save", "strip"} and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
                    and node.func.attr == "save"):
                self.mark("serialize")
                node.func = ast.Name("_serialize_checked_checkpoint" if operation == "save"
                                     else "_save_checked_checkpoint", ast.Load())
            if operation == "final" and isinstance(node.func, ast.Name) and node.func.id == "strip_optimizer":
                self.mark("strip")
            return node

    tree = _PrecisionExtension().visit(tree)
    expected = {"save": {"ema": 1, "optimizer": 1, "serialize": 1, "atomic": 3},
                "strip": {"model": 1, "serialize": 1}, "final": {"strip": 2}}[operation]
    if counts != expected:
        raise RuntimeError(f"Upstream {operation} changed: expected {expected}, found {counts}; "
                           "audit the FP32 checkpoint policy")
    if operation == "strip":
        # Audit before stripping clears optimizer/EMA fields, and before any
        # replacement of the original on-disk checkpoint can take place.
        function = tree.body[0]
        if not isinstance(function, ast.FunctionDef):
            raise RuntimeError("Upstream strip_optimizer is no longer a Python function")
        for index, statement in enumerate(function.body):
            if (isinstance(statement, ast.If) and isinstance(statement.test, ast.Call)
                    and isinstance(statement.test.func, ast.Attribute)
                    and isinstance(statement.test.func.value, ast.Name)
                    and statement.test.func.value.id == "x" and statement.test.func.attr == "get"):
                function.body.insert(index, ast.Expr(ast.Call(ast.Name("_assert_finite_checkpoint", ast.Load()),
                                                              [ast.Name("x", ast.Load())], [])))
                break
        else:
            raise RuntimeError("Upstream strip_optimizer structure changed; audit the FP32 checkpoint policy")
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace.update(_snapshot_fp32_model=_snapshot_fp32_model,
                     _snapshot_optimizer_state=_snapshot_optimizer_state,
                     _serialize_checked_checkpoint=_serialize_checked_checkpoint,
                     _atomic_checkpoint_write=_atomic_checkpoint_write,
                     _assert_finite_checkpoint=_assert_finite_checkpoint,
                     _save_checked_checkpoint=_save_checked_checkpoint,
                     strip_optimizer=_strip_optimizer_fp32)
    exec(compile(tree, f"<dg_fp32_{operation}>", "exec"), namespace)
    return namespace[original.__name__]


def _strip_optimizer_fp32(f: str | Path = "best.pt", s: str = "",
                          updates: dict[str, Any] | None = None) -> dict[str, Any]:
    return _clone_precision_method(torch_utils.strip_optimizer, "strip")(f, s, updates)


class DgDetectionTrainer(DetectionTrainer):
    def __init__(self, *args: Any, dg_runtime: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self.dg_runtime = deepcopy(dg_runtime or {})
        super().__init__(*args, **kwargs)

    def check_resume(self, overrides: dict[str, Any]) -> None:
        super().check_resume(overrides)
        if not self.resume:
            return
        runtime = getattr(self, "dg_runtime", {})
        recovery = runtime.get("resume_overrides", {})
        if not isinstance(recovery, dict) or set(recovery) - {"amp", "lr0", "nbs", "workers"}:
            raise ValueError("resume_overrides supports only amp, lr0, nbs and workers")
        for key, value in recovery.items():
            if key == "amp" and not isinstance(value, bool):
                raise ValueError("Resume AMP override must be a boolean")
            if key == "lr0" and (isinstance(value, bool) or not isinstance(value, (int, float))
                                 or not math.isfinite(value) or value <= 0):
                raise ValueError("Resume lr0 must be finite and positive")
            if key in {"nbs", "workers"} and (isinstance(value, bool) or not isinstance(value, int)
                                              or value < (1 if key == "nbs" else 0)):
                raise ValueError(f"Invalid resume {key} override")
            setattr(self.args, key, value)
        self.dg_resume_overrides = dict(recovery)
        name = runtime.get("resume_name")
        if name:
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                raise ValueError("--resume-name must be a simple run name, without directory separators")
            source_dir = Path(self.args.save_dir).resolve()
            destination = resolve_path(self.args.project) / name
            if destination.resolve() != source_dir and destination.exists() and any(destination.iterdir()):
                raise FileExistsError(f"Recovery directory is not empty: {destination}; choose another --resume-name")
            self.args.name, self.args.save_dir = name, str(destination)
            self.args.exist_ok = True
            LOGGER.info("Resume output directory: %s (checkpoint source: %s)", destination, source_dir)
        LOGGER.info("Effective resume overrides: %s", recovery)

    def _load_checkpoint_state(self, ckpt: dict[str, Any]) -> None:
        super()._load_checkpoint_state(ckpt)
        recovery = getattr(self, "dg_resume_overrides", {})
        if "lr0" in recovery:
            previous_lr0 = float(ckpt.get("train_args", {}).get("lr0", self.args.lr0))
            ratio = float(self.args.lr0) / previous_lr0
            bases = []
            for group in self.optimizer.param_groups:
                base = float(group.get("initial_lr", previous_lr0)) * ratio
                group["initial_lr"] = base
                group["lr"] = float(group["lr"]) * ratio
                bases.append(base)
            self.scheduler.base_lrs = bases
            LOGGER.info("Restored optimizer moments; rebased learning-rate schedule from %g to %g",
                        previous_lr0, self.args.lr0)

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0,
                       mode: str = "train") -> Any:
        if mode == "val":
            # Upstream doubles validation batch. DCNv3 sampling remains FP32
            # under AMP, so keep validation within the training batch budget.
            per_device_batch = max(1, self.batch_size // max(1, self.world_size))
            batch_size = min(batch_size, per_device_batch)
        return super().get_dataloader(dataset_path, batch_size, rank, mode)

    def _mark_validation(self) -> None:
        self.dg_last_batch = {
            "phase": "validation",
            "epoch": int(getattr(self, "epoch", 0)) + 1,
            "batch_size": getattr(getattr(self, "test_loader", None), "batch_size", None),
            "note": "Validation minibatch image paths are unavailable; this is not the last training batch.",
        }

    def validate(self) -> Any:
        self._mark_validation()
        # BaseValidator forces half() on the live EMA whenever trainer.amp=True.
        # Large finite FP32 running_var would become Inf permanently. Training
        # autocast and the scaler remain enabled outside this validation scope.
        training_amp = getattr(self, "amp", False)
        self.amp = False
        try:
            return super().validate()
        finally:
            self.amp = training_amp

    def final_eval(self) -> None:
        self._mark_validation()
        training_amp = getattr(self, "amp", False)
        self.amp = False
        validator = getattr(self, "validator", None)
        if validator is not None:
            validator.args.half = False
        try:
            upstream = super().final_eval
            # Resolve the bound method dynamically to preserve custom callable
            # wrappers; ordinary Ultralytics methods use isolated globals.
            if inspect.ismethod(upstream):
                return _clone_precision_method(upstream.__func__, "final")(self)
            return upstream()
        finally:
            self.amp = training_amp

    def save_model(self) -> None:
        upstream = super().save_model
        return _clone_precision_method(upstream.__func__, "save")(self)

    def preprocess_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        # Keep CPU metadata only: retaining a batch tensor here would extend its
        # lifetime and increase the very memory pressure this record diagnoses.
        self._dg_batch_counter = getattr(self, "_dg_batch_counter", 0) + 1
        self.dg_last_batch = {
            "phase": "train",
            "global_batch": self._dg_batch_counter,
            "epoch": int(getattr(self, "epoch", 0)) + 1,
            "input_shape_before_preprocess": list(batch["img"].shape),
            "instances": int(batch["cls"].shape[0]),
            "image_files": [str(path) for path in batch.get("im_file", [])],
        }
        result = super().preprocess_batch(batch)
        self.dg_last_batch["input_shape"] = list(result["img"].shape)
        return result

    def get_model(self, cfg: Any = None, weights: Any = None, verbose: bool = True) -> nn.Module:
        model = DgDetectionModel(cfg, ch=self.data.get("channels", 3), nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model


class DgYOLO(YOLO):
    @property
    def task_map(self) -> dict:
        mapping = super().task_map
        mapping["detect"] = dict(mapping["detect"], model=DgDetectionModel, trainer=DgDetectionTrainer)
        return mapping


def load_model(model: str | Path = "configs/yolo11n-dg.yaml", **kwargs: Any) -> DgYOLO:
    register_modules()
    path = resolve_path(model)
    # Known Ultralytics weight asset names may be downloaded on explicit request.
    value = str(path) if path.exists() else str(model)
    return DgYOLO(value, task="detect", **kwargs)


def build_model(config: str | Path, ablation: str = "full", nc: int = 3,
                output: str | Path | None = None, **switches: Any) -> DgYOLO:
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation: {ablation}")
    d = load_yaml(config)
    d["nc"] = nc
    d.setdefault("dg", {}).update(ABLATIONS[ablation])
    d["dg"].update({k: v for k, v in switches.items() if v is not None})
    d = expand_config(d)
    import yaml
    destination = resolve_path(output or ROOT / ".cache" / "models" / f"yolo11n-{ablation}.yaml")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return load_model(destination)
