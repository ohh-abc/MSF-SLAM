"""Read-only audits of raw checkpoint tensors before model conversion or fusion.

Ultralytics checkpoints pickle modules and may contain an FP16 EMA even when
training ran with FP32 buffers. Reading through YOLO helpers can cast or mutate
that source. This module uses direct CPU torch.load and inspects raw parameters,
buffers and optimizer state; it never constructs a model or invokes CUDA.
"""
from __future__ import annotations

import gc
import json
import math
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import torch
from torch import Tensor, nn

FP16_MAX = float(torch.finfo(torch.float16).max)


class CheckpointAuditError(RuntimeError):
    """A raw checkpoint is unsafe or incomplete for training resume."""


def tensor_statistics(tensor: Tensor, name: str, kind: str) -> dict[str, Any]:
    """Compute statistics on the stored CPU dtype; no cast precedes finite checks."""
    report: dict[str, Any] = {
        "name": name, "kind": kind, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
        "numel": tensor.numel(), "device": str(tensor.device), "requires_grad": tensor.requires_grad,
    }
    if tensor.device.type != "cpu":
        report.update({"valid": False, "error": "Audit accepts only tensors loaded directly onto CPU."})
        return report
    if tensor.is_quantized or tensor.is_complex():
        report.update({"valid": False, "error": "Quantized/complex raw tensors require a dedicated audit; no implicit conversion performed."})
        return report
    try:
        values = tensor.detach()
        if values.layout != torch.strided:
            values = values.to_dense()  # Preserve dtype and inspect zeros as well as sparse values.
        values = values.reshape(-1)
        finite = torch.isfinite(values)
        nan = int(torch.isnan(values).sum().item())
        posinf = int(torch.isposinf(values).sum().item())
        neginf = int(torch.isneginf(values).sum().item())
        finite_values = values[finite]
        finite_count = int(finite.sum().item())
        if finite_count:
            finite_min = finite_values.min().item()
            finite_max = finite_values.max().item()
            # Python absolute values avoid overflowing int64 abs(-2**63).
            finite_abs_max = max(abs(finite_min), abs(finite_max))
        else:
            finite_min = finite_max = finite_abs_max = None
        if values.is_floating_point():
            overflow = int((finite_values.abs() > FP16_MAX).sum().item())
            fp16_representable: bool | None = nan + posinf + neginf == 0 and overflow == 0
        else:
            # Module.half() preserves integer/bool buffers such as num_batches_tracked.
            overflow, fp16_representable = 0, None
        report.update({
            "valid": nan + posinf + neginf == 0, "nan": nan, "posinf": posinf, "neginf": neginf,
            "finite_count": finite_count, "finite_min": finite_min, "finite_max": finite_max,
            "finite_abs_max": finite_abs_max, "fp16_finite_overflow_count": overflow,
            "fp16_representable": fp16_representable,
        })
    except Exception as error:
        report.update({"valid": False, "error": f"{type(error).__name__}: {error}"})
    return report


def _nested_tensors(value: Any, prefix: str, kind: str) -> Iterator[tuple[str, str, Tensor]]:
    if isinstance(value, Tensor):
        yield prefix, kind, value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            yield from _nested_tensors(child, f"{prefix}.{key}", kind)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _nested_tensors(child, f"{prefix}[{index}]", kind)


def _model_tensors(value: Any, prefix: str) -> Iterator[tuple[str, str, Tensor]]:
    if isinstance(value, nn.Module):
        for name, parameter in value.named_parameters(remove_duplicate=False):
            yield f"{prefix}.{name}", "parameter", parameter
            if parameter.grad is not None:
                yield f"{prefix}.{name}.grad", "gradient", parameter.grad
        # Include non-persistent buffers too: pickled modules retain them and use
        # them during forward, even if they do not appear in state_dict().
        for name, buffer in value.named_buffers(remove_duplicate=False):
            yield f"{prefix}.{name}", "buffer", buffer
    elif isinstance(value, Mapping):
        yield from _nested_tensors(value, prefix, "state_tensor")
    elif value is not None and isinstance(getattr(value, "ema", None), nn.Module):
        yield from _model_tensors(value.ema, f"{prefix}.ema")


def _nonfinite_scalars(value: Any, prefix: str) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    if isinstance(value, float) and not math.isfinite(value):
        found.append({"name": prefix, "value": str(value)})
    elif isinstance(value, Mapping):
        for key, child in value.items():
            found.extend(_nonfinite_scalars(child, f"{prefix}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            found.extend(_nonfinite_scalars(child, f"{prefix}[{index}]"))
    return found


def _audit_section(records: Iterable[tuple[str, str, Tensor]], *, present: bool) -> dict[str, Any]:
    tensors = [tensor_statistics(tensor, name, kind) for name, kind, tensor in records]
    invalid = [value["name"] for value in tensors if not value["valid"]]
    dtype_counts = Counter(value["dtype"] for value in tensors)
    return {
        "present": present, "tensor_count": len(tensors), "elements": sum(value["numel"] for value in tensors),
        "parameter_tensors": sum(value["kind"] == "parameter" for value in tensors),
        "buffer_tensors": sum(value["kind"] == "buffer" for value in tensors),
        "gradient_tensors": sum(value["kind"] == "gradient" for value in tensors),
        "dtype_counts": dict(dtype_counts), "valid": not invalid,
        "nan": sum(value.get("nan", 0) for value in tensors),
        "posinf": sum(value.get("posinf", 0) for value in tensors),
        "neginf": sum(value.get("neginf", 0) for value in tensors),
        "fp16_finite_overflow_count": sum(value.get("fp16_finite_overflow_count", 0) for value in tensors),
        "fp16_overflow_tensors": [value["name"] for value in tensors if value.get("fp16_finite_overflow_count", 0)],
        "invalid_tensors": invalid, "tensors": tensors,
    }


def _scalar_metadata(value: Any) -> Any:
    if isinstance(value, Tensor) and value.device.type == "cpu" and value.numel() == 1:
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return str(type(value).__name__)


def audit_raw_checkpoint(checkpoint: Any, *, source: str | Path = "<memory>") -> dict[str, Any]:
    """Inspect an already CPU-loaded raw checkpoint; useful for save/resume guards."""
    if isinstance(checkpoint, nn.Module):
        checkpoint = {"model": checkpoint, "ema": None, "optimizer": None, "epoch": -1}
    if not isinstance(checkpoint, Mapping):
        raise CheckpointAuditError("Raw checkpoint must be a mapping or an nn.Module.")
    model, ema, optimizer = checkpoint.get("model"), checkpoint.get("ema"), checkpoint.get("optimizer")
    report: dict[str, Any] = {
        "source": str(source), "loaded": True, "inspection": "direct CPU raw tensors, before float casts or model fusion",
        "metadata": {key: _scalar_metadata(checkpoint.get(key)) for key in ("epoch", "date", "version", "updates", "best_fitness")},
        "model": _audit_section(_model_tensors(model, "model"), present=model is not None),
        "ema": _audit_section(_model_tensors(ema, "ema"), present=ema is not None),
        "optimizer": _audit_section(_nested_tensors(optimizer, "optimizer", "optimizer_tensor"), present=optimizer is not None),
        "scaler": _audit_section(_nested_tensors(checkpoint.get("scaler"), "scaler", "scaler_tensor"), present=checkpoint.get("scaler") is not None),
    }
    for name, value in (("optimizer", optimizer), ("scaler", checkpoint.get("scaler"))):
        scalars = _nonfinite_scalars(value, name)
        report[name]["nonfinite_scalars"] = scalars
        report[name]["valid"] &= not scalars
    epoch = checkpoint.get("epoch")
    if isinstance(epoch, Tensor) and epoch.device.type == "cpu" and epoch.numel() == 1:
        epoch = epoch.item()
    epoch_valid = isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0
    report["epoch"] = epoch if isinstance(epoch, int) and not isinstance(epoch, bool) else None
    report["epoch_human"] = epoch + 1 if epoch_valid else None
    report["completed_epochs"] = epoch + 1 if epoch_valid else None
    weights_present = report["model"]["elements"] + report["ema"]["elements"] > 0
    report["weights_valid"] = weights_present and report["model"]["valid"] and report["ema"]["valid"]
    optimizer_unstripped = (
        isinstance(optimizer, Mapping) and isinstance(optimizer.get("state"), Mapping)
        and isinstance(optimizer.get("param_groups"), (list, tuple)) and len(optimizer["param_groups"]) > 0
    )
    report["optimizer_unstripped"] = optimizer_unstripped
    report["resume_valid"] = (
        report["weights_valid"] and epoch_valid and optimizer_unstripped
        and report["optimizer"]["valid"] and report["scaler"]["valid"]
    )
    reasons: list[str] = []
    if not weights_present:
        reasons.append("No tensor parameters/buffers were found in raw model or EMA.")
    for section in ("model", "ema", "optimizer", "scaler"):
        if not report[section]["valid"]:
            reasons.append(f"{section} contains non-finite or unauditable tensors/scalars.")
    if not epoch_valid:
        reasons.append("No nonnegative saved epoch: the checkpoint may have been stripped for deployment.")
    if not optimizer_unstripped:
        reasons.append("Optimizer state/param_groups are absent or stripped; this is not a full training-resume checkpoint.")
    report["resume_rejection_reasons"] = reasons
    report["fp16_note"] = (
        "Finite floating values above 65504 lie outside the finite FP16 range and may overflow during half serialization. "
        "Existing FP16 +/-Inf values are already lost; casting them to FP32 cannot recover their original values. "
        "FP32 overflow warnings alone do not make an otherwise finite raw checkpoint invalid for FP32 resume."
    )
    return report


def audit_checkpoint(path: str | Path, *, register_custom_modules: bool = True) -> dict[str, Any]:
    """Load and audit one trusted local checkpoint on CPU without modifying it."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if register_custom_modules:
        from models.yolo11n_dg import register_modules

        register_modules()
    metadata = {"bytes": path.stat().st_size, "modified_at_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}
    checkpoint = None
    try:
        # weights_only=False is required for the trusted nn.Module payloads saved
        # by Ultralytics. Never route this through load_model/load_checkpoint.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        report = audit_raw_checkpoint(checkpoint, source=path)
        report["file"] = metadata
        return report
    finally:
        del checkpoint
        gc.collect()


def assert_checkpoint_resumable(
    path: str | Path, *, register_custom_modules: bool = True, require_fp16_representable: bool = False,
) -> dict[str, Any]:
    """Preflight resume using raw weights, buffers and optimizer values."""
    report = audit_checkpoint(path, register_custom_modules=register_custom_modules)
    if not report["resume_valid"]:
        failures = []
        for name in ("model", "ema", "optimizer", "scaler"):
            failures.extend(report[name]["invalid_tensors"][:5])
        detail = "; ".join(report["resume_rejection_reasons"])
        if failures:
            detail += "; affected tensors: " + ", ".join(failures)
        raise CheckpointAuditError(f"Refusing unsafe checkpoint resume from {report['source']}: {detail}")
    if require_fp16_representable:
        overflow = sum(report[name]["fp16_finite_overflow_count"] for name in ("model", "ema", "optimizer"))
        if overflow:
            raise CheckpointAuditError(f"Raw checkpoint has {overflow} finite values outside FP16 range; preserve FP32 serialization instead of casting to half.")
    return report


def discover_checkpoints(run: str | Path, *, max_files: int = 16) -> list[Path]:
    """Bounded discovery of run weights plus explicitly named resume backups."""
    run = Path(run).expanduser().resolve()
    if not run.is_dir():
        raise FileNotFoundError(f"Training run directory not found: {run}")
    if max_files < 1:
        raise ValueError("max_files must be positive.")
    weight_dir = run / "weights" if (run / "weights").is_dir() else run
    paths = set(weight_dir.glob("*.pt"))
    backup_dir = run / "resume_backups"
    if backup_dir.is_dir():
        paths.update(backup_dir.rglob("*.pt"))
    # Bound deserialization work; choose the newest files, then use path ordering
    # for a deterministic report. Candidate epochs come from raw metadata.
    selected = sorted(paths, key=lambda path: (path.stat().st_mtime_ns, str(path)), reverse=True)[:max_files]
    return sorted((path.resolve() for path in selected), key=lambda path: str(path).lower())


def audit_checkpoints(paths: Iterable[str | Path], *, register_custom_modules: bool = True) -> dict[str, Any]:
    """Audit a bounded explicit list and select the latest safe saved epoch."""
    reports: list[dict[str, Any]] = []
    for path in paths:
        source = str(Path(path).expanduser().resolve())
        try:
            report = audit_checkpoint(source, register_custom_modules=register_custom_modules)
        except Exception as error:
            report = {"source": source, "loaded": False, "weights_valid": False, "resume_valid": False,
                      "error": f"{type(error).__name__}: {error}", "resume_rejection_reasons": ["Raw CPU checkpoint loading/audit failed."]}
        reports.append(report)
    valid = [report for report in reports if report.get("resume_valid")]
    candidate = max(valid, key=lambda report: (report["epoch"], report["file"]["modified_at_utc"], report["source"])) if valid else None
    return {
        "schema_version": 1, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": reports, "file_count": len(reports), "valid_resume_files": len(valid),
        "resume_candidate": ({"path": candidate["source"], "epoch": candidate["epoch"], "epoch_human": candidate["epoch_human"],
                              "optimizer_unstripped": True} if candidate else None),
        "policy": "Candidate requires finite raw model/EMA parameters and buffers, finite optimizer/scaler, a saved nonnegative epoch and unstripped optimizer. No GPU access or checkpoint mutation.",
    }


def write_audit_report(path: str | Path, report: Mapping[str, Any]) -> Path:
    """Atomically replace the JSON report while leaving every checkpoint untouched."""
    target = Path(path).expanduser().resolve()
    if target.suffix.lower() != ".json":
        raise ValueError("Checkpoint audit output must be a .json report, never a checkpoint path.")
    sources = [item.get("source") for item in report.get("files", []) if isinstance(item, Mapping)]
    if report.get("source"):
        sources.append(report["source"])
    if any(Path(source).expanduser().resolve() == target for source in sources if source):
        raise ValueError("Audit output must not overwrite a source checkpoint.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=target.parent,
                                         prefix=f".{target.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        return target
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
