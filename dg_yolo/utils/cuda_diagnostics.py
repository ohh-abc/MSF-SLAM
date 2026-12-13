"""CUDA allocation limits and failure reports that preserve the original error.

The failure writer never queries CUDA. A fatal CUDA error can invalidate the
context, so training callbacks must capture allocator/batch metadata beforehand.
No CUDA/PyTorch version or machine-wide configuration is changed here.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import traceback
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import torch

GIB = 1024 ** 3


def _parse_devices(device: str | int) -> list[int]:
    """Parse explicit logical CUDA indices without touching the CUDA runtime."""
    if isinstance(device, bool):
        raise ValueError("A CUDA device index must be an integer, not a boolean.")
    if isinstance(device, int):
        if device < 0:
            raise ValueError("CUDA device indices must be nonnegative logical indices.")
        return [device]
    if not isinstance(device, str):
        raise ValueError("Device must be 'cpu', '0', '0,1', or 'cuda:0'.")
    value = device.strip().lower()
    if value == "cpu":
        return []
    if not value:
        raise ValueError("An explicit CUDA index or 'cpu' is required; empty/automatic devices are unsupported.")
    indices: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not re.fullmatch(r"(?:cuda:)?\d+", token):
            raise ValueError(f"Invalid CUDA device {token!r}; use nonnegative logical indices such as '0,1' or 'cuda:0'.")
        indices.append(int(token.removeprefix("cuda:")))
    if len(indices) != len(set(indices)):
        raise ValueError("CUDA device indices must be unique.")
    return indices


def _validate_fraction(fraction: float | None) -> float | None:
    if fraction is None:
        return None
    if isinstance(fraction, bool) or not isinstance(fraction, Real):
        raise ValueError("CUDA memory fraction must be a finite number in (0, 1].")
    value = float(fraction)
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("CUDA memory fraction must be a finite number in (0, 1].")
    return value


def configure_cuda_budget(device: str, fraction: float | None) -> dict[str, Any]:
    """Apply a PyTorch allocator cap to each requested logical CUDA device.

    ``None`` leaves the allocator limit unchanged. CPU requests perform no CUDA
    calls. Indices refer to devices visible to this process after any existing
    CUDA_VISIBLE_DEVICES filtering; no environment variable is modified.
    """
    limit = _validate_fraction(fraction)
    indices = _parse_devices(device)
    report: dict[str, Any] = {
        "requested_device": device, "fraction": limit, "configured": False, "devices": [],
        "scope": "PyTorch allocator in this process; device indices are logical visible indices",
    }
    if not indices:
        report["status"] = "cpu_skipped"
        return report
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA memory budget requested but CUDA is unavailable in the existing PyTorch environment.")
    visible_count = torch.cuda.device_count()
    invalid = [index for index in indices if index >= visible_count]
    if invalid:
        raise ValueError(f"CUDA logical device indices {invalid} are unavailable; this process sees {visible_count} CUDA device(s).")
    # Validate every index and inspect every device before changing any cap.
    for index in indices:
        properties = torch.cuda.get_device_properties(index)
        total = int(properties.total_memory)
        cap = int(total * limit) if limit is not None else None
        report["devices"].append({
            "index": index, "name": str(properties.name), "total_bytes": total, "total_gib": total / GIB,
            "cap_bytes": cap, "cap_gib": cap / GIB if cap is not None else None,
        })
    if limit is not None:
        for index in indices:
            torch.cuda.set_per_process_memory_fraction(limit, device=index)
        report["configured"] = True
    report["status"] = "configured" if limit is not None else "unchanged"
    report["note"] = "The cap limits PyTorch allocator allocations; other processes and CUDA library allocations are not reserved or controlled."
    return report


def cuda_memory_snapshot(device: int | str = 0, include_driver: bool = False) -> dict[str, Any]:
    """Read cached allocator statistics without synchronization.

    The default calls only ``memory_stats`` with an explicit index: it avoids
    driver memory queries, CUDA availability checks and current-device queries.
    ``include_driver=True`` additionally calls mem_get_info, suitable only before
    a failure while the context is healthy. Errors become data in the snapshot.
    """
    snapshot: dict[str, Any] = {"device": device, "driver_requested": include_driver, "driver_queried": False, "errors": []}
    try:
        indices = _parse_devices(device)
        if not indices:
            snapshot["status"] = "cpu_skipped"
            return snapshot
        if len(indices) != 1:
            raise ValueError("A memory snapshot requires one logical CUDA device index.")
        index = indices[0]
        snapshot["device_index"] = index
    except (ValueError, TypeError) as error:
        snapshot["status"] = "invalid_device"
        snapshot["errors"].append({"operation": "parse_device", "type": type(error).__name__, "message": str(error)})
        return snapshot
    statistics: Mapping[str, Any] = {}
    try:
        statistics = torch.cuda.memory_stats(index)
        snapshot["status"] = "ok" if statistics else "uninitialized_or_no_allocator_stats"
        for name, key in {
            "allocated": "allocated_bytes.all.current", "reserved": "reserved_bytes.all.current",
            "peak_allocated": "allocated_bytes.all.peak", "peak_reserved": "reserved_bytes.all.peak",
        }.items():
            value = int(statistics.get(key, 0))
            snapshot[f"{name}_bytes"] = value
            snapshot[f"{name}_gib"] = value / GIB
        snapshot["num_ooms"] = int(statistics.get("num_ooms", 0))
        snapshot["num_alloc_retries"] = int(statistics.get("num_alloc_retries", 0))
    except Exception as error:
        # A corrupted context must not prevent preservation of the original failure.
        snapshot["status"] = "allocator_stats_error"
        snapshot["errors"].append({"operation": "memory_stats", "type": type(error).__name__, "message": str(error)})
    if include_driver:
        try:
            free, total = torch.cuda.mem_get_info(index)
            snapshot.update({
                "driver_queried": True, "driver_free_bytes": int(free), "driver_free_gib": int(free) / GIB,
                "driver_total_bytes": int(total), "driver_total_gib": int(total) / GIB,
            })
        except Exception as error:
            snapshot["errors"].append({"operation": "mem_get_info", "type": type(error).__name__, "message": str(error)})
    return snapshot


def _json_metadata(value: Any, *, depth: int = 0) -> Any:
    """Serialize metadata without reading tensor values or invoking object repr."""
    if depth > 20:
        return {"type": type(value).__name__, "note": "metadata nesting limit reached"}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        # These are host-side Tensor metadata properties, including for CUDA tensors.
        return {"type": "tensor", "shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device), "values": "not_read"}
    if isinstance(value, Mapping):
        return {
            (str(key) if isinstance(key, (str, bool, int, float, Path)) else f"<{type(key).__name__}>"):
            _json_metadata(item, depth=depth + 1) for key, item in value.items()
        }
    if isinstance(value, (tuple, list, set)):
        return [_json_metadata(item, depth=depth + 1) for item in value]
    return {"type": f"{type(value).__module__}.{type(value).__name__}", "values": "not_read"}


def _trainer_attribute(trainer: Any, name: str) -> Any:
    if trainer is None:
        return None
    try:
        return getattr(trainer, name, None)
    except Exception as error:
        return {"attribute_error": type(error).__name__}


def write_training_failure(
    path: str | Path, exc: BaseException, arguments: dict[str, Any], trainer: Any = None,
    cached_memory: Any = None,
) -> Path:
    """Atomically persist original exception and previously cached training metadata.

    This function performs CPU/file operations only. It never calls any CUDA
    diagnostics API or materializes tensor values, so it can run after fatal
    device errors without replacing the original traceback with another error.
    """
    destination = Path(path).expanduser().resolve()
    trainer_memory = _trainer_attribute(trainer, "dg_last_memory")
    if trainer_memory is None:
        trainer_memory = _trainer_attribute(trainer, "_dg_last_memory")
    last_batch = _trainer_attribute(trainer, "dg_last_batch")
    if last_batch is None:
        last_batch = _trainer_attribute(trainer, "_dg_last_batch")
    report: dict[str, Any] = {
        "schema_version": 1, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "exception": {"type": type(exc).__name__, "qualified_type": f"{type(exc).__module__}.{type(exc).__name__}", "message": str(exc)},
        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        "arguments": _json_metadata(arguments),
        "last_batch": _json_metadata(last_batch),
        "cached_cuda_memory": _json_metadata(trainer_memory if trainer_memory is not None else cached_memory),
        "trainer_cached_cuda_memory": _json_metadata(trainer_memory),
        "provided_cached_cuda_memory": _json_metadata(cached_memory),
        "trainer": {name: _json_metadata(_trainer_attribute(trainer, name)) for name in (
            "epoch", "start_epoch", "epochs", "batch_size", "world_size", "rank", "save_dir", "last", "best", "best_fitness",
        )},
        "diagnostic_policy": "Only previously cached host metadata is written. No CUDA call, synchronization or tensor-value transfer occurs after failure.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", prefix=f".{destination.name}.", suffix=".tmp",
            dir=destination.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        return destination
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
