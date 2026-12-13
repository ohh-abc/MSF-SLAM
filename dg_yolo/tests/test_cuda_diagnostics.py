"""Mocked CPU tests: diagnostic persistence must remain usable after a fatal CUDA error."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from utils import cuda_diagnostics as diagnostics


def _forbid_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "is_available", "device_count", "current_device", "get_device_properties", "set_per_process_memory_fraction",
        "memory_stats", "memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved",
        "mem_get_info", "synchronize", "empty_cache",
    ):
        monkeypatch.setattr(torch.cuda, name, Mock(side_effect=AssertionError(f"CUDA {name} must not be called")))


@pytest.mark.parametrize("fraction", [None, .75])
def test_cpu_budget_never_queries_cuda(monkeypatch: pytest.MonkeyPatch, fraction: float | None) -> None:
    _forbid_cuda(monkeypatch)
    result = diagnostics.configure_cuda_budget("cpu", fraction)
    assert result["status"] == "cpu_skipped"
    assert result["devices"] == [] and not result["configured"]


@pytest.mark.parametrize("fraction", [0, -.1, 1.001, float("nan"), float("inf"), True, "0.8"])
def test_invalid_memory_fraction_fails_before_cuda(monkeypatch: pytest.MonkeyPatch, fraction: object) -> None:
    _forbid_cuda(monkeypatch)
    with pytest.raises(ValueError, match="fraction"):
        diagnostics.configure_cuda_budget("0", fraction)  # type: ignore[arg-type]


@pytest.mark.parametrize("device", ["", "cuda", "-1", "mps", "cpu,0", "0,,1", "0,0", "cuda:-1", "cuda:one", "all"])
def test_nonsensical_devices_fail_before_cuda(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    _forbid_cuda(monkeypatch)
    with pytest.raises(ValueError):
        diagnostics.configure_cuda_budget(device, .8)


def test_budget_applies_to_each_logical_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    properties = [SimpleNamespace(name="GPU zero", total_memory=12 * diagnostics.GIB), SimpleNamespace(name="GPU one", total_memory=8 * diagnostics.GIB)]
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: properties[index])
    apply_limit = Mock()
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", apply_limit)
    result = diagnostics.configure_cuda_budget("0,1", .75)
    assert apply_limit.call_args_list == [call(.75, device=0), call(.75, device=1)]
    assert result["devices"][0]["cap_gib"] == 9
    assert result["devices"][1]["cap_bytes"] == 6 * diagnostics.GIB
    assert result["configured"]


def test_none_fraction_keeps_existing_allocator_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(name="GPU", total_memory=12 * diagnostics.GIB))
    apply_limit = Mock()
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", apply_limit)
    result = diagnostics.configure_cuda_budget("cuda:0", None)
    apply_limit.assert_not_called()
    assert result["status"] == "unchanged" and result["devices"][0]["cap_bytes"] is None


def test_out_of_range_device_does_not_apply_partial_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    properties = Mock()
    apply_limit = Mock()
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", apply_limit)
    with pytest.raises(ValueError, match="sees 1"):
        diagnostics.configure_cuda_budget("0,1", .8)
    properties.assert_not_called()
    apply_limit.assert_not_called()


def test_unavailable_cuda_has_an_explicit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="existing PyTorch"):
        diagnostics.configure_cuda_budget("0", .8)


def test_default_snapshot_is_allocator_only_without_synchronization(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_cuda(monkeypatch)
    stats = {
        "allocated_bytes.all.current": 2 * diagnostics.GIB,
        "reserved_bytes.all.current": 4 * diagnostics.GIB,
        "allocated_bytes.all.peak": 5 * diagnostics.GIB,
        "reserved_bytes.all.peak": 6 * diagnostics.GIB,
        "num_ooms": 1, "num_alloc_retries": 3,
    }
    cached = Mock(return_value=stats)
    monkeypatch.setattr(torch.cuda, "memory_stats", cached)
    result = diagnostics.cuda_memory_snapshot("cuda:0")
    cached.assert_called_once_with(0)
    assert result["allocated_gib"] == 2 and result["peak_reserved_bytes"] == 6 * diagnostics.GIB
    assert result["num_ooms"] == 1 and result["num_alloc_retries"] == 3
    assert not result["driver_queried"] and not result["errors"]


def test_snapshot_records_corrupted_context_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_cuda(monkeypatch)
    monkeypatch.setattr(torch.cuda, "memory_stats", Mock(side_effect=RuntimeError("CUDA error: unknown error")))
    result = diagnostics.cuda_memory_snapshot(0)
    assert result["status"] == "allocator_stats_error"
    assert result["errors"][0]["message"] == "CUDA error: unknown error"
    assert not result["driver_queried"]


def test_optional_driver_query_is_explicit_and_errors_are_retained(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_cuda(monkeypatch)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda index: {})
    monkeypatch.setattr(torch.cuda, "mem_get_info", Mock(side_effect=RuntimeError("device-side assert triggered")))
    result = diagnostics.cuda_memory_snapshot(0, include_driver=True)
    assert result["driver_requested"] and not result["driver_queried"]
    assert result["errors"][0]["operation"] == "mem_get_info"


def test_failure_report_uses_only_cached_data_after_fatal_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _forbid_cuda(monkeypatch)
    tensor = torch.zeros(2, 3)
    monkeypatch.setattr(torch.Tensor, "cpu", Mock(side_effect=AssertionError("No tensor transfer after failure")))
    monkeypatch.setattr(torch.Tensor, "numpy", Mock(side_effect=AssertionError("No tensor value conversion after failure")))
    trainer = SimpleNamespace(
        epoch=3, epochs=200, save_dir=tmp_path / "run",
        dg_last_batch={"images": ["frame.png"], "shape": [8, 3, 640, 640], "label_count": 11, "tensor": tensor},
        dg_last_memory={"allocated_bytes": 1234, "num_ooms": 0},
    )
    try:
        raise RuntimeError("CUDA error: unknown error")
    except RuntimeError as original:
        destination = diagnostics.write_training_failure(tmp_path / "run/failure.json", original, {"device": "0", "batch": 8}, trainer)
    report = json.loads(destination.read_text(encoding="utf-8"))
    assert report["exception"]["message"] == "CUDA error: unknown error"
    assert report["exception"]["type"] == "RuntimeError"
    assert "test_failure_report_uses_only_cached_data_after_fatal_error" in report["traceback"]
    assert "RuntimeError: CUDA error: unknown error" in report["traceback"]
    assert report["cached_cuda_memory"]["allocated_bytes"] == 1234
    assert report["last_batch"]["tensor"]["values"] == "not_read"
    assert report["last_batch"]["tensor"]["shape"] == [2, 3]
    assert report["trainer"]["epoch"] == 3
    assert not list(destination.parent.glob("*.tmp"))


def test_atomic_report_replaces_previous_json_with_explicit_cached_memory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _forbid_cuda(monkeypatch)
    path = tmp_path / "failure.json"
    path.write_text("{\"old\": true}", encoding="utf-8")
    diagnostics.write_training_failure(path, ValueError("bad batch"), {"lr0": float("nan")}, cached_memory={"reserved_gib": 2})
    report = json.loads(path.read_text(encoding="utf-8"))
    assert "old" not in report
    assert report["cached_cuda_memory"] == {"reserved_gib": 2}
    assert report["arguments"]["lr0"] == "nan"


def test_trainer_most_recent_snapshot_takes_priority_over_initial_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _forbid_cuda(monkeypatch)
    trainer = SimpleNamespace(dg_last_memory={"batch": 11, "allocated_gib": 8})
    path = diagnostics.write_training_failure(
        tmp_path / "failure.json", RuntimeError("CUDA error: unknown error"), {}, trainer,
        cached_memory={"batch": 0, "allocated_gib": 1},
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["cached_cuda_memory"]["batch"] == 11
    assert report["provided_cached_cuda_memory"]["batch"] == 0
