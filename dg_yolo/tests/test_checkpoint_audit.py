"""Raw CPU checkpoint tests guard against FP16 buffer/optimizer corruption."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from utils.checkpoints import (
    CheckpointAuditError, assert_checkpoint_resumable, audit_checkpoint, audit_checkpoints,
    audit_raw_checkpoint, discover_checkpoints, tensor_statistics, write_audit_report,
)


class SyntheticEMA(nn.Module):
    def __init__(self, variance: float = 1.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))
        self.norm = nn.BatchNorm1d(2)
        self.norm.running_var[0] = variance
        self.register_buffer("transient", torch.ones(1), persistent=False)


def checkpoint(epoch: int, ema: nn.Module | None = None) -> dict:
    return {
        "epoch": epoch, "model": None, "ema": ema if ema is not None else SyntheticEMA(),
        "optimizer": {"state": {0: {"step": torch.tensor(2.), "exp_avg": torch.zeros(2), "exp_avg_sq": torch.ones(2)}},
                      "param_groups": [{"params": [0], "lr": .001}]},
        "scaler": {"scale": 65536.0, "growth_factor": 2.0},
    }


def forbid_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("is_available", "device_count", "current_device", "get_device_properties", "memory_stats", "mem_get_info", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, Mock(side_effect=AssertionError(f"Audit must not call CUDA {name}")))


def test_finite_fp32_buffer_warns_and_raw_half_overflow_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    forbid_cuda(monkeypatch)
    ema = SyntheticEMA(1e5)
    raw_fp32 = tmp_path / "fp32.pt"
    torch.save(checkpoint(40, ema), raw_fp32)
    original = hashlib.sha256(raw_fp32.read_bytes()).hexdigest()
    report = audit_checkpoint(raw_fp32, register_custom_modules=False)
    assert report["weights_valid"] and report["resume_valid"]
    assert report["epoch"] == 40 and report["epoch_human"] == 41
    assert report["completed_epochs"] == 41
    assert report["ema"]["fp16_finite_overflow_count"] == 1
    variance = next(item for item in report["ema"]["tensors"] if item["name"] == "ema.norm.running_var")
    assert variance["kind"] == "buffer" and variance["dtype"] == "torch.float32"
    assert variance["finite_abs_max"] == 1e5 and variance["fp16_representable"] is False
    assert hashlib.sha256(raw_fp32.read_bytes()).hexdigest() == original
    assert_checkpoint_resumable(raw_fp32, register_custom_modules=False)
    with pytest.raises(CheckpointAuditError, match="outside FP16 range"):
        assert_checkpoint_resumable(raw_fp32, register_custom_modules=False, require_fp16_representable=True)

    raw_half = tmp_path / "fp16.pt"
    torch.save(checkpoint(44, copy.deepcopy(ema).half()), raw_half)
    half_report = audit_checkpoint(raw_half, register_custom_modules=False)
    assert not half_report["weights_valid"] and not half_report["resume_valid"]
    variance = next(item for item in half_report["ema"]["tensors"] if item["name"] == "ema.norm.running_var")
    assert variance["dtype"] == "torch.float16" and variance["posinf"] == 1
    assert half_report["ema"]["invalid_tensors"] == ["ema.norm.running_var"]
    with pytest.raises(CheckpointAuditError, match="ema.norm.running_var"):
        assert_checkpoint_resumable(raw_half, register_custom_modules=False)


def test_finite_weights_do_not_hide_infinite_optimizer_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    forbid_cuda(monkeypatch)
    raw = checkpoint(42)
    raw["optimizer"]["state"][0]["exp_avg_sq"] = torch.tensor([float("inf"), 1.0], dtype=torch.float16)
    path = tmp_path / "optimizer_bad.pt"
    torch.save(raw, path)
    report = audit_checkpoint(path, register_custom_modules=False)
    assert report["weights_valid"] and not report["resume_valid"]
    assert report["optimizer"]["posinf"] == 1
    assert report["optimizer"]["invalid_tensors"] == ["optimizer.state.0.exp_avg_sq"]
    with pytest.raises(CheckpointAuditError, match="optimizer"):
        assert_checkpoint_resumable(path, register_custom_modules=False)


def test_nonpersistent_buffers_are_audited() -> None:
    ema = SyntheticEMA()
    ema.transient[0] = float("nan")
    assert "transient" not in ema.state_dict()
    report = audit_raw_checkpoint(checkpoint(2, ema))
    assert report["ema"]["nan"] == 1 and "ema.transient" in report["ema"]["invalid_tensors"]
    assert not report["resume_valid"]


def test_explicit_parameter_gradients_are_audited_when_present() -> None:
    ema = SyntheticEMA()
    ema.weight.grad = torch.tensor([float("nan"), 0.])
    report = audit_raw_checkpoint(checkpoint(2, ema))
    assert report["ema"]["gradient_tensors"] == 1
    assert "ema.weight.grad" in report["ema"]["invalid_tensors"]
    assert not report["resume_valid"]


def test_parameter_nonfinite_counts_and_finite_stats() -> None:
    values = torch.tensor([3.0, -2.0, float("nan"), float("inf"), -float("inf")])
    report = tensor_statistics(values, "ema.weight", "parameter")
    assert (report["nan"], report["posinf"], report["neginf"]) == (1, 1, 1)
    assert report["finite_count"] == 2 and report["finite_min"] == -2 and report["finite_max"] == 3
    assert not report["valid"]


def test_integer_buffers_are_not_subject_to_half_conversion() -> None:
    report = tensor_statistics(torch.tensor([2 ** 20], dtype=torch.int64), "ema.num_batches_tracked", "buffer")
    assert report["valid"] and report["finite_max"] == 2 ** 20
    assert report["fp16_representable"] is None and report["fp16_finite_overflow_count"] == 0


def test_stripped_checkpoint_is_not_a_resume_candidate(tmp_path: Path) -> None:
    raw = checkpoint(-1)
    raw["optimizer"] = None
    path = tmp_path / "stripped.pt"
    torch.save(raw, path)
    report = audit_checkpoint(path, register_custom_modules=False)
    assert report["weights_valid"] and not report["resume_valid"]
    assert report["epoch_human"] is None and not report["optimizer_unstripped"]


def test_latest_actual_valid_epoch_selected_without_filename_assumptions(tmp_path: Path) -> None:
    early, latest_valid, invalid = tmp_path / "epoch99.pt", tmp_path / "best.pt", tmp_path / "last.pt"
    torch.save(checkpoint(10), early)
    torch.save(checkpoint(30), latest_valid)
    bad = checkpoint(44, SyntheticEMA(1e5).half())
    torch.save(bad, invalid)
    report = audit_checkpoints([early, invalid, latest_valid], register_custom_modules=False)
    assert report["resume_candidate"] == {"path": str(latest_valid.resolve()), "epoch": 30, "epoch_human": 31, "optimizer_unstripped": True}
    assert report["valid_resume_files"] == 2
    output = write_audit_report(tmp_path / "reports/audit.json", report)
    assert json.loads(output.read_text(encoding="utf-8"))["resume_candidate"]["epoch"] == 30
    assert not list(output.parent.glob("*.tmp"))


def test_nonfinite_optimizer_hyperparameter_or_scaler_is_rejected() -> None:
    raw = checkpoint(1)
    raw["optimizer"]["param_groups"][0]["lr"] = float("nan")
    report = audit_raw_checkpoint(raw)
    assert not report["optimizer"]["valid"] and not report["resume_valid"]
    assert report["optimizer"]["nonfinite_scalars"][0]["name"] == "optimizer.param_groups[0].lr"
    raw = checkpoint(1)
    raw["scaler"]["scale"] = float("inf")
    assert not audit_raw_checkpoint(raw)["resume_valid"]


def test_read_failure_is_reported_without_candidate(tmp_path: Path) -> None:
    corrupt = tmp_path / "broken.pt"
    corrupt.write_bytes(b"not a torch checkpoint")
    report = audit_checkpoints([corrupt], register_custom_modules=False)
    assert not report["files"][0]["loaded"] and report["resume_candidate"] is None


def test_discovery_includes_resume_backups_and_honors_bound(tmp_path: Path) -> None:
    weights, backups = tmp_path / "weights", tmp_path / "resume_backups/day1"
    weights.mkdir()
    backups.mkdir(parents=True)
    for path in (weights / "last.pt", weights / "best.pt", backups / "last.pt"):
        path.write_bytes(b"placeholder")
    found = discover_checkpoints(tmp_path, max_files=16)
    assert len(found) == 3 and (backups / "last.pt").resolve() in found
    assert len(discover_checkpoints(tmp_path, max_files=2)) == 2


def test_report_cannot_overwrite_checkpoint(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "last.pt"
    checkpoint_path.write_bytes(b"preserved checkpoint")
    with pytest.raises(ValueError, match="never a checkpoint"):
        write_audit_report(checkpoint_path, {"files": []})
    assert checkpoint_path.read_bytes() == b"preserved checkpoint"
