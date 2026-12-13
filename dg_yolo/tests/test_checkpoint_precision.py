"""CPU boundaries for FP32 validation, resumable storage and atomic replacement."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import torch_utils

import models.yolo11n_dg as dg


def _trainer(tmp_path: Path) -> dg.DgDetectionTrainer:
    trainer = dg.DgDetectionTrainer.__new__(dg.DgDetectionTrainer)
    model = nn.Sequential(nn.Conv2d(1, 1, 1), nn.BatchNorm2d(1)).eval()
    model[1].running_var.fill_(100000.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 1e-6)
    optimizer.step()
    optimizer.zero_grad()
    for state in optimizer.state.values():
        state["exp_avg"].fill_(1e-9)
        state["exp_avg_sq"].fill_(1e-12)
    trainer.model = model
    trainer.ema = SimpleNamespace(ema=model, updates=1234)
    trainer.optimizer = optimizer
    trainer.scaler = SimpleNamespace(state_dict=lambda: {"scale": 1024., "growth_tracker": 9})
    trainer.args = SimpleNamespace(epochs=200, batch=4, nbs=16, amp=True, plots=False,
                                   save_dir=str(tmp_path), name="precision-test")
    trainer.amp = True
    trainer.epoch, trainer.save_period = 20, 10
    trainer.fitness, trainer.best_fitness = .5, .5
    trainer.metrics = {"metrics/mAP50(B)": .6}
    trainer.wdir = tmp_path / "weights"
    trainer.last, trainer.best = trainer.wdir / "last.pt", trainer.wdir / "best.pt"
    trainer.test_loader = SimpleNamespace(batch_size=4)
    trainer.read_results_csv = Mock(return_value={"epoch": [21], "metrics/mAP50(B)": [.6]})
    trainer.run_callbacks = Mock()
    return trainer


def _checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def test_validation_preserves_large_finite_bn_and_restores_training_amp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    expected = {"metrics/mAP50(B)": .6}

    def validate(upstream: dg.DgDetectionTrainer) -> dict[str, float]:
        # This is the installed BaseValidator precision decision. A caller's
        # half=False override alone cannot defeat trainer.amp=True on CUDA.
        model = upstream.ema.ema.half() if upstream.amp else upstream.ema.ema.float()
        assert model[1].running_var.dtype == torch.float32
        assert model[1].running_var.item() == 100000.
        return expected

    monkeypatch.setattr(DetectionTrainer, "validate", validate)
    assert trainer.validate() is expected
    assert trainer.amp is True and trainer.args.amp is True
    assert trainer.dg_last_batch["phase"] == "validation"
    assert trainer.ema.ema[1].running_var.item() == 100000.


def test_validation_failure_restores_exact_amp_object(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    original_amp = torch.tensor(True)
    trainer.amp = original_amp
    failure = RuntimeError("simulated validation failure")

    def validate(upstream: dg.DgDetectionTrainer) -> None:
        assert upstream.amp is False
        raise failure

    monkeypatch.setattr(DetectionTrainer, "validate", validate)
    with pytest.raises(RuntimeError) as caught:
        trainer.validate()
    assert caught.value is failure and trainer.amp is original_amp


def test_resumable_fp32_checkpoint_keeps_large_bn_tiny_optimizer_and_metadata(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    checkpoint = _checkpoint(trainer.last)
    assert checkpoint["epoch"] == 20 and checkpoint["updates"] == 1234
    assert checkpoint["model"] is None and checkpoint["ema"][1].running_var.dtype == torch.float32
    assert checkpoint["ema"][1].running_var.item() == 100000.
    assert checkpoint["scaler"] == {"scale": 1024., "growth_tracker": 9}
    assert checkpoint["train_args"]["nbs"] == 16 and checkpoint["train_args"]["amp"] is True
    assert checkpoint["train_metrics"]["fitness"] == .5
    assert checkpoint["train_results"]["epoch"] == [21]
    for state in checkpoint["optimizer"]["state"].values():
        assert state["exp_avg_sq"].dtype == torch.float32
        assert torch.equal(state["exp_avg_sq"], torch.full_like(state["exp_avg_sq"], 1e-12))
        assert torch.equal(state["exp_avg"], torch.full_like(state["exp_avg"], 1e-9))
    assert next(trainer.ema.ema.parameters()).device.type == "cpu"
    assert trainer.ema.ema[1].running_var.item() == 100000.


def test_best_and_periodic_policy_matches_upstream_with_atomic_sibling_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    replacements: list[Path] = []
    original_replace = dg.os.replace

    def replace(source: str | Path, destination: str | Path) -> None:
        source_path, destination_path = Path(source), Path(destination)
        assert source_path.parent == destination_path.parent
        assert source_path.name.endswith(".tmp")
        replacements.append(destination_path)
        original_replace(source, destination)

    monkeypatch.setattr(dg.os, "replace", replace)
    trainer.save_model()
    periodic = trainer.wdir / "epoch20.pt"
    assert replacements == [trainer.last, trainer.best, periodic]
    assert trainer.last.read_bytes() == trainer.best.read_bytes() == periodic.read_bytes()
    best_before, periodic_before = trainer.best.read_bytes(), periodic.read_bytes()
    trainer.epoch, trainer.fitness = 21, .4
    trainer.save_model()
    assert replacements[-1] == trainer.last and len(replacements) == 4
    assert _checkpoint(trainer.last)["epoch"] == 21
    assert trainer.best.read_bytes() == best_before and periodic.read_bytes() == periodic_before
    assert not (trainer.wdir / "epoch21.pt").exists()
    assert not list(trainer.wdir.glob("*.tmp"))


@pytest.mark.parametrize("corrupt", ["parameter", "running_var", "optimizer", "nonpersistent_buffer"])
def test_nonfinite_snapshot_cannot_overwrite_any_healthy_checkpoint(tmp_path: Path, corrupt: str) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    before = {path: path.read_bytes() for path in (trainer.last, trainer.best, trainer.wdir / "epoch20.pt")}
    if corrupt == "parameter":
        with torch.no_grad():
            next(trainer.ema.ema.parameters()).fill_(float("nan"))
    elif corrupt == "running_var":
        trainer.ema.ema[1].running_var.fill_(float("inf"))
    elif corrupt == "optimizer":
        next(iter(trainer.optimizer.state.values()))["exp_avg_sq"].fill_(float("inf"))
    else:
        trainer.ema.ema.register_buffer("temporary_buffer", torch.tensor(float("nan")), persistent=False)
    with pytest.raises(FloatingPointError, match="existing checkpoint files were preserved"):
        trainer.save_model()
    assert all(path.read_bytes() == data for path, data in before.items())
    assert not list(trainer.wdir.glob("*.tmp"))


def test_atomic_replace_failure_keeps_original_and_cleans_temporary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    before = trainer.last.read_bytes()
    failure = OSError("simulated interrupted atomic replacement")
    monkeypatch.setattr(dg.os, "replace", Mock(side_effect=failure))
    trainer.epoch = 21
    with pytest.raises(OSError) as caught:
        trainer.save_model()
    assert caught.value is failure and trainer.last.read_bytes() == before
    assert not list(trainer.wdir.glob("*.tmp"))


def test_fp32_strip_preserves_bn_without_patching_standard_ultralytics(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    original_function = torch_utils.strip_optimizer
    result = dg._strip_optimizer_fp32(trainer.last)
    checkpoint = _checkpoint(trainer.last)
    assert result["epoch"] == checkpoint["epoch"] == -1
    assert checkpoint["model"][1].running_var.item() == 100000.
    assert checkpoint["model"][1].running_var.dtype == torch.float32
    assert checkpoint["ema"] is None and checkpoint["optimizer"] is None
    assert all(not parameter.requires_grad for parameter in checkpoint["model"].parameters())
    assert torch_utils.strip_optimizer is original_function


@pytest.mark.parametrize("corrupt", ["running_var", "optimizer"])
def test_strip_rejects_corruption_before_clearing_state_or_overwriting(tmp_path: Path, corrupt: str) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    checkpoint = _checkpoint(trainer.last)
    if corrupt == "running_var":
        checkpoint["ema"][1].running_var.fill_(float("inf"))
    else:
        next(iter(checkpoint["optimizer"]["state"].values()))["exp_avg_sq"].fill_(float("inf"))
    torch.save(checkpoint, trainer.last)
    before = trainer.last.read_bytes()
    with pytest.raises(FloatingPointError):
        dg._strip_optimizer_fp32(trainer.last)
    assert trainer.last.read_bytes() == before


def test_final_validation_and_stripping_stay_fp32_with_amp_training(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()

    class Validator:
        def __init__(self) -> None:
            self.args = SimpleNamespace(half=True, plots=True, compile=True)

        def __call__(self, model: Path) -> dict[str, float]:
            assert self.args.half is False and trainer.amp is False
            checkpoint = _checkpoint(model)
            assert checkpoint["model"][1].running_var.item() == 100000.
            assert checkpoint["model"][1].running_var.dtype == torch.float32
            return {"fitness": .5, "metrics/mAP50(B)": .6}

    trainer.validator = Validator()
    trainer.final_eval()
    assert trainer.amp is True and trainer.args.amp is True
    assert trainer.metrics == {"metrics/mAP50(B)": .6}
    trainer.run_callbacks.assert_called_once_with("on_fit_epoch_end")
    assert _checkpoint(trainer.last)["model"][1].running_var.item() == 100000.


def test_final_validation_failure_restores_amp_and_keeps_fp32_files(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_model()
    failure = RuntimeError("simulated final validation failure")
    trainer.validator = Mock(side_effect=failure)
    trainer.validator.args = SimpleNamespace(half=True, plots=True, compile=True)
    with pytest.raises(RuntimeError) as caught:
        trainer.final_eval()
    assert caught.value is failure and trainer.amp is True
    assert _checkpoint(trainer.last)["model"][1].running_var.item() == 100000.

