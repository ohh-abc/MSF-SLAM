"""CPU recovery tests: retain optimizer state, apply explicit policy, preserve source runs."""
from __future__ import annotations

import copy
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import torch_utils

import train
from models.yolo11n_dg import DgDetectionTrainer
from utils.checkpoints import CheckpointAuditError

ROOT = Path(__file__).resolve().parents[1]


def _cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # AdamW's real CPU implementation checks CUDA availability for graph capture.
    # Answer that metadata check locally; every actual driver operation is forbidden.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: False)
    for name in ("device_count", "current_device", "get_device_properties", "get_device_name", "memory_stats",
                 "mem_get_info", "synchronize", "empty_cache", "is_current_stream_capturing"):
        monkeypatch.setattr(torch.cuda, name, Mock(side_effect=AssertionError(f"CPU recovery test must not call CUDA {name}")))


def _checkpoint_args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(amp=True, lr0=.001, nbs=16, workers=8, project=str(tmp_path / "runs"),
                           name="original", save_dir=str(tmp_path / "runs/original"), exist_ok=False)


def _resume_trainer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runtime: dict[str, Any]) -> DgDetectionTrainer:
    restored = _checkpoint_args(tmp_path)

    def restore_checkpoint_arguments(self: Any, overrides: dict[str, Any]) -> None:
        # Emulate the upstream policy that replaces CLI/preset arguments with the
        # saved checkpoint configuration; test our policy AFTER that replacement.
        self.args, self.resume = copy.deepcopy(restored), True

    monkeypatch.setattr(DetectionTrainer, "check_resume", restore_checkpoint_arguments)
    trainer = DgDetectionTrainer.__new__(DgDetectionTrainer)
    trainer.dg_runtime = copy.deepcopy(runtime)
    return trainer


def test_recovery_preset_retains_architecture_schedule_and_explicit_stability_changes() -> None:
    settings = train.load_training_settings(ROOT / "configs/train-stable-fp32.yaml")
    assert settings["epochs"] == 200 and settings["imgsz"] == 640
    assert settings["batch"] == 4 and settings["nbs"] == 16
    assert settings["cos_lr"] is True and settings["optimizer"] == "AdamW"
    assert settings["amp"] is False and settings["lr0"] == .0003
    runtime = settings["dg_runtime"]
    assert runtime["resume_overrides"] == {"amp": False, "lr0": .0003}
    assert runtime["resume_name"] == "yolo11n_dg_b4_recovered_fp32"
    assert runtime["dcn_debug_checks"] is True and runtime["cuda_debug"] is False


def test_runtime_is_available_before_upstream_constructor_resume_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = {"resume_overrides": {"amp": False, "lr0": .0003}}
    _resume_trainer(monkeypatch, tmp_path, runtime)

    def upstream_constructor(self: Any, *args: Any, **kwargs: Any) -> None:
        assert self.dg_runtime == runtime
        self.check_resume({})

    monkeypatch.setattr(DetectionTrainer, "__init__", upstream_constructor)
    trainer = DgDetectionTrainer(overrides={"device": "cpu"}, dg_runtime=runtime)
    assert trainer.args.amp is False and trainer.args.lr0 == .0003
    runtime["resume_overrides"]["lr0"] = .8
    assert trainer.dg_runtime["resume_overrides"]["lr0"] == .0003


def test_bounded_recovery_overrides_replace_checkpoint_values(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recovery = {"amp": False, "lr0": .0003, "nbs": 32, "workers": 0}
    trainer = _resume_trainer(monkeypatch, tmp_path, {"resume_overrides": recovery})
    trainer.check_resume({"amp": True, "lr0": .1})
    assert trainer.args.amp is False and trainer.args.lr0 == .0003
    assert trainer.args.nbs == 32 and trainer.args.workers == 0
    assert trainer.dg_resume_overrides == recovery
    assert trainer.args.name == "original"


@pytest.mark.parametrize("recovery", [
    {"optimizer": "SGD"}, {"data": "another.yaml"}, {"nbs": 0}, {"nbs": 1.5}, {"nbs": True},
    {"amp": "false"}, {"amp": 0}, {"lr0": float("nan")}, {"lr0": float("inf")}, {"lr0": 0},
    {"lr0": -.01}, {"lr0": True}, {"workers": -1},
])
def test_invalid_recovery_overrides_are_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, recovery: dict[str, Any]) -> None:
    trainer = _resume_trainer(monkeypatch, tmp_path, {"resume_overrides": recovery})
    with pytest.raises(ValueError):
        trainer.check_resume({})


def test_resume_fork_changes_output_arguments_and_preserves_source_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = tmp_path / "runs/original"
    source.mkdir(parents=True)
    source_csv = source / "results.csv"
    source_csv.write_text("epoch,loss\n21,0.9\n", encoding="utf-8")
    before = source_csv.read_bytes()
    trainer = _resume_trainer(monkeypatch, tmp_path, {"resume_name": "recovery_fp32", "resume_overrides": {"amp": False}})
    trainer.check_resume({})
    assert trainer.args.name == "recovery_fp32"
    assert Path(trainer.args.save_dir) == tmp_path / "runs/recovery_fp32"
    assert trainer.args.exist_ok is True
    assert source_csv.read_bytes() == before


def test_nonempty_recovery_directory_collision_does_not_touch_either_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source, destination = tmp_path / "runs/original", tmp_path / "runs/recovery_fp32"
    source.mkdir(parents=True)
    destination.mkdir()
    original, other = source / "last.pt", destination / "results.csv"
    original.write_bytes(b"original checkpoint")
    other.write_bytes(b"another experiment")
    trainer = _resume_trainer(monkeypatch, tmp_path, {"resume_name": "recovery_fp32"})
    with pytest.raises(FileExistsError, match="not empty"):
        trainer.check_resume({})
    assert original.read_bytes() == b"original checkpoint" and other.read_bytes() == b"another experiment"


def _optimizer_and_scheduler(model: nn.Module, lr: float) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW([
        {"params": [parameters[0]], "weight_decay": .0005},
        {"params": [parameters[1]], "weight_decay": 0.},
        {"params": [parameters[2]], "weight_decay": 0.},
    ], lr=lr, betas=(.937, .999))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: .8 ** epoch)
    return optimizer, scheduler


def _tiny_model() -> nn.Module:
    model = nn.Linear(2, 2)
    model.register_parameter("extra", nn.Parameter(torch.ones(1)))
    return model


def _cpu_scaler() -> torch.cuda.amp.GradScaler:
    # Recreate the CPU state representation used by GradScaler unpickling. The
    # REAL load_state_dict/state_dict methods operate on these host tensors;
    # no scale/step kernel or CUDA lazy initialization is invoked in this test.
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    scaler.__setstate__({
        "_enabled": True, "_init_scale": 1., "_scale": torch.tensor(1.),
        "_growth_factor": 2., "_backoff_factor": .5, "_growth_interval": 2000,
        "_init_growth_tracker": 0, "_growth_tracker": torch.tensor(0, dtype=torch.int32),
    })
    return scaler


def _state_trainer(lr: float) -> DgDetectionTrainer:
    trainer = DgDetectionTrainer.__new__(DgDetectionTrainer)
    trainer.args = SimpleNamespace(lr0=lr)
    trainer.dg_resume_overrides = {"lr0": lr}
    trainer.model = _tiny_model()
    trainer.optimizer, trainer.scheduler = _optimizer_and_scheduler(trainer.model, lr)
    trainer.scaler = _cpu_scaler()
    trainer.ema = True  # Upstream reconstructs the real ModelEMA on this CPU model.
    return trainer


def _assert_optimizer_moments_restored(optimizer: torch.optim.AdamW, saved: dict[str, Any]) -> None:
    for group, saved_group in zip(optimizer.param_groups, saved["param_groups"]):
        for parameter, saved_id in zip(group["params"], saved_group["params"]):
            restored = optimizer.state[parameter]
            for key in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(restored[key], saved["state"][saved_id][key])


def test_real_adamw_moments_scaler_and_lambdalr_rebase_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _cpu_only(monkeypatch)
    source_model = _tiny_model()
    source_optimizer, source_scheduler = _optimizer_and_scheduler(source_model, .001)
    for step in range(2):
        source_optimizer.zero_grad()
        for index, parameter in enumerate(source_model.parameters()):
            parameter.grad = torch.full_like(parameter, .1 * (step + 1) * (index + 1))
        source_optimizer.step()
        source_scheduler.step()
    saved_optimizer = copy.deepcopy(source_optimizer.state_dict())
    saved_scaler = {"scale": 2048., "growth_factor": 2., "backoff_factor": .5, "growth_interval": 1000, "_growth_tracker": 17}
    checkpoint = {"optimizer": saved_optimizer, "scaler": saved_scaler, "ema": copy.deepcopy(source_model),
                  "updates": 107, "best_fitness": .41, "train_args": {"lr0": .001}}
    trainer = _state_trainer(.0003)
    trainer._load_checkpoint_state(checkpoint)
    _assert_optimizer_moments_restored(trainer.optimizer, saved_optimizer)
    assert trainer.scaler.state_dict() == saved_scaler
    assert trainer.best_fitness == .41 and trainer.ema.updates == 107
    for key, value in checkpoint["ema"].state_dict().items():
        assert torch.equal(trainer.ema.ema.state_dict()[key], value)
    assert trainer.scheduler.base_lrs == pytest.approx([.0003] * 3)
    for group, saved_group in zip(trainer.optimizer.param_groups, saved_optimizer["param_groups"]):
        assert group["initial_lr"] == pytest.approx(saved_group["initial_lr"] * .3)
        assert group["lr"] == pytest.approx(saved_group["lr"] * .3)

    # A later FP32 checkpoint records the new base LR. Resuming that checkpoint
    # must restore its schedule once, without multiplying an additional .3.
    next_checkpoint = {**checkpoint, "optimizer": copy.deepcopy(trainer.optimizer.state_dict()),
                       "scaler": copy.deepcopy(trainer.scaler.state_dict()),
                       "ema": copy.deepcopy(trainer.ema.ema), "train_args": {"lr0": .0003}}
    second = _state_trainer(.0003)
    second._load_checkpoint_state(next_checkpoint)
    _assert_optimizer_moments_restored(second.optimizer, next_checkpoint["optimizer"])
    assert second.scaler.state_dict() == saved_scaler
    assert second.scheduler.base_lrs == pytest.approx([.0003] * 3)
    assert [group["lr"] for group in second.optimizer.param_groups] == pytest.approx([group["lr"] for group in trainer.optimizer.param_groups])
    assert [group["initial_lr"] for group in second.optimizer.param_groups] == pytest.approx([.0003] * 3)
    second.scheduler.last_epoch = source_scheduler.last_epoch
    second.optimizer.step()  # No gradients: preserve moments, follow the real scheduler call order.
    second.scheduler.step()
    assert [group["lr"] for group in second.optimizer.param_groups] == pytest.approx([.0003 * .8 ** 3] * 3)


def test_bad_resume_preflight_stops_before_model_loading_or_device_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _cpu_only(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(ROOT / "configs/train-stable-fp32.yaml"),
                                      "--resume", str(tmp_path / "bad.pt"), "--device", "0", "--no-tensorboard"])
    monkeypatch.setenv("DG_DCNV3_DEBUG", "0")
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "0")
    monkeypatch.setattr(train, "ensure_conda", Mock())
    monkeypatch.setattr(train, "setup_logging", Mock())
    failure = CheckpointAuditError("raw EMA running_var is Inf")
    preflight = Mock(side_effect=failure)
    model_loader, device_selector, budget = Mock(), Mock(), Mock()
    monkeypatch.setattr(train, "assert_checkpoint_resumable", preflight)
    monkeypatch.setattr(train, "load_model", model_loader)
    monkeypatch.setattr(torch_utils, "select_device", device_selector)
    monkeypatch.setattr(train, "configure_cuda_budget", budget)
    with pytest.raises(CheckpointAuditError) as caught:
        train.main()
    assert caught.value is failure
    preflight.assert_called_once()
    model_loader.assert_not_called()
    device_selector.assert_not_called()
    budget.assert_not_called()


def test_explicit_cli_recovery_options_override_preset_through_partial_trainer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _cpu_only(monkeypatch)
    source = tmp_path / "original/weights/epoch20.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"preserved source checkpoint")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(ROOT / "configs/train-stable-fp32.yaml"),
                                      "--resume", str(source), "--device", "cpu", "--no-tensorboard",
                                      "--no-amp", "--lr0", ".0002", "--resume-name", "explicit_recovery"])
    monkeypatch.setenv("DG_DCNV3_DEBUG", "0")
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(train, "ensure_conda", Mock())
    monkeypatch.setattr(train, "setup_logging", Mock())
    preset = train.load_training_settings(ROOT / "configs/train-stable-fp32.yaml")
    preset["dg_runtime"]["resume_overrides"] = {"amp": True, "lr0": .0008}
    monkeypatch.setattr(train, "load_training_settings", Mock(return_value=preset))
    monkeypatch.setattr(train, "assert_checkpoint_resumable", Mock(return_value={"completed_epochs": 21}))
    monkeypatch.setattr(torch_utils, "init_seeds", Mock())
    data = tmp_path / "local-data.yaml"
    monkeypatch.setattr(train, "resolve_data_config", lambda path: data)
    original_loader = train.load_yaml
    monkeypatch.setattr(train, "load_yaml", lambda path: {"names": ["person", "cat", "dog"]} if Path(path) == data else original_loader(path))
    model = SimpleNamespace(model=SimpleNamespace(yaml={"dg": {"p2": True}}), overrides={"model": "saved-architecture.yaml"},
                            trainer=SimpleNamespace(save_dir=tmp_path), train=Mock())
    model_loader = Mock(return_value=model)
    monkeypatch.setattr(train, "load_model", model_loader)
    cleanup, logging_setup = Mock(), Mock()
    logging_setup.return_value = cleanup
    monkeypatch.setattr(train, "attach_logging", logging_setup)
    train.main()
    arguments = model.train.call_args.kwargs
    factory = arguments["trainer"]
    assert isinstance(factory, partial) and factory.func is DgDetectionTrainer
    runtime = factory.keywords["dg_runtime"]
    assert runtime["resume_overrides"] == {"amp": False, "lr0": .0002}
    assert runtime["resume_name"] == "explicit_recovery"
    assert arguments["amp"] is False and arguments["lr0"] == .0002
    assert arguments["resume"] == str(source.resolve()) and arguments["model"] == "saved-architecture.yaml"
    assert "dg_runtime" not in arguments and "resume_name" not in arguments and "dcn_debug_checks" not in arguments
    assert source.read_bytes() == b"preserved source checkpoint"
    model_loader.assert_called_once_with(source.resolve())
    cleanup.assert_called_once_with()
