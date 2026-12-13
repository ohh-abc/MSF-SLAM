"""CPU/mock boundaries for local presets, batch memory limits and crash metadata."""
from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER as ULTRALYTICS_LOGGER
from ultralytics.utils import torch_utils

import train
from models.yolo11n_dg import DgDetectionTrainer

ROOT = Path(__file__).resolve().parents[1]


def _forbid_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "is_available", "device_count", "current_device", "get_device_properties", "get_device_name",
        "set_per_process_memory_fraction", "memory_stats", "mem_get_info", "synchronize", "empty_cache",
    ):
        monkeypatch.setattr(torch.cuda, name, Mock(side_effect=AssertionError(f"CUDA {name} must not be called")))


def _tensor_free(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return False
    if isinstance(value, Mapping):
        return all(_tensor_free(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(_tensor_free(item) for item in value)
    return True


def _bare_trainer(batch_size: int = 4, world_size: int = 1) -> DgDetectionTrainer:
    trainer = DgDetectionTrainer.__new__(DgDetectionTrainer)
    trainer.batch_size, trainer.world_size, trainer.epoch = batch_size, world_size, 3
    return trainer


def _callback_model() -> SimpleNamespace:
    callbacks: dict[str, list[Any]] = {}
    return SimpleNamespace(callbacks=callbacks,
                           add_callback=lambda event, callback: callbacks.setdefault(event, []).append(callback))


def test_local_preset_inherits_schedule_and_augmentations() -> None:
    settings = train.load_training_settings(ROOT / "configs" / "train-rtx3080ti.yaml")
    assert settings["epochs"] == 200 and settings["imgsz"] == 640
    assert settings["batch"] == 4 and settings["nbs"] == 16 and settings["workers"] == 2
    assert settings["optimizer"] == "AdamW" and settings["lr0"] == .001
    assert settings["mosaic"] == .3 and settings["mixup"] == .05
    assert settings["cos_lr"] is True and settings["amp"] is True
    assert settings["dg_runtime"]["dcn_backend"] == "torchvision"
    assert settings["dg_runtime"]["cuda_memory_fraction"] == .85
    assert "extends" not in settings


def test_nested_preset_inheritance_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = Mock(side_effect=[{"extends": "base.yaml", "batch": 4}, {"extends": "grandparent.yaml"}])
    monkeypatch.setattr(train, "load_yaml", loader)
    with pytest.raises(ValueError, match="one extends level"):
        train.load_training_settings("nested.yaml")
    assert loader.call_count == 2


@pytest.mark.parametrize("options,expected_nbs", [([], 16), (["--set", "nbs=32"], 32), (["--accumulate", "8"], 16)])
def test_cpu_entrypoint_keeps_runtime_out_of_ultralytics_kwargs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, options: list[str], expected_nbs: int,
) -> None:
    _forbid_cuda(monkeypatch)
    # Use the REAL select_device CPU branch: a wrong installed-helper signature
    # must fail here rather than be hidden by a permissive Mock.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--config", str(ROOT / "configs" / "train-rtx3080ti.yaml"),
        "--device", "cpu", "--no-tensorboard", "--batch", "2", "--epochs", "1",
        "--pretrained", "false", "--dcn-backend", "pytorch", *options,
    ])
    monkeypatch.setattr(train, "ensure_conda", Mock())
    monkeypatch.setattr(train, "setup_logging", Mock())
    monkeypatch.setattr(torch_utils, "init_seeds", Mock())
    dataset_path = tmp_path / "mock-dataset.yaml"
    monkeypatch.setattr(train, "resolve_data_config", lambda path: dataset_path)
    original_load_yaml = train.load_yaml
    monkeypatch.setattr(train, "load_yaml", lambda path: {"names": ["person", "cat", "dog"]}
                        if Path(path) == dataset_path else original_load_yaml(path))
    model = SimpleNamespace(
        model=SimpleNamespace(yaml={"dg": {"p2": True}}),
        overrides={"model": "mock-model.yaml"}, trainer=SimpleNamespace(save_dir=tmp_path), train=Mock(),
    )
    factory = Mock(return_value=model)
    monkeypatch.setattr(train, "build_model", factory)
    cleanup = Mock()
    logging_setup = Mock(return_value=cleanup)
    monkeypatch.setattr(train, "attach_logging", logging_setup)
    train.main()
    arguments = model.train.call_args.kwargs
    assert arguments["batch"] == 2 and arguments["nbs"] == expected_nbs
    assert arguments["workers"] == 2 and arguments["epochs"] == 1 and arguments["imgsz"] == 640
    assert arguments["trainer"] is DgDetectionTrainer and arguments["pretrained"] is False
    assert "dg_runtime" not in arguments and "tensorboard" not in arguments and "extends" not in arguments
    assert "cuda_memory_fraction" not in arguments and "cuda_debug" not in arguments
    assert "memory_log_interval" not in arguments and "dcn_backend" not in arguments
    assert factory.call_args.kwargs["backend"] == "pytorch"
    manifest = logging_setup.call_args.args[2]
    assert manifest["device"] == "cpu"
    assert manifest["dg_runtime"]["cuda_budget"]["status"] == "cpu_skipped"
    assert manifest["dg_runtime"]["dcn_backend"] == "pytorch"
    cleanup.assert_called_once_with()


@pytest.mark.parametrize("global_batch,world_size,incoming,mode,expected", [
    (4, 1, 8, "train", 8), (4, 1, 8, "val", 4), (8, 2, 8, "val", 4), (4, 1, 2, "val", 2),
])
def test_validation_loader_respects_training_per_device_budget(
    monkeypatch: pytest.MonkeyPatch, global_batch: int, world_size: int,
    incoming: int, mode: str, expected: int,
) -> None:
    trainer = _bare_trainer(global_batch, world_size)
    loader = Mock(return_value=object())
    monkeypatch.setattr(DetectionTrainer, "get_dataloader", loader)
    result = trainer.get_dataloader("local/images", batch_size=incoming, rank=-1, mode=mode)
    loader.assert_called_once_with("local/images", expected, -1, mode)
    assert result is loader.return_value


def test_batch_metadata_is_ready_before_preprocess_failure_and_holds_no_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_cuda(monkeypatch)
    trainer = _bare_trainer()
    batch = {"img": torch.zeros(2, 3, 16, 16, dtype=torch.uint8), "cls": torch.zeros(3, 1),
             "im_file": [Path("frames/a.png"), "frames/b.png"]}
    failure = RuntimeError("CUDA error: unknown error during preprocess")
    monkeypatch.setattr(DetectionTrainer, "preprocess_batch", Mock(side_effect=failure))
    with pytest.raises(RuntimeError) as caught:
        trainer.preprocess_batch(batch)
    assert caught.value is failure
    metadata = trainer.dg_last_batch
    assert metadata["phase"] == "train" and metadata["global_batch"] == 1 and metadata["epoch"] == 4
    assert metadata["input_shape_before_preprocess"] == [2, 3, 16, 16] and metadata["instances"] == 3
    assert metadata["image_files"] == [str(Path("frames/a.png")), "frames/b.png"]
    assert "input_shape" not in metadata and _tensor_free(metadata)


def test_preprocess_records_actual_resized_shape_without_retaining_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = _bare_trainer()
    batch = {"img": torch.zeros(2, 3, 16, 16), "cls": torch.zeros(0, 1)}
    processed = {**batch, "img": torch.zeros(2, 3, 12, 12)}
    monkeypatch.setattr(DetectionTrainer, "preprocess_batch", Mock(return_value=processed))
    assert trainer.preprocess_batch(batch) is processed
    assert trainer.dg_last_batch["input_shape_before_preprocess"] == [2, 3, 16, 16]
    assert trainer.dg_last_batch["input_shape"] == [2, 3, 12, 12]
    assert trainer.dg_last_batch["instances"] == 0 and _tensor_free(trainer.dg_last_batch)


@pytest.mark.parametrize("method", ["validate", "final_eval"])
def test_validation_failure_does_not_report_a_stale_training_batch(
    monkeypatch: pytest.MonkeyPatch, method: str,
) -> None:
    _forbid_cuda(monkeypatch)
    trainer = _bare_trainer()
    trainer.test_loader = SimpleNamespace(batch_size=4)
    trainer.dg_last_batch = {"phase": "train", "image_files": ["training_frame.png"], "global_batch": 3105}
    failure = RuntimeError("CUDA error: unknown error during validation")
    monkeypatch.setattr(DetectionTrainer, method, Mock(side_effect=failure))
    with pytest.raises(RuntimeError) as caught:
        getattr(trainer, method)()
    assert caught.value is failure
    assert trainer.dg_last_batch["phase"] == "validation" and trainer.dg_last_batch["epoch"] == 4
    assert trainer.dg_last_batch["batch_size"] == 4 and "image_files" not in trainer.dg_last_batch
    assert "global_batch" not in trainer.dg_last_batch and _tensor_free(trainer.dg_last_batch)


def test_tensorboard_cleanup_cannot_replace_original_training_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _forbid_cuda(monkeypatch)
    writer = Mock()
    writer.close.side_effect = RuntimeError("simulated TensorBoard close failure")
    module = ModuleType("torch.utils.tensorboard")
    module.SummaryWriter = Mock(return_value=writer)
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", module)
    model = _callback_model()
    trainer = SimpleNamespace(save_dir=tmp_path, model=SimpleNamespace(), device=torch.device("cpu"),
                              args=SimpleNamespace(nbs=16, batch=4), batch_size=4, accumulate=4)
    original_handlers = {logging.getLogger(): list(logging.getLogger().handlers),
                         ULTRALYTICS_LOGGER: list(ULTRALYTICS_LOGGER.handlers)}
    try:
        cleanup = train.attach_logging(model, True, {"dg_runtime": {"memory_log_interval": 0}})
        model.callbacks["on_pretrain_routine_end"][0](trainer)
        failure = RuntimeError("CUDA error: unknown error in training")
        with pytest.raises(RuntimeError) as caught:
            try:
                raise failure
            finally:
                cleanup()
        assert caught.value is failure
        writer.close.assert_called_once_with()
        cleanup()  # cleanup remains idempotent after the failed close.
        writer.close.assert_called_once_with()
    finally:
        for logger, handlers in original_handlers.items():
            for handler in list(logger.handlers):
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()
