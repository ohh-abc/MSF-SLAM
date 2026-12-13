"""Bounded real-CUDA resume probe: one epoch, FP32 validation/save/best reload.

This diagnostic changes only a copied checkpoint's dataset/output metadata.
The 200-epoch schedule, saved epoch and optimizer/EMA state are retained. Its
best-selection threshold is deliberately reset after restoration is verified.
The source checkpoint and the full training run are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402
from models.yolo11n_dg import register_modules  # noqa: E402
from utils.checkpoints import audit_checkpoint, audit_raw_checkpoint, write_audit_report  # noqa: E402
from utils.common import ROOT, ensure_conda, resolve_path  # noqa: E402
from utils.cuda_diagnostics import cuda_memory_snapshot  # noqa: E402


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _checksum(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(handle.read()).hexdigest()


def _fp32_weights(audit: dict[str, Any], section: str) -> None:
    _require(audit["weights_valid"], f"Non-finite weights in {audit['source']}")
    for tensor in audit[section]["tensors"]:
        if tensor["dtype"].startswith(("torch.float", "torch.bfloat")):
            _require(tensor["dtype"] == "torch.float32", f"Unexpected stored dtype: {tensor['name']} {tensor['dtype']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/dynamic_yolo/yolo11n_dg_b4/weights/epoch20.pt")
    parser.add_argument("--data", default="runs/smoke_dataset_640_256/data.yaml")
    parser.add_argument("--output-name", default="fp32_resume_probe")
    parser.add_argument("--prepared", default=".cache/recovery_probe.pt", help="New copied fixture checkpoint; must not exist")
    args = parser.parse_args()
    ensure_conda()
    _require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.output_name)), "Use a simple unique output name")
    source, dataset, prepared = (resolve_path(path).resolve() for path in (args.checkpoint, args.data, args.prepared))
    output = ROOT / "runs" / "recovery_probe" / args.output_name
    _require(dataset.is_file(), f"Probe dataset YAML is missing: {dataset}")
    _require(not output.exists(), f"Probe directory already exists; choose --output-name: {output}")
    _require(prepared != source and not prepared.exists(), "Choose a new --prepared path; existing checkpoints are preserved")
    register_modules()
    torch.set_num_threads(2)
    source_checksum = _checksum(source)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    source_audit = audit_raw_checkpoint(checkpoint, source=source)
    _require(source_audit["resume_valid"], "Source raw checkpoint is not a finite resumable checkpoint")
    original_args = checkpoint["train_args"]
    _require(original_args["epochs"] == 200 and original_args["cos_lr"], "Probe requires the existing 200-epoch cosine schedule")
    source_epoch, start_epoch = int(checkpoint["epoch"]), int(checkpoint["epoch"]) + 1
    checkpoint["train_args"] = dict(original_args, data=str(dataset), workers=0,
        project=str(output.parent), name=args.output_name, save_dir=str(output), save_period=1)
    prepared.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting either the original or a prior fixture.
    with prepared.open("xb") as handle:
        torch.save(checkpoint, handle)
    report: dict[str, Any] = {
        "status": "running", "source_checkpoint": str(source), "source_sha256": source_checksum,
        "prepared_checkpoint": str(prepared), "output_directory": str(output),
        "source_epoch": source_epoch, "source_completed_epochs": start_epoch, "schedule_epochs": 200,
        "fixture_selection_note": "Loaded best_fitness is recorded before setting it to -1 solely to guarantee probe best.pt selection.",
        "validation_passes": [],
    }
    original_logging, original_argv = train.attach_logging, sys.argv
    model_reference: list[Any] = []
    phase_start: list[float] = []

    def logging_wrapper(model: Any, tensorboard: bool, manifest: dict[str, Any]) -> Any:
        cleanup = original_logging(model, tensorboard, manifest)
        model_reference.append(model)

        def restored(trainer: Any) -> None:
            _require(trainer.device.type == "cuda", "This probe requires actual CUDA execution in the existing environment")
            _require(trainer.start_epoch == start_epoch and trainer.epochs == 200, "Saved epoch/schedule was not restored")
            _require(not bool(trainer.amp) and not trainer.args.amp, "FP32 recovery AMP override was not applied")
            _require(trainer.batch_size == 4 and trainer.args.nbs == 16 and trainer.args.workers == 0, "Recovery batch/nbs/workers mismatch")
            _require(0 < len(trainer.train_loader) <= 64 and 0 < len(trainer.test_loader) <= 16,
                     "Probe data must fit at most 64 training and 16 validation batches")
            _require(math.isclose(trainer.args.lr0, .0003), "Recovery base LR override was not applied")
            _require(trainer.ema.updates == checkpoint["updates"], "EMA update counter was not restored")
            for name, tensor in trainer.ema.ema.state_dict().items():
                expected = checkpoint["ema"].state_dict()[name]
                _require(torch.equal(tensor.detach().cpu(), expected.to(dtype=tensor.dtype)), f"EMA restoration mismatch: {name}")
            restored_state = trainer.optimizer.state_dict()["state"]
            for index, expected_state in checkpoint["optimizer"]["state"].items():
                _require(index in restored_state, f"Missing restored optimizer state {index}")
                for name, expected in expected_state.items():
                    if isinstance(expected, torch.Tensor):
                        actual = restored_state[index][name].detach().cpu()
                        _require(bool(torch.isfinite(actual).all()) and torch.equal(actual, expected.to(dtype=actual.dtype)), f"Optimizer restoration mismatch: {index}.{name}")
            _require(all(math.isclose(lr, .0003) for lr in trainer.scheduler.base_lrs), "Cosine base learning rates were not rebased")
            report["restored"] = {"start_epoch": trainer.start_epoch, "next_epoch_human": trainer.start_epoch + 1,
                "epochs": trainer.epochs, "amp": bool(trainer.amp), "batch": trainer.batch_size,
                "nbs": trainer.args.nbs, "accumulate": trainer.accumulate, "workers": trainer.args.workers,
                "lr0": trainer.args.lr0, "current_lrs": [group["lr"] for group in trainer.optimizer.param_groups],
                "scheduler_base_lrs": list(trainer.scheduler.base_lrs), "scheduler_last_epoch": trainer.scheduler.last_epoch,
                "ema_updates": trainer.ema.updates, "optimizer_state_entries": len(restored_state),
                "saved_scaler": checkpoint.get("scaler"), "active_scaler": trainer.scaler.state_dict(),
                "scaler_note": "The saved scaler is inactive when recovery AMP is disabled.",
                "loaded_best_fitness": trainer.best_fitness, "training_batches": len(trainer.train_loader),
                "validation_batches": len(trainer.test_loader)}
            trainer.best_fitness = -1.0  # Diagnostic model-selection fixture only.
            torch.cuda.reset_peak_memory_stats(trainer.device)
            report["cuda_at_start"] = cuda_memory_snapshot(trainer.device.index or 0, include_driver=True)
            phase_start.append(time.perf_counter())

        def validation_started(validator: Any) -> None:
            report["validation_passes"].append({"training": bool(validator.training),
                "half": bool(validator.args.half), "device": str(validator.device)})
            _require(not validator.args.half, "Validation unexpectedly enabled FP16")

        def epoch_finished(trainer: Any) -> None:
            if "completed_epoch" in report:
                return  # Upstream fires this callback again after final best reload.
            _require(trainer.epoch == start_epoch, "Probe completed an unexpected epoch")
            _require(bool(torch.isfinite(trainer.tloss).all()), "Training loss became non-finite")
            _require(all(math.isfinite(float(value)) for value in trainer.metrics.values()), "Validation metrics became non-finite")
            report.update(completed_epoch=int(trainer.epoch), completed_epoch_human=int(trainer.epoch) + 1,
                actual_training_batches=int(trainer._dg_batch_counter), training_loss=trainer.tloss.detach().cpu().tolist(),
                epoch_validation_metrics=dict(trainer.metrics), training_and_epoch_validation_seconds=time.perf_counter() - phase_start[0],
                cuda_after_epoch=cuda_memory_snapshot(trainer.device.index or 0))
            trainer.stop = True  # Bound the unchanged 200-epoch schedule to one diagnostic epoch.

        model.add_callback("on_train_start", restored)
        model.add_callback("on_val_start", validation_started)
        model.add_callback("on_fit_epoch_end", epoch_finished)
        return cleanup

    train.attach_logging = logging_wrapper
    sys.argv = ["train.py", "--config", str(ROOT / "configs" / "train-stable-fp32.yaml"),
        "--resume", str(prepared), "--resume-name", args.output_name, "--data", str(dataset),
        "--workers", "0", "--batch", "4", "--imgsz", "640", "--no-tensorboard", "--memory-log-interval", "16"]
    begin = time.perf_counter()
    try:
        train.main()
        _require("completed_epoch" in report, "No complete probe epoch was recorded")
        _require(report["actual_training_batches"] == report["restored"]["training_batches"], "Probe exceeded one training epoch")
        _require([item["training"] for item in report["validation_passes"]] == [True, False], "Epoch validation and final best reload did not both complete")
        audits = {name: audit_checkpoint(output / "weights" / name) for name in (f"epoch{start_epoch}.pt", "last.pt", "best.pt")}
        for name, audit in audits.items():
            periodic = name.startswith("epoch")
            _fp32_weights(audit, "ema" if periodic else "model")
            _require(audit["resume_valid"] if periodic else audit["epoch"] == -1, f"Unexpected checkpoint finalization: {name}")
            if periodic:
                _require(audit["epoch"] == start_epoch, "Periodic checkpoint epoch mismatch")
                _require(not any(dtype in {"torch.float16", "torch.bfloat16"} for dtype in audit["optimizer"]["dtype_counts"]), "Optimizer was compressed to FP16")
        report.update(status="passed", checkpoint_audits=audits, final_validation_metrics=dict(model_reference[0].trainer.metrics))
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        train.attach_logging, sys.argv = original_logging, original_argv
        report["elapsed_seconds"] = time.perf_counter() - begin
        report["source_checkpoint_unchanged"] = _checksum(source) == source_checksum
        if not report["source_checkpoint_unchanged"]:
            report.update(status="failed", error="Original checkpoint changed during the probe")
        write_audit_report(ROOT / "reports" / "fp32_recovery_validation.json", report)
    _require(report["source_checkpoint_unchanged"], "Original checkpoint changed during the probe")


if __name__ == "__main__":
    main()
