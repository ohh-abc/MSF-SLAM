"""Train the detector using the existing Conda PyTorch/CUDA environment."""
from __future__ import annotations

import argparse
import importlib.metadata
import logging
import json
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable

import torch
import yaml

from utils.common import ROOT, ensure_conda, load_yaml, resolve_data_config, resolve_path, setup_logging, write_json
from utils.cuda_diagnostics import configure_cuda_budget, cuda_memory_snapshot, write_training_failure
from utils.checkpoints import assert_checkpoint_resumable
from models.yolo11n_dg import ABLATIONS, DgDetectionTrainer, build_model, load_model

LOGGER = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    for key in ("model", "pretrained", "data", "optimizer", "device", "project", "name"):
        parser.add_argument(f"--{key}", default=None)
    for key in ("epochs", "batch", "imgsz", "workers", "seed", "patience", "save-period"):
        parser.add_argument(f"--{key}", type=int, default=None)
    for key in ("lr0", "lrf", "weight-decay", "momentum", "warmup-epochs", "fraction"):
        parser.add_argument(f"--{key}", type=float, default=None)
    for key in ("amp", "cos-lr", "p2", "repconv", "dcnv3", "dyhead", "tensorboard"):
        parser.add_argument(f"--{key}", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ablation", choices=list(ABLATIONS), default="full")
    parser.add_argument("--dcn-backend", choices=("auto", "official", "torchvision", "pytorch", "conv"),
                        help="conv explicitly trains the approximate static variant for deployment")
    parser.add_argument("--accumulate", type=int, help="Effective batch = physical batch * this value; warmup uses upstream ramp")
    parser.add_argument("--resume", metavar="LAST_PT")
    parser.add_argument("--resume-name", help="Fork resumed training into a new run name, preserving the source run")
    parser.add_argument("--dcn-debug-checks", action=argparse.BooleanOptionalAction, default=None,
                        help="Check DCNv3 sampling values without forcing all CUDA launches to be synchronous")
    parser.add_argument("--cuda-debug", action=argparse.BooleanOptionalAction, default=None,
                        help="Synchronous CUDA errors and DCNv3 numerical checks; slower diagnostic run")
    parser.add_argument("--cuda-memory-fraction", type=float,
                        help="Optional per-process allocator limit as a fraction of GPU memory, e.g. 0.85")
    parser.add_argument("--memory-log-interval", type=int,
                        help="Record cached CUDA memory counters every N training batches; 0 disables sampling")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=YAML_VALUE",
                        help="Additional Ultralytics options, e.g. --set mosaic=0.2 --set close_mosaic=10")
    parser.add_argument("--dry-run", action="store_true", help="Construct architecture and print configuration, no training")
    return parser.parse_args()


def load_training_settings(path: str | Path) -> dict[str, Any]:
    """A local hardware preset may extend the ordinary training defaults once."""
    settings = load_yaml(path)
    parent = settings.pop("extends", None)
    if parent is not None:
        base = load_yaml(parent)
        if "extends" in base:
            raise ValueError("Training presets support one extends level")
        base.update(settings)
        settings = base
    return settings


def attach_logging(model: Any, tensorboard: bool, manifest: dict) -> Callable[[], None]:
    writer: list[Any] = [None]

    def start(trainer: Any) -> None:
        logfile = trainer.save_dir / "training.log"
        file_handler = logging.FileHandler(logfile, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(file_handler)
        # Ultralytics logs on its own logger, so capture its epoch messages too.
        from ultralytics.utils import LOGGER as ultra_logger
        ultra_logger.addHandler(file_handler)
        manifest["effective_trainer_arguments"] = vars(trainer.args).copy()
        write_json(trainer.save_dir / "environment.json", manifest)
        if hasattr(trainer.model, "transfer_report"):
            write_json(trainer.save_dir / "pretrained_transfer.json", {
                "pretrained_source": manifest.get("pretrained_source"),
                "initial_pretrained_transfer": manifest.get("pretrained_transfer"),
                "trainer_model_reconstruction": trainer.model.transfer_report,
            })
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            writer[0] = SummaryWriter(str(trainer.save_dir / "tensorboard"))
        LOGGER.info("Physical batch=%s; nominal batch=%s; accumulate=%s (warmup ramps from 1)",
                    trainer.batch_size, trainer.args.nbs, trainer.accumulate)
        record_memory(trainer, include_driver=True)

    def record_memory(trainer: Any, include_driver: bool = False) -> None:
        if trainer.device.type != "cuda":
            return
        snapshot = cuda_memory_snapshot(trainer.device.index or 0, include_driver=include_driver)
        snapshot.update(epoch=int(getattr(trainer, "epoch", 0)) + 1,
                        global_batch=int(getattr(trainer, "_dg_batch_counter", 0)),
                        recorded_at_unix=time.time())
        trainer.dg_last_memory = snapshot
        try:
            with (trainer.save_dir / "cuda_memory.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(snapshot, ensure_ascii=False, allow_nan=False) + "\n")
        except (OSError, ValueError):
            LOGGER.exception("Could not persist CUDA memory sample; training continues")

    def batch_end(trainer: Any) -> None:
        interval = manifest["dg_runtime"]["memory_log_interval"]
        count = int(getattr(trainer, "_dg_batch_counter", 0))
        if interval and (count == 1 or count % interval == 0):
            record_memory(trainer)

    def epoch(trainer: Any) -> None:
        if writer[0] is None:
            return
        values = dict(trainer.metrics)
        values.update(trainer.label_loss_items(trainer.tloss, prefix="train"))
        values.update(trainer.lr)
        for key, value in values.items():
            writer[0].add_scalar(key, float(value), trainer.epoch + 1)
        writer[0].flush()

    def end(trainer: Any) -> None:
        record_memory(trainer)
        if hasattr(trainer, "dg_last_memory"):
            try:
                write_json(trainer.save_dir / "cuda_memory_summary.json", trainer.dg_last_memory)
            except (OSError, ValueError):
                LOGGER.exception("Could not persist CUDA memory summary")
        close_writer()

    def close_writer() -> None:
        if writer[0]:
            try:
                writer[0].close()
            except Exception:
                LOGGER.exception("TensorBoard cleanup failed; preserving the training result or original exception")
            writer[0] = None

    # Scalar logging avoids a costly automatic TensorBoard graph trace of DCNv3.
    for event, callbacks in model.callbacks.items():
        model.callbacks[event] = [cb for cb in callbacks if "tensorboard" not in cb.__module__]
    model.add_callback("on_pretrain_routine_end", start)
    model.add_callback("on_train_batch_end", batch_end)
    model.add_callback("on_fit_epoch_end", epoch)
    model.add_callback("on_train_end", end)
    return close_writer


def main() -> None:
    args = parse_args()
    ensure_conda()
    setup_logging()
    settings = load_training_settings(args.config)
    training = dict(settings)
    runtime = training.pop("dg_runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("dg_runtime must be a mapping")
    runtime = dict(runtime)
    for key in ("dcn_backend", "cuda_debug", "cuda_memory_fraction", "memory_log_interval",
                "resume_name", "dcn_debug_checks"):
        value = getattr(args, key)
        if value is not None:
            runtime[key] = value
    runtime.setdefault("cuda_debug", False)
    runtime.setdefault("cuda_memory_fraction", None)
    runtime.setdefault("memory_log_interval", 0)
    runtime.setdefault("dcn_debug_checks", False)
    if not isinstance(runtime["memory_log_interval"], int) or runtime["memory_log_interval"] < 0:
        raise ValueError("memory_log_interval must be a nonnegative integer")
    if runtime["cuda_debug"]:
        # Set before the first CUDA operation, including seeding and model setup.
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
        os.environ["DG_DCNV3_DEBUG"] = "1"
        LOGGER.warning("CUDA debugging enabled: synchronous execution and strict DCNv3 number checks")
    elif runtime["dcn_debug_checks"]:
        os.environ["DG_DCNV3_DEBUG"] = "1"
        LOGGER.info("DCNv3 finite-value checks enabled; CUDA launch blocking is unchanged")
    tensorboard = bool(training.pop("tensorboard", True))
    for key, value in vars(args).items():
        if key in training and value is not None:
            training[key] = value
    if args.tensorboard is not None:
        tensorboard = args.tensorboard
    for option in args.set:
        if "=" not in option:
            raise ValueError(f"Invalid override {option!r}; use KEY=VALUE")
        key, value = option.split("=", 1)
        if key in {"dg_runtime", "tensorboard", "extends"}:
            raise ValueError(f"--set {key} is reserved; use its dedicated CLI option or configuration field")
        training[key] = yaml.safe_load(value)
    if args.accumulate is not None:
        if args.accumulate < 1 or training["batch"] < 1:
            raise ValueError("--accumulate requires a positive integer batch and value")
        training["nbs"] = training["batch"] * args.accumulate
    elif args.batch is not None:
        # Keep the configured effective batch=16 when physical batch is reduced.
        training["nbs"] = max(int(training.get("nbs", 16)), args.batch)
    if args.resume:
        resume_overrides = dict(runtime.get("resume_overrides", {}))
        for key in ("amp", "lr0", "workers"):
            if getattr(args, key) is not None:
                resume_overrides[key] = getattr(args, key)
        if args.accumulate is not None:
            resume_overrides["nbs"] = training["nbs"]
        runtime["resume_overrides"] = resume_overrides
        # Raw CPU inspection precedes casts/fusion and CUDA initialization.
        resume_audit = assert_checkpoint_resumable(resolve_path(args.resume))
        LOGGER.info("Resume preflight passed: completed epochs=%s; checkpoint=%s",
                    resume_audit["completed_epochs"], args.resume)
    training["data"] = str(resolve_data_config(training["data"]))
    training["project"] = str(resolve_path(training["project"]))
    from ultralytics.utils.torch_utils import init_seeds, select_device
    # Select visibility before any properties query/allocator cap initializes CUDA.
    # Ultralytics remaps the chosen physical device(s) to logical cuda:0, cuda:1...
    selected_device = select_device(str(training["device"]), verbose=False)
    visible_devices = "cpu" if selected_device.type == "cpu" else ",".join(
        str(index) for index in range(len(str(training["device"]).replace("cuda:", "").split(","))))
    if runtime["cuda_memory_fraction"] is not None and "," in visible_devices:
        raise ValueError("--cuda-memory-fraction is supported for single-GPU training; DDP subprocess limits need separate configuration")
    runtime["cuda_budget"] = configure_cuda_budget(visible_devices, runtime["cuda_memory_fraction"])
    dataset = load_yaml(training["data"])
    # Seed before creating new DCN/DyHead/RepConv weights, not only inside Trainer.
    init_seeds(int(training.get("seed", 0)), deterministic=bool(training.get("deterministic", True)))
    pretrained = training.pop("pretrained", "yolo11n.pt")
    if str(pretrained).lower() in {"none", "false", "0"}:
        pretrained = False
    if args.resume:
        model = load_model(resolve_path(args.resume))
        training["resume"] = str(resolve_path(args.resume))
        LOGGER.info("Resume keeps the checkpoint architecture/backend and training state. "
                    "Explicit recovery overrides: %s; fork name: %s",
                    runtime.get("resume_overrides"), runtime.get("resume_name"))
    else:
        model = build_model(training["model"], ablation=args.ablation, nc=len(dataset["names"]),
                            p2=args.p2, repconv=args.repconv, dcnv3=args.dcnv3, dyhead=args.dyhead,
                            backend=runtime.get("dcn_backend"))
        if pretrained and not args.dry_run:
            asset = resolve_path(pretrained)
            model.load(str(asset) if asset.exists() else str(pretrained))
    training["model"] = str(model.overrides.get("model", training["model"]))
    training["pretrained"] = bool(pretrained)
    if args.name is None and args.ablation != "full":
        training["name"] = f"yolo11n_{args.ablation}"
    manifest = {
        "python": sys.version, "conda_prefix": sys.prefix, "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda, "ultralytics": importlib.metadata.version("ultralytics"),
        "device": torch.cuda.get_device_name(selected_device) if selected_device.type == "cuda" else "cpu",
        "ablation": args.ablation, "dg": model.model.yaml.get("dg"), "arguments": training,
        "dg_runtime": runtime,
        "pretrained_source": str(pretrained), "pretrained_transfer": getattr(model.model, "transfer_report", None),
    }
    LOGGER.info("Resolved training configuration:\n%s", yaml.safe_dump(training, sort_keys=False))
    if args.dry_run:
        LOGGER.info("Model ready: stride=%s params=%d", model.model.stride.tolist(),
                    sum(p.numel() for p in model.model.parameters()))
        return
    if tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("TensorBoard missing. Run scripts/setup_conda.ps1 -Install, or --no-tensorboard.") from exc
    close_writer = attach_logging(model, tensorboard, manifest)
    begin = time.perf_counter()
    try:
        trainer_factory = partial(DgDetectionTrainer, dg_runtime=runtime) if (
            runtime.get("resume_overrides") or runtime.get("resume_name")) else DgDetectionTrainer
        model.train(trainer=trainer_factory, **training)
    except (RuntimeError, FloatingPointError) as exc:
        trainer = getattr(model, "trainer", None)
        if trainer is not None:
            try:
                report = trainer.save_dir / "failure.json"
                write_training_failure(report, exc, arguments=manifest, trainer=trainer)
                LOGGER.error("Training stopped; original traceback and last batch metadata saved to %s", report)
            except Exception:
                LOGGER.exception("Could not write failure report; preserving the original training exception")
        if "out of memory" in str(exc).lower():
            batch = int(training.get("batch", 4))
            smaller = max(1, batch // 2)
            accumulate = max(1, round(int(training.get("nbs", 16)) / smaller))
            LOGGER.error("CUDA OOM: start a fresh process with --batch %d --accumulate %d. "
                         "If needed, also reduce --imgsz 512. Keep a new --name for this run.", smaller, accumulate)
        elif isinstance(exc, FloatingPointError):
            LOGGER.error("A finite-value guard stopped training. Inspect failure.json for the affected tensor "
                         "and execution phase; existing valid checkpoints were preserved.")
        elif "cuda" in str(exc).lower():
            LOGGER.error("CUDA execution failed; stop this process. Use a fresh run with the 12 GiB preset "
                         "or --cuda-debug to locate the original kernel. See docs/cuda_training_failure.md.")
        raise
    finally:
        close_writer()
    LOGGER.info("Training finished after %.1fs; artifacts at %s", time.perf_counter() - begin, model.trainer.save_dir)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, FloatingPointError) as error:
        LOGGER.exception("%s", error)
        raise SystemExit(1) from error
