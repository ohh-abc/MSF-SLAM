"""Audit raw saved EMA/model buffers and optimizer values on CPU before resume."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.common import ensure_conda, resolve_path, setup_logging  # noqa: E402
from utils.checkpoints import audit_checkpoints, discover_checkpoints, write_audit_report  # noqa: E402

LOGGER = logging.getLogger("dg_yolo.checkpoint_audit")


def main() -> None:
    ensure_conda()
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", default="runs/dynamic_yolo/yolo11n_dg_b4", help="Run containing weights/ and optional resume_backups/")
    source.add_argument("--weights", "--weights-list", "--weightslist", dest="weights", nargs="+", help="Explicit trusted local checkpoints")
    parser.add_argument("--max-files", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for bounded tensor reductions")
    parser.add_argument("--output", default="reports/checkpoint_nan_audit.json")
    args = parser.parse_args()
    if args.max_files < 1 or args.threads < 1:
        raise ValueError("--max-files and --threads must be positive.")
    torch.set_num_threads(args.threads)
    if args.weights:
        paths = sorted({resolve_path(path).resolve() for path in args.weights}, key=lambda path: str(path).lower())
        if len(paths) > args.max_files:
            raise ValueError(f"Requested {len(paths)} checkpoints exceeds --max-files={args.max_files}; increase the explicit bound.")
    else:
        paths = discover_checkpoints(resolve_path(args.run), max_files=args.max_files)
    if not paths:
        raise FileNotFoundError("No checkpoints found in the selected run/weights directory.")
    LOGGER.info("Auditing %d raw checkpoint(s), CPU only", len(paths))
    report = audit_checkpoints(paths)
    output = resolve_path(args.output)
    write_audit_report(output, report)
    for item in report["files"]:
        if not item["loaded"]:
            LOGGER.error("%s: %s", item["source"], item["error"])
            continue
        invalid = sum(len(item[name]["invalid_tensors"]) for name in ("model", "ema", "optimizer", "scaler"))
        LOGGER.info("%s: saved epoch=%s (human=%s), invalid tensors=%d, EMA buffers=%d, optimizer finite=%s, resume=%s",
                    Path(item["source"]).name, item["epoch"], item["epoch_human"], invalid,
                    item["ema"]["buffer_tensors"], item["optimizer"]["valid"], item["resume_valid"])
        for section in ("model", "ema", "optimizer", "scaler"):
            bad = [tensor for tensor in item[section]["tensors"] if not tensor["valid"]]
            for tensor in bad[:5]:
                LOGGER.warning("  %s: %s nan=%s +inf=%s -inf=%s finite_abs_max=%s",
                               tensor["name"], tensor["dtype"], tensor.get("nan"), tensor.get("posinf"),
                               tensor.get("neginf"), tensor.get("finite_abs_max"))
    LOGGER.info("Latest safe unstripped resume candidate: %s", report["resume_candidate"])
    LOGGER.info("Full raw tensor audit: %s", output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        LOGGER.error("Checkpoint audit failed: %s", error)
        raise SystemExit(1) from error
