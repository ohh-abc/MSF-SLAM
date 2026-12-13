"""Fuse RepConv and export a trained detector with explicit DCNv3 semantics."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
from typing import Any

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from models.dcnv3 import DCNv3
from models.yolo11n_dg import fuse_repconv, load_model
from utils.common import ensure_conda, resolve_path

LOGGER = logging.getLogger("dg_yolo.export")


def configure_export(model: Any, dcn_mode: str, export_format: str, opset: int) -> int:
    """Prepare a torch model in-place and return its number of DCNv3 layers."""
    modules = list(model.modules())
    deformable = [module for module in modules if isinstance(module, DCNv3)]
    if deformable and export_format in {"onnx", "engine"} and dcn_mode == "pytorch" and opset < 17:
        raise ValueError("Exact DCNv3 uses ONNX GridSample and requires --opset >= 17.")
    if deformable and export_format == "engine" and dcn_mode == "torchvision":
        raise ValueError(
            "This project does not install a TensorRT deformable-convolution plugin. "
            "Export exact DCNv3 with --dcn-export pytorch and TensorRT >= 8.6, or explicitly choose "
            "--dcn-export conv and fine-tune/re-evaluate the approximate model."
        )
    if deformable and dcn_mode == "conv":
        LOGGER.warning(
            "DCNv3 -> static convolution removes learned offsets and modulation. "
            "This is an APPROXIMATION, not an equivalent fusion. Fine-tune the conv "
            "variant and validate accuracy before deploying it."
        )
    if deformable and dcn_mode == "torchvision" and export_format == "onnx":
        raise ValueError(
            "torchvision deform_conv2d has no standard ONNX exporter in this project. "
            "Choose --dcn-export pytorch for exact standard ONNX GridSample export. "
            "The torchvision mode can be used for TorchScript with matching torch/torchvision."
        )
    model.eval()
    for module in deformable:
        module.set_export_mode(dcn_mode)
    fuse_repconv(model)
    return len(deformable)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained best.pt or last.pt checkpoint.")
    parser.add_argument("--format", choices=["onnx", "torchscript", "engine"], default="onnx")
    parser.add_argument("--dcn-export", choices=["pytorch", "torchvision", "conv"], default="pytorch",
                        help="pytorch: exact GridSample; torchvision: TorchScript operator; conv: approximation.")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--simplify", action="store_true", help="Requires explicitly installed onnxslim.")
    parser.add_argument("--workspace", type=float, default=None, help="TensorRT workspace in GiB.")
    parser.add_argument("--output-metadata", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ensure_conda()
    trt_version: tuple[int, ...] | None = None
    if args.format == "engine":
        try:
            import tensorrt
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT is absent from the selected Conda environment. Install a "
                "TensorRT build compatible with this machine's existing CUDA/runtime; "
                "this exporter never selects or reinstalls a CUDA toolkit."
            ) from exc
        if args.device == "cpu":
            raise ValueError("TensorRT requires a CUDA device; pass --device 0.")
        trt_version = tuple(int(value) for value in re.findall(r"\d+", tensorrt.__version__)[:2])
        LOGGER.info("Using installed TensorRT %s; engine construction must validate operator support.", tensorrt.__version__)
    if args.format in {"onnx", "engine"}:
        try:
            import onnx  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("ONNX export requires onnx in the active Conda environment.") from exc
    model = load_model(args.model)
    count = configure_export(model.model, args.dcn_export, args.format, args.opset)
    if count and trt_version is not None and args.dcn_export == "pytorch" and trt_version < (8, 6):
        raise RuntimeError("Exact GridSample TensorRT export is enabled only for TensorRT >= 8.6.")
    export_args: dict[str, Any] = {
        "format": args.format,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "dynamic": args.dynamic,
        "half": args.half,
        "simplify": args.simplify,
        "opset": args.opset,
        "nms": False,  # Raw anchor-free detections; apply normal YOLO NMS at the consumer.
    }
    if args.workspace is not None:
        export_args["workspace"] = args.workspace
    artifact = model.export(**export_args)
    output = resolve_path(args.output_metadata) if args.output_metadata else Path(f"{artifact}.dg.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "checkpoint": str(Path(args.model).resolve()),
        "artifact": str(artifact),
        "format": args.format,
        "dcn_mode": args.dcn_export,
        "dcn_count": count,
        "dcn_approximate": count > 0 and args.dcn_export == "conv",
        "repconv_fused": True,
        "opset": args.opset,
        "postprocess": "YOLO anchor-free output; external NMS required",
        "precision": "fp16" if args.half else "fp32",
    }
    output.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Exported %s; deployment metadata: %s", artifact, output)


if __name__ == "__main__":
    main()
