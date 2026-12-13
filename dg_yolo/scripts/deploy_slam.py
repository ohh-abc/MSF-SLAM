"""Export and numerically validate the trained Dg-YOLO for the C++ SLAM frontend.

Run in the existing Conda environment with ultralytics==8.3.231. The source
checkpoint is never modified; only a verified static FP32 ONNX is installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.common import ROOT, ensure_conda, resolve_path
from export import configure_export
from models.yolo11n_dg import load_model
from models.repconv import RepConv

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics.nn.modules.head import Detect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "models/dg_yolo.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    ensure_conda()
    checkpoint = resolve_path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if args.imgsz < 32 or args.imgsz % 32:
        raise ValueError("--imgsz must be a positive multiple of 32.")
    output = args.output.resolve()
    if output.suffix != ".onnx" or output == checkpoint:
        raise ValueError("--output must be a separate .onnx file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)

    with tempfile.TemporaryDirectory(prefix=".dg_slam_export_", dir=output.parent) as staging:
        staged_checkpoint = Path(staging) / "dg_yolo.pt"
        shutil.copyfile(checkpoint, staged_checkpoint)
        detector = load_model(staged_checkpoint)
        names = detector.model.names
        if names != {0: "person", 1: "cat", 2: "dog"}:
            raise ValueError(f"Expected Dynamic-SLAM-YOLO class IDs, found {names}.")
        for key, value in detector.model.state_dict().items():
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite checkpoint tensor: {key}")
        dcn_count = configure_export(detector.model, "pytorch", "onnx", 17)
        if not dcn_count or list(detector.model.stride.cpu().numpy()) != [4, 8, 16, 32]:
            raise ValueError("Expected the full Dg-YOLO DCNv3 and P2/P3/P4/P5 architecture.")
        artifact = Path(detector.export(format="onnx", imgsz=args.imgsz, batch=1,
                                        device="cpu", dynamic=False, half=False,
                                        simplify=False, opset=17, nms=False))
        onnx.checker.check_model(str(artifact))
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
        session = ort.InferenceSession(str(artifact), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        expected_input = [1, 3, args.imgsz, args.imgsz]
        proposals = sum((args.imgsz // stride) ** 2 for stride in (4, 8, 16, 32))
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != "tensor(float)"
                or inputs[0].shape != expected_input or outputs[0].type != "tensor(float)"
                or outputs[0].shape != [1, 7, proposals]):
            raise ValueError("ONNX does not satisfy the C++ YoloDetection tensor contract.")
        if "names" not in session.get_modelmeta().custom_metadata_map:
            raise ValueError("ONNX is missing class names metadata.")

        # Build the reference independently from the untouched training checkpoint.
        reference = load_model(checkpoint).model.float().cpu().eval()
        configure_export(reference, "pytorch", "onnx", 17)
        reference.fuse(verbose=False)
        for module in reference.modules():
            if isinstance(module, Detect):
                module.export, module.format, module.dynamic = True, "onnx", False
        if not all(module.deploy for module in reference.modules() if isinstance(module, RepConv)):
            raise ValueError("RepConv fusion is incomplete.")
        comparisons = []
        for label, sample in (("zeros", torch.zeros(*expected_input)),
                              ("random", torch.rand(*expected_input))):
            with torch.inference_mode():
                expected = reference(sample).numpy()
            actual = session.run(None, {inputs[0].name: sample.numpy()})[0]
            if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                raise ValueError(f"Nonfinite {label} inference output.")
            np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=2e-4)
            comparisons.append({"input": label, "max_absolute_error": float(np.abs(actual - expected).max())})
        report = {
            "status": "passed", "checkpoint": str(checkpoint.relative_to(ROOT.parent))
            if checkpoint.is_relative_to(ROOT.parent) else str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "onnx_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "input_shape": expected_input, "output_shape": outputs[0].shape,
            "names": names, "dcn_count": dcn_count, "dcn_mode": "pytorch",
            "dcn_approximate": False, "repconv_fused": True, "opset": 17,
            "precision": "fp32", "nms": False, "strides": [4, 8, 16, 32],
            "torch": torch.__version__, "onnx": onnx.__version__,
            "onnxruntime": ort.__version__, "provider": "CPUExecutionProvider",
            "tolerance": {"absolute": 3e-4, "relative": 2e-4}, "comparisons": comparisons,
        }
        metadata = Path(staging) / "dg_yolo.onnx.dg.json"
        metadata.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(artifact, output)
        os.replace(metadata, Path(f"{output}.dg.json"))
        print(f"Installed verified Dg-YOLO: {output}")


if __name__ == "__main__":
    main()
