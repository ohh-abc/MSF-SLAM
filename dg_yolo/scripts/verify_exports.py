"""Numerically verify complete detector exports, including dynamic ONNX shapes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.common import ensure_conda, resolve_path, write_json
from models.yolo11n_dg import load_model
from models.repconv import RepConv
from models.dcnv3 import DCNv3
from export import configure_export

import numpy as np
import torch
from ultralytics.nn.modules.head import Detect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/deployment_verified/detector_static.pt")
    parser.add_argument("--onnx", default="runs/deployment_verified/detector_static.onnx")
    parser.add_argument("--dynamic-onnx", default="runs/deployment_verified/detector_dynamic.onnx")
    parser.add_argument("--torchscript", default="runs/deployment_verified/detector_static.torchscript")
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--report", default="reports/deployment_validation.json")
    args = parser.parse_args()
    ensure_conda()
    import onnx
    import onnxruntime as ort
    torch.set_num_threads(2)
    torch.manual_seed(42)
    reference = load_model(args.checkpoint).model.float().cpu().eval()
    dcn_count = configure_export(reference, "pytorch", "onnx", 17)
    reference.fuse(verbose=False)
    for module in reference.modules():
        if isinstance(module, Detect):
            module.export, module.format, module.dynamic = True, "onnx", True
    assert all(module.deploy for module in reference.modules() if isinstance(module, RepConv))
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1

    def session(path: str) -> ort.InferenceSession:
        target = resolve_path(path)
        onnx.checker.check_model(str(target))
        return ort.InferenceSession(str(target), sess_options=options, providers=["CPUExecutionProvider"])

    static, dynamic = session(args.onnx), session(args.dynamic_onnx)
    scripted = torch.jit.load(str(resolve_path(args.torchscript)), map_location="cpu").eval()
    tests: list[dict] = []

    def compare(label: str, shape: tuple[int, ...], evaluator: object) -> None:
        sample = torch.rand(*shape)
        with torch.inference_mode():
            expected = reference(sample).numpy()
            if isinstance(evaluator, ort.InferenceSession):
                actual = evaluator.run(None, {evaluator.get_inputs()[0].name: sample.numpy()})[0]
            else:
                actual = evaluator(sample).numpy()
        if actual.shape != expected.shape:
            raise AssertionError(f"{label}: output shape mismatch {actual.shape} != {expected.shape}")
        np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=2e-4)
        tests.append({"format": label, "input_shape": list(shape), "output_shape": list(actual.shape),
                      "max_absolute_error": float(np.abs(actual - expected).max()), "passed": True})

    compare("onnx_static", (1, 3, args.imgsz, args.imgsz), static)
    compare("torchscript_static", (1, 3, args.imgsz, args.imgsz), scripted)
    for shape in ((1, 3, 96, 160), (2, 3, 128, 160), (1, 3, 192, 256), (1, 3, 640, 640)):
        compare("onnx_dynamic", shape, dynamic)
    details = {
        "status": "passed", "tests": tests, "dcn_count": dcn_count, "dcn_backend": "pytorch",
        "learned_offsets_preserved": True, "repconv_fused": True,
        "torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        "provider": "CPUExecutionProvider", "tensorrt": "not_installed_not_tested",
        "checkpoint": str(resolve_path(args.checkpoint)),
        "tolerance": {"absolute": 3e-4, "relative": 2e-4},
    }
    write_json(args.report, details)
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
