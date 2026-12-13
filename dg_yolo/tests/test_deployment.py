"""Deployment correctness: box coordinates, empty prompts, and exact export."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from utils.box_prompt import boxes_to_sam2_prompts, predict_sam2_from_boxes, result_to_prompt_record


def test_pixel_boxes_are_not_normalized() -> None:
    source = torch.tensor([[-5.0, 10.0, 650.0, 450.0]])
    actual = boxes_to_sam2_prompts(source, (480, 640))
    np.testing.assert_array_equal(actual, [[0.0, 10.0, 640.0, 450.0]])
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    assert source[0, 0].item() == -5.0


@pytest.mark.parametrize("source", [[], np.empty((0, 4)), torch.empty((0, 4))])
def test_empty_boxes(source: Any) -> None:
    assert boxes_to_sam2_prompts(source).shape == (0, 4)


@pytest.mark.parametrize("source", [[[10, 20, 5, 30]], [[0, 0, np.inf, 40]], [[1, 2, 3]]])
def test_invalid_boxes_raise(source: Any) -> None:
    with pytest.raises(ValueError):
        boxes_to_sam2_prompts(source)


def test_no_detections_record_and_sam2_loop() -> None:
    result = SimpleNamespace(orig_shape=(480, 640), boxes=None, names={0: "person"}, path="frame.png")
    record = result_to_prompt_record(result, 7)
    assert record["boxes"] == [] and record["class_ids"] == []
    assert record["frame_index"] == 7
    assert record["coordinate_format"] == "xyxy_original_pixels"
    class Predictor:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def predict(self, **kwargs: Any) -> tuple[Any, Any, Any]:
            self.calls.append(kwargs)
            return np.ones((1, 3, 4)), np.array([0.9]), np.zeros((1, 256, 256))

    predictor = Predictor()
    assert predict_sam2_from_boxes(predictor, []) == []
    assert predictor.calls == []
    output = predict_sam2_from_boxes(predictor, [[1, 2, 3, 4], [2, 3, 4, 5]])
    assert len(output) == len(predictor.calls) == 2
    np.testing.assert_array_equal(predictor.calls[0]["box"], [1, 2, 3, 4])
    assert predictor.calls[0]["multimask_output"] is False


def test_export_fusion_preserves_nonzero_deformable_sampling() -> None:
    from export import configure_export
    from models.dcnv3 import DCNv3
    from models.repconv import RepConv

    torch.manual_seed(13)
    dcn = DCNv3(8, groups=2, backend="pytorch")
    with torch.no_grad():
        dcn.offset.bias.uniform_(-0.4, 0.4)
        dcn.mask.bias.uniform_(-1.0, 1.0)
    model = nn.Sequential(RepConv(8, 8), dcn).eval()
    sample = torch.randn(1, 8, 9, 11)
    before = model(sample).detach()
    assert configure_export(model, "pytorch", "onnx", 17) == 1
    torch.testing.assert_close(model(sample), before, rtol=2e-5, atol=2e-5)
    assert model[0].deploy and dcn.export_mode == "pytorch"
    with pytest.raises(ValueError, match="opset"):
        configure_export(model, "pytorch", "onnx", 12)
    with pytest.raises(ValueError, match="torchvision"):
        configure_export(model, "torchvision", "onnx", 17)


def test_exact_dcn_onnx_runs_with_learned_offsets(tmp_path: Any) -> None:
    """Compare an exported nonzero-offset model against ORT, not a trivial sampler."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from models.dcnv3 import DCNv3

    torch.manual_seed(5)
    module = DCNv3(8, groups=2, backend="pytorch").eval().set_export_mode("pytorch")
    with torch.no_grad():
        module.offset.weight.normal_(0.0, 0.04)
        module.offset.bias.uniform_(-0.2, 0.2)
        module.mask.weight.normal_(0.0, 0.1)
    sample = torch.randn(1, 8, 7, 9)
    path = tmp_path / "learned_dcn.onnx"
    with torch.no_grad():
        torch.onnx.export(module, sample, str(path), input_names=["features"], output_names=["out"], opset_version=17)
        expected = module(sample).numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"features": sample.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
