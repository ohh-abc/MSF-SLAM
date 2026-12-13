"""CPU regression: only custom DCNv3 backend warmup receives initialized input."""
from __future__ import annotations

import unittest
import warnings
from unittest.mock import Mock, patch

import torch
from torch import nn
from ultralytics.nn.autobackend import AutoBackend

from models.dcnv3 import DCNv3
from models.yolo11n_dg import register_modules


class _SpecializedDCNv3(DCNv3):
    """A subclass must receive the same initialized artificial input."""


def _backend(model: nn.Module | str, *, jit: bool = False, fp16: bool = False,
             triton: bool = True) -> AutoBackend:
    backend = AutoBackend.__new__(AutoBackend)
    nn.Module.__init__(backend)
    backend.model = model
    for name in ("pt", "onnx", "engine", "saved_model", "pb", "nn_module"):
        setattr(backend, name, name == "nn_module")
    backend.jit, backend.fp16, backend.triton = jit, fp16, triton
    backend.device = torch.device("cpu")
    backend.forward = Mock()
    return backend


class InitializedWarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        register_modules()

    def _exercise(self, backend: AutoBackend, *, expect_initialized: bool) -> None:
        original_empty, original_rand = torch.empty, torch.rand

        def poison_empty(*args, **kwargs):
            # Test-only poison makes uninitialized behavior deterministic without
            # sending invalid values to a real model or any native DCN sampler.
            return original_empty(*args, **kwargs).fill_(float("nan"))

        shape = (2, 4, 7, 9)
        with patch.object(torch, "empty", side_effect=poison_empty) as allocations, \
             patch.object(torch, "rand", wraps=original_rand) as nms_boxes, \
             patch.object(torch.cuda, "is_available", side_effect=AssertionError("No CUDA call in this CPU test")):
            backend.warmup(shape)
        repeats = 2 if backend.jit else 1
        self.assertEqual(backend.forward.call_count, repeats)
        # The unchanged upstream NMS warmup still receives one random 84x16
        # box tensor per forward; the CPU implementation executes normally.
        self.assertEqual(nms_boxes.call_count, repeats)
        for call in nms_boxes.call_args_list:
            self.assertEqual(call.args, (1, 84, 16))
            self.assertEqual(call.kwargs["device"], torch.device("cpu"))
        for call in backend.forward.call_args_list:
            probe = call.args[0]
            self.assertEqual(tuple(probe.shape), shape)
            self.assertEqual(probe.dtype, torch.float16 if backend.fp16 else torch.float32)
            self.assertEqual(probe.device.type, "cpu")
            if expect_initialized:
                self.assertTrue(torch.isfinite(probe).all())
                self.assertEqual(probe.count_nonzero().item(), 0)
            else:
                self.assertTrue(torch.isnan(probe).all())
        self.assertEqual(allocations.call_count, 0 if expect_initialized else 1)

    def test_nested_custom_module_warmup_initializes_input_and_preserves_dtype(self) -> None:
        for fp16 in (False, True):
            with self.subTest(fp16=fp16):
                model = nn.Sequential(nn.Identity(), nn.Sequential(DCNv3(4, groups=2, backend="pytorch")))
                self._exercise(_backend(model, fp16=fp16), expect_initialized=True)

    def test_custom_subclass_also_uses_initialized_probe(self) -> None:
        self._exercise(_backend(_SpecializedDCNv3(4, groups=2, backend="pytorch")), expect_initialized=True)

    def test_standard_model_keeps_original_warmup_allocation(self) -> None:
        self._exercise(_backend(nn.Sequential(nn.Conv2d(4, 4, 1))), expect_initialized=False)

    def test_non_module_backend_keeps_original_warmup(self) -> None:
        self._exercise(_backend("plain_model.onnx"), expect_initialized=False)

    def test_traced_custom_module_is_identified_and_jit_repeat_is_preserved(self) -> None:
        model = nn.Sequential(DCNv3(4, groups=2, backend="pytorch")).eval()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            traced = torch.jit.trace(model, torch.zeros(1, 4, 5, 7))
        self.assertTrue(any(getattr(module, "original_name", None) == "DCNv3" for module in traced.modules()))
        self._exercise(_backend(traced, jit=True), expect_initialized=True)

    def test_cpu_warmup_skip_remains_unchanged(self) -> None:
        backend = _backend(DCNv3(4, groups=2, backend="pytorch"), triton=False)
        with patch.object(torch, "empty") as uninitialized, patch.object(torch, "zeros") as initialized:
            backend.warmup((1, 4, 5, 7))
        backend.forward.assert_not_called()
        uninitialized.assert_not_called()
        initialized.assert_not_called()


if __name__ == "__main__":
    unittest.main()
