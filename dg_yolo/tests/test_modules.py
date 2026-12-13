"""Numerical contracts for fusion, DCN fallback parity, gradients and head outputs.

Run in the existing conda environment: python -m unittest tests.test_modules -v
"""
from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from models.repconv import RepConv
from models.dcnv3 import DCNv3, DCNv3_C3k2, _official_function, _torchvision_function, dcnv3_core_pytorch, dcnv3_core_torchvision
from models.dyhead import DyDetect, DyHeadBlock


class ModuleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_repconv_eval_fusion_grouped_identity_and_stride(self) -> None:
        for c1, c2, stride, groups, dilation in [(8, 8, 1, 2, 1), (8, 16, 2, 2, 1), (8, 8, 1, 4, 2)]:
            module = RepConv(c1, c2, s=stride, g=groups, d=dilation)
            # Nontrivial running statistics and affine terms verify complete BN folding.
            with torch.no_grad():
                for layer in module.modules():
                    if isinstance(layer, nn.BatchNorm2d):
                        layer.running_mean.normal_()
                        layer.running_var.uniform_(0.2, 2.0)
                        layer.weight.uniform_(-1.0, 1.0)
                        layer.bias.normal_()
            module.eval()
            sample = torch.randn(2, c1, 13, 15)
            expected = module(sample)
            deployed = copy.deepcopy(module).switch_to_deploy()
            torch.testing.assert_close(expected, deployed(sample), rtol=2e-5, atol=2e-5)
            self.assertFalse(any(isinstance(layer, nn.BatchNorm2d) for layer in deployed.modules()))
            self.assertIs(deployed.switch_to_deploy(), deployed)

    def test_repconv_refuses_train_batch_stat_fusion(self) -> None:
        with self.assertRaises(RuntimeError):
            RepConv(8, 8).switch_to_deploy()

    def test_dcn_zero_offsets_uniform_masks_are_depthwise_average(self) -> None:
        x = torch.randn(2, 8, 9, 11, dtype=torch.float64)
        for stride, dilation in [(1, 1), (2, 1), (1, 2)]:
            out_h, out_w = (x.shape[-2] - 1) // stride + 1, (x.shape[-1] - 1) // stride + 1
            offsets = torch.zeros(2, 2, 9, 2, out_h, out_w, dtype=x.dtype)
            masks = torch.full((2, 2, 9, out_h, out_w), 1 / 9, dtype=x.dtype)
            actual = dcnv3_core_pytorch(x, offsets, masks, 3, stride, dilation, 2)
            expected = F.conv2d(x, torch.full((8, 1, 3, 3), 1 / 9, dtype=x.dtype),
                                stride=stride, padding=dilation, dilation=dilation, groups=8)
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_dcn_xy_order_and_scaled_regular_grid(self) -> None:
        # Image y*100+x exposes x/y reversals, not just translational parity.
        yy, xx = torch.meshgrid(torch.arange(11), torch.arange(13), indexing="ij")
        x = (yy * 100 + xx).reshape(1, 1, 11, 13).double()
        offsets = torch.zeros(1, 1, 9, 2, 11, 13, dtype=torch.float64)
        offsets[:, :, :, 0] = 0.25
        offsets[:, :, :, 1] = -0.5
        masks = torch.zeros(1, 1, 9, 11, 13, dtype=torch.float64)
        # x-major k=2 means dx=-1, dy=+1, not dx=+1,dy=-1.
        masks[:, :, 2] = 1
        result = dcnv3_core_pytorch(x, offsets, masks, 3, groups=1, offset_scale=0.5)
        expected = 100 * (5 + 0.5 * (1 - 0.5)) + (6 + 0.5 * (-1 + 0.25))
        self.assertAlmostEqual(result[0, 0, 5, 6].item(), expected, places=10)

    @unittest.skipIf(_torchvision_function() is None, "torchvision native ops unavailable")
    def test_torchvision_and_pytorch_match_values_and_first_gradients(self) -> None:
        for stride, dilation, offset_scale in [(1, 1, 1.0), (2, 2, 0.7), (1, 1, 1.3)]:
            out_h, out_w = (7 - 1) // stride + 1, (9 - 1) // stride + 1
            x = torch.randn(1, 4, 7, 9, dtype=torch.float64, requires_grad=True)
            offsets = (torch.randn(1, 2, 9, 2, out_h, out_w, dtype=torch.float64) * 0.2).requires_grad_()
            logits = torch.randn(1, 2, 9, out_h, out_w, dtype=torch.float64, requires_grad=True)
            masks = logits.softmax(2)
            portable = dcnv3_core_pytorch(x, offsets, masks, 3, stride, dilation, 2, offset_scale)
            native = dcnv3_core_torchvision(x, offsets, masks, 3, stride, dilation, 2, offset_scale)
            torch.testing.assert_close(portable, native, rtol=1e-10, atol=1e-10)
            weights = torch.randn_like(portable)
            pg = torch.autograd.grad((portable * weights).sum(), (x, offsets, logits), retain_graph=True)
            ng = torch.autograd.grad((native * weights).sum(), (x, offsets, logits))
            for left, right in zip(pg, ng):
                torch.testing.assert_close(left, right, rtol=1e-9, atol=1e-9)

    def test_dcn_predictors_train_and_state_dict_is_backend_independent(self) -> None:
        module = DCNv3(8, groups=2, backend="pytorch")
        sample = torch.randn(2, 8, 9, 11, requires_grad=True)
        module(sample).square().mean().backward()
        for name in ("offset", "mask", "input_proj", "output_proj"):
            gradient = getattr(module, name).weight.grad
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        restored = DCNv3(8, groups=2, backend="pytorch")
        restored.load_state_dict(module.state_dict(), strict=True)
        torch.testing.assert_close(module(sample.detach()), restored(sample.detach()))

    def test_auto_fallback_only_for_unavailable_operator(self) -> None:
        module = DCNv3(4, groups=2, backend="auto")
        x = torch.randn(1, 4, 5, 7)
        offsets = torch.zeros(1, 2, 9, 2, 5, 7)
        masks = torch.full((1, 2, 9, 5, 7), 1 / 9)
        expected = dcnv3_core_pytorch(x, offsets, masks, 3, groups=2)
        with patch("models.dcnv3._torchvision_function", return_value=None):
            actual = module._sample(x, offsets, masks)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(module._failed_backends, {"torchvision"})
        # Once absence is known, do not rediscover it on every feature level.
        with patch("models.dcnv3.dcnv3_core_torchvision") as native:
            torch.testing.assert_close(module._sample(x, offsets, masks), expected)
            native.assert_not_called()

    def test_auto_does_not_retry_cuda_context_oom_or_unexpected_errors(self) -> None:
        x = torch.randn(1, 4, 5, 7)
        offsets = torch.zeros(1, 2, 9, 2, 5, 7)
        masks = torch.full((1, 2, 9, 5, 7), 1 / 9)
        failures = [
            RuntimeError("CUDA error: unknown error"),
            RuntimeError("CUDA error: an illegal memory access was encountered"),
            RuntimeError("CUDA error: device-side assert triggered"),
            torch.cuda.OutOfMemoryError("CUDA out of memory. Simulated allocation failure."),
            RuntimeError("offset.shape[1] is not valid"),
        ]
        for failure in failures:
            with self.subTest(error=str(failure)):
                module = DCNv3(4, groups=2, backend="auto")
                with patch("models.dcnv3.dcnv3_core_torchvision", side_effect=failure), \
                     patch("models.dcnv3.dcnv3_core_pytorch") as fallback:
                    with self.assertRaises(type(failure)) as caught:
                        module._sample(x, offsets, masks)
                    self.assertIs(caught.exception, failure)
                    fallback.assert_not_called()
                self.assertEqual(module._failed_backends, set())

    def test_discovery_does_not_hide_cuda_context_failures(self) -> None:
        failure = RuntimeError("CUDA error: unknown error during extension discovery")
        # Bypass the discovery caches without modifying their process-global state.
        with patch("models.dcnv3.importlib.import_module", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                _official_function.__wrapped__()
            self.assertIs(caught.exception, failure)
        with patch("builtins.__import__", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                _torchvision_function.__wrapped__()
            self.assertIs(caught.exception, failure)

    def test_debug_nonfinite_values_stop_before_sampling(self) -> None:
        good_x = torch.randn(1, 4, 5, 7)
        good_offsets = torch.zeros(1, 2, 9, 2, 5, 7)
        good_masks = torch.full((1, 2, 9, 5, 7), 1 / 9)
        for bad_index, name in enumerate(("projected_features", "offsets", "masks")):
            with self.subTest(tensor=name):
                module = DCNv3(4, groups=2, backend="auto").set_debug_checks()
                tensors = [good_x.clone(), good_offsets.clone(), good_masks.clone()]
                tensors[bad_index].reshape(-1)[0] = float("nan")
                with patch("models.dcnv3.dcnv3_core_torchvision") as native, \
                     patch("models.dcnv3.dcnv3_core_pytorch") as fallback:
                    with self.assertRaisesRegex(FloatingPointError, f"non-finite {name}"):
                        module._sample(*tensors)
                    native.assert_not_called()
                    fallback.assert_not_called()

    def test_debug_extreme_offsets_stop_without_clipping(self) -> None:
        module = DCNv3(4, groups=2, backend="auto").set_debug_checks()
        x = torch.randn(1, 4, 5, 7)
        offsets = torch.full((1, 2, 9, 2, 5, 7), float(2**31))
        original = offsets.clone()
        masks = torch.full((1, 2, 9, 5, 7), 1 / 9)
        with patch("models.dcnv3.dcnv3_core_torchvision") as native:
            with self.assertRaisesRegex(FloatingPointError, "native-index safety range"):
                module._sample(x, offsets, masks)
            native.assert_not_called()
        torch.testing.assert_close(offsets, original)

    def test_debug_mode_is_optional_and_compatible_with_old_modules(self) -> None:
        module = DCNv3(4, groups=2, backend="pytorch").eval()
        with torch.no_grad():
            module.offset.bias.uniform_(-0.2, 0.2)
            module.mask.bias.normal_()
        sample = torch.randn(1, 4, 5, 7)
        keys = set(module.state_dict())
        with patch.dict("os.environ", {"DG_DCNV3_DEBUG": "0"}):
            self.assertFalse(module._debug_enabled())
            with patch.object(module, "_check_sampling_numbers") as diagnostics:
                expected = module(sample)
                diagnostics.assert_not_called()
            module.set_debug_checks()
            torch.testing.assert_close(module(sample), expected)
            self.assertEqual(set(module.state_dict()), keys)
            # Old torch.save(module) checkpoints have no debug_checks attribute.
            del module.debug_checks
            self.assertFalse(module._debug_enabled())
        with patch.dict("os.environ", {"DG_DCNV3_DEBUG": "1"}):
            self.assertTrue(module._debug_enabled())
            torch.testing.assert_close(module(sample), expected)

    def test_c3k2_export_split_retains_dcn_residual(self) -> None:
        module = DCNv3_C3k2(8, 16, n=1, groups=2, backend="pytorch").eval()
        x = torch.randn(2, 8, 9, 11)
        torch.testing.assert_close(module(x), module.forward_split(x))
        module.dcn.set_export_mode("conv")
        torch.testing.assert_close(module(x), module.forward_split(x))

    def test_dyhead_shapes_and_both_detection_tasks_train(self) -> None:
        block = DyHeadBlock(8, groups=2, backend="pytorch")
        features = [torch.randn(2, 8, side, side, requires_grad=True) for side in [16, 8, 4, 2]]
        outputs = block(features)
        self.assertEqual([x.shape for x in outputs], [x.shape for x in features])
        sum(x.square().mean() for x in outputs).backward()
        self.assertGreater(block.scale_attention[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(block.spatial_align.offset.weight.grad.abs().sum().item(), 0)
        self.assertGreater(block.task_attention.coefficients[-1].weight.grad.abs().sum().item(), 0)
        head = DyDetect(nc=3, ch=(8, 16, 32, 64), hidden=8, groups=2, backend="pytorch")
        inputs = [torch.randn(2, c, side, side) for c, side in zip((8, 16, 32, 64), (16, 8, 4, 2))]
        raw = head(inputs)
        self.assertEqual([tuple(x.shape) for x in raw], [(2, 67, s, s) for s in (16, 8, 4, 2)])
        sum(x.square().mean() for x in raw).backward()
        for gates in (head.regression_gates, head.classification_gates):
            self.assertGreater(gates[0].layers[-1].weight.grad.abs().sum().item(), 0)
        head.stride = torch.tensor([4.0, 8.0, 16.0, 32.0])
        head.eval()
        decoded, _ = head(inputs)
        self.assertEqual(tuple(decoded.shape), (2, 7, 16**2 + 8**2 + 4**2 + 2**2))


if __name__ == "__main__":
    unittest.main()
