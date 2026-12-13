"""End-to-end parser, ablation, loss, pretrained transfer and checkpoint checks."""
from __future__ import annotations

import copy
import logging
import tempfile
import unittest
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER as ULTRALYTICS_LOGGER
from ultralytics.utils.tal import TaskAlignedAssigner

from models.dcnv3 import DCNv3
from models.dyhead import DyDetect
from models.repconv import RepConv
from models.yolo11n_dg import ABLATIONS, build_model, load_model, transfer_pretrained

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "yolo11n-dg.yaml"
WEIGHTS = ROOT / "yolo11n.pt"


def synthetic_batch() -> dict[str, torch.Tensor]:
    return {
        "img": torch.rand(2, 3, 64, 64),
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.float32),
        "cls": torch.tensor([[0], [1], [2]], dtype=torch.float32),
        "bboxes": torch.tensor([[0.4, 0.4, 0.25, 0.3], [0.75, 0.7, 0.1, 0.2],
                                 [0.5, 0.5, 0.45, 0.45]], dtype=torch.float32),
    }


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.old_log_level = ULTRALYTICS_LOGGER.level
        ULTRALYTICS_LOGGER.setLevel(logging.ERROR)
        (ROOT / "reports").mkdir(parents=True, exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(prefix="dg_integration_", dir=ROOT / "reports")
        cls.work = Path(cls.directory.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.directory.cleanup()
        ULTRALYTICS_LOGGER.setLevel(cls.old_log_level)

    def make_model(self, ablation: str = "full"):
        return build_model(CONFIG, ablation=ablation, nc=3, backend="pytorch",
                           output=self.work / f"yolo11n-{ablation}.yaml")

    def test_all_six_ablations_build_and_use_original_training_contract(self) -> None:
        for ablation, flags in ABLATIONS.items():
            with self.subTest(ablation=ablation):
                wrapper = self.make_model(ablation)
                model = wrapper.model
                expected_stride = [4, 8, 16, 32] if flags["p2"] else [8, 16, 32]
                self.assertEqual(model.stride.tolist(), expected_stride)
                head = model.model[-1]
                self.assertEqual(head.nc, 3)
                self.assertEqual(head.reg_max, 16)
                self.assertEqual(head.no, 67)
                self.assertEqual(isinstance(head, DyDetect), flags["dyhead"])
                self.assertEqual(any(isinstance(m, RepConv) for m in model.modules()), flags["repconv"])
                # DyHead also has DCNv3 space attention independent of backbone DCN flag.
                self.assertEqual(hasattr(model.model[4], "dcn"), flags["dcnv3"])
                # DetectionTrainer normally installs this namespace before loss construction.
                model.args = get_cfg(model.args)
                criterion = model.init_criterion()
                self.assertIsInstance(criterion.assigner, TaskAlignedAssigner)
                model.train()
                batch = synthetic_batch()
                raw = model(batch["img"])
                self.assertEqual([tuple(x.shape) for x in raw],
                                 [(2, 67, 64 // s, 64 // s) for s in expected_stride])
                loss, terms = model.loss(batch, preds=raw)
                self.assertTrue(torch.isfinite(loss).all())
                self.assertTrue(torch.isfinite(terms).all())
                self.assertEqual(terms.numel(), 3)  # box, cls, DFL
                loss.sum().backward()  # Ultralytics 8.3.231 returns the three weighted losses.
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters()))
                for dcn in (m for m in model.modules() if isinstance(m, DCNv3)):
                    self.assertIsNotNone(dcn.offset.weight.grad)
                    self.assertTrue(torch.isfinite(dcn.offset.weight.grad).all())
                    self.assertGreater(dcn.offset.weight.grad.abs().sum().item(), 0)
                model.eval()
                with torch.no_grad():
                    decoded, _ = model(batch["img"])
                self.assertEqual(tuple(decoded.shape), (2, 7, sum((64 // s) ** 2 for s in expected_stride)))

    def test_baseline_state_shapes_match_upstream_yolo11n_exactly(self) -> None:
        config_path = Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "11" / "yolo11.yaml"
        official_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        official_config["scale"] = "n"
        official = DetectionModel(official_config, nc=3, verbose=False)
        baseline = self.make_model("baseline").model
        actual = {name: tuple(tensor.shape) for name, tensor in baseline.state_dict().items()}
        expected = {name: tuple(tensor.shape) for name, tensor in official.state_dict().items()}
        self.assertEqual(actual, expected)
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), sum(p.numel() for p in official.parameters()))

    @unittest.skipUnless(WEIGHTS.is_file(), "local yolo11n.pt is needed for pretrained integration")
    def test_coco_transfer_preserves_repconv_and_semantic_p3_regression(self) -> None:
        source = YOLO(str(WEIGHTS), task="detect").model.float().eval()
        target = self.make_model("full").model.eval()
        report = transfer_pretrained(target, source)
        self.assertGreater(report["matched_tensors"], 350)
        for index in (3, 5, 7):
            old_conv, rep = source.model[index], target.model[index]
            self.assertIsInstance(rep, RepConv)
            x = torch.randn(2, old_conv.conv.in_channels, 16, 16)
            with torch.no_grad():
                torch.testing.assert_close(rep(x), old_conv(x), rtol=2e-6, atol=2e-6)
            self.assertEqual(rep.conv2.bn.weight.count_nonzero().item(), 0)
        src_head, dst_head = source.model[-1], target.model[-1]
        for old_scale in range(3):
            # P2 creates a new scale 0; pretrained P3/P4/P5 move to 1/2/3.
            self.assertEqual(dst_head.cv2[old_scale + 1][0].conv.weight.shape,
                             src_head.cv2[old_scale][0].conv.weight.shape)
            torch.testing.assert_close(dst_head.cv2[old_scale + 1][0].conv.weight,
                                       src_head.cv2[old_scale][0].conv.weight, rtol=0, atol=0)

    def test_dg_baseline_to_full_transfer_uses_semantic_scale_mapping(self) -> None:
        source = self.make_model("baseline").model.eval()
        target = self.make_model("full").model.eval()
        # Distinct regression kernels reveal accidental same-index P2 mapping.
        with torch.no_grad():
            for index, branch in enumerate(source.model[-1].cv2):
                branch[0].conv.weight.fill_(0.03 * (index + 1))
        transfer_pretrained(target, source)
        for index, branch in enumerate(source.model[-1].cv2):
            torch.testing.assert_close(target.model[-1].cv2[index + 1][0].conv.weight,
                                       branch[0].conv.weight, rtol=0, atol=0)

    def test_matching_custom_architecture_transfers_every_state_tensor(self) -> None:
        source = self.make_model("full").model.eval()
        target = self.make_model("full").model.eval()
        report = transfer_pretrained(target, source)
        self.assertEqual(report["matched_tensors"], len(target.state_dict()))
        for key, tensor in source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[key], tensor, rtol=0, atol=0)

    def test_checkpoint_save_reload_preserves_outputs_and_classes(self) -> None:
        wrapper = self.make_model("full")
        wrapper.model.names = {0: "person", 1: "cat", 2: "dog"}
        wrapper.model.eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            expected, _ = wrapper.model(x)
        checkpoint = self.work / "full_roundtrip.pt"
        wrapper.save(str(checkpoint))
        restored = load_model(checkpoint)
        restored.model.eval()
        with torch.no_grad():
            actual, _ = restored.model(x)
        # Upstream YOLO.save stores FP16 parameters and reloads them as FP32.
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
        self.assertEqual(restored.model.names, {0: "person", 1: "cat", 2: "dog"})
        self.assertEqual(restored.model.stride.tolist(), [4, 8, 16, 32])

    def test_full_inference_fusion_is_equivalent_and_keeps_dcn(self) -> None:
        model = self.make_model("full").model.eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            expected, _ = model(x)
        fused = copy.deepcopy(model).fuse(verbose=False)
        self.assertTrue(all(m.deploy for m in fused.modules() if isinstance(m, RepConv)))
        self.assertEqual(sum(isinstance(m, DCNv3) for m in fused.modules()),
                         sum(isinstance(m, DCNv3) for m in model.modules()))
        with torch.no_grad():
            actual, _ = fused(x)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
