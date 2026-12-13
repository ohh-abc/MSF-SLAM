"""Validate DG-YOLO or the YOLO11n baseline with original-pixel area AP."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np

from scripts.auto_label import build_class_map
from utils.data import load_data_yaml, normalize_names, resolve_images, save_json
from utils.evaluation import (
    benchmark_model, build_coco_ground_truth, evaluate_coco, fixed_threshold_metrics,
    profile_model, write_comparison_csv,
)

LOGGER = logging.getLogger("dg_yolo.val")


def collecting_validator(
    names: list[str], image_ids: dict[Path, int], predictions: list[dict[str, Any]], seen: set[Path],
    dataset_names: list[str] | None = None,
) -> type:
    """Extend pinned Ultralytics validation, remapping teacher IDs by exact names.

    A COCO model uses cat=15/dog=16; Dynamic-SLAM-YOLO uses cat=1/dog=2.
    Matching these raw IDs would silently report incorrect baseline metrics.
    """
    import torch
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import ConfusionMatrix

    class ClassMappedDetectionValidator(DetectionValidator):
        def preprocess(self, batch: dict[str, Any]) -> dict[str, Any]:
            batch = super().preprocess(batch)
            if dataset_names is None or dataset_names == names:
                return batch
            mapping, _ = build_class_map(dataset_names, names)
            target_ids = torch.full_like(batch["cls"], -1)
            for source, target in mapping.items():
                target_ids[batch["cls"] == source] = target
            keep = target_ids.flatten() >= 0
            for key in ("cls", "bboxes", "batch_idx"):
                batch[key] = batch[key][keep]
            batch["cls"] = target_ids[keep]
            return batch

        def init_metrics(self, model: Any) -> None:
            self.source_names = normalize_names(model.names)
            self.source_to_target, missing = build_class_map(model.names, names)
            if not self.source_to_target:
                raise ValueError("Model and dataset have no matching class names; use a trained checkpoint with explicit names.")
            if missing:
                LOGGER.warning("Model has no predictor for dataset classes: %s; those GT boxes become false negatives.", missing)
            super().init_metrics(model)
            # The native NMS infers nc from the raw detection tensor for task=detect;
            # only evaluated class IDs and metric/plot names change here.
            self.names = dict(enumerate(names))
            self.nc = len(names)
            self.metrics.names = self.names
            self.class_map = list(range(1, len(names) + 1))
            self.is_coco = self.is_lvis = False
            self.confusion_matrix = ConfusionMatrix(names=self.names, save_matches=self.args.plots and self.args.visualize)

        def postprocess(self, preds: Any) -> list[dict[str, Any]]:
            processed = super().postprocess(preds)
            remapped: list[dict[str, Any]] = []
            for item in processed:
                if not isinstance(item, dict) or "cls" not in item:
                    raise RuntimeError("Validator postprocess API changed. Use the pinned Ultralytics 8.3.231 version.")
                target_ids = torch.full_like(item["cls"], -1)
                for source, target in self.source_to_target.items():
                    target_ids[item["cls"] == source] = target
                keep = target_ids >= 0
                filtered = {key: value[keep] for key, value in item.items()}
                filtered["cls"] = target_ids[keep]
                remapped.append(filtered)
            return remapped

        def update_metrics(self, preds: list[dict[str, Any]], batch: dict[str, Any]) -> None:
            for index, pred in enumerate(preds):
                prepared = self._prepare_batch(index, batch)
                path = Path(prepared["im_file"]).resolve()
                if path not in image_ids:
                    raise ValueError(f"Validator image not in evaluation GT: {path}")
                seen.add(path)
                scaled = self.scale_preds(pred, prepared)
                boxes = scaled["bboxes"].detach().cpu().numpy()
                classes = scaled["cls"].detach().cpu().numpy().astype(int)
                confidence = scaled["conf"].detach().cpu().numpy()
                for box, category, score in zip(boxes, classes, confidence):
                    x1, y1, x2, y2 = [float(value) for value in box]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    predictions.append({
                        "image_id": image_ids[path], "category_id": int(category) + 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score),
                    })
            super().update_metrics(preds, batch)

    return ClassMappedDetectionValidator


def evaluate_one(
    weights: str, label: str, args: argparse.Namespace, output: Path,
    dataset_yaml: Path, ground_truth: dict[str, Any], image_ids: dict[Path, int], images: list[Path], names: list[str],
    dataset_names: list[str] | None = None,
) -> dict[str, Any]:
    from models.yolo11n_dg import load_model

    model = load_model(weights)
    checkpoint_parameters = sum(parameter.numel() for parameter in model.model.parameters())
    predictions: list[dict[str, Any]] = []
    seen: set[Path] = set()
    validator = collecting_validator(names, image_ids, predictions, seen, dataset_names)
    LOGGER.info("Validating %s: %s", label, weights)
    metrics = model.val(
        validator=validator, data=str(dataset_yaml), split=args.split, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=args.workers, half=args.half,
        conf=args.conf, iou=args.iou, max_det=args.max_det, plots=not args.no_plots,
        project=str(output), name=label, exist_ok=True, verbose=True, save_json=False,
    )
    if seen != set(image_ids):
        raise RuntimeError(f"Validation coverage mismatch: expected {len(image_ids)}, saw {len(seen)}. No partial AP is reported.")
    directory = output / label
    # Keep numerical curves so comparisons never need to digitize a PNG.
    curve_classes = np.asarray(metrics.box.ap_class_index, dtype=int)
    curve_precision = np.asarray(metrics.box.prec_values)
    np.savez_compressed(
        directory / "pr_curve.npz", recall=np.asarray(metrics.box.px),
        precision=curve_precision, class_ids=curve_classes,
        class_names=np.asarray([names[int(index)] for index in curve_classes]),
        ap50=np.asarray(metrics.box.ap50),
    )
    if len(curve_classes):
        np.savetxt(
            directory / "pr_curve.csv",
            np.column_stack((metrics.box.px, curve_precision.T, curve_precision.mean(axis=0))),
            delimiter=",", comments="", encoding="utf-8-sig",
            header=",".join(["recall", *[names[int(index)] for index in curve_classes], "macro_precision"]),
        )
    save_json(directory / "coco_predictions.json", predictions)
    standard = {
        "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
        "Precision": float(metrics.box.mp), "Recall": float(metrics.box.mr),
        "F1": float(np.asarray(metrics.box.f1).mean()) if len(metrics.box.f1) else 0.0,
        "definition": "Ultralytics AP and macro P/R/F1 at its best mean-F1 confidence operating point, IoU=0.5. "
                      "The explicit fixed confidence counts are reported separately.",
        "per_class": {},
    }
    for index, category in enumerate(metrics.box.ap_class_index):
        standard["per_class"][names[int(category)]] = {
            "Precision": float(metrics.box.p[index]), "Recall": float(metrics.box.r[index]),
            "F1": float(metrics.box.f1[index]), "mAP50": float(metrics.box.ap50[index]),
            "mAP50_95": float(metrics.box.ap[index]),
        }
    report: dict[str, Any] = {
        "weights": weights, "data": str(dataset_yaml), "split": args.split, "images": len(images),
        "target_names": names, "model_names": normalize_names(model.names),
        "class_mapping": "source names -> target IDs (table aliases dining table)",
        "validation_confidence_floor": args.conf, "nms_iou": args.iou, "max_det": args.max_det,
        "ultralytics": standard,
        "fixed_threshold": fixed_threshold_metrics(ground_truth, predictions, conf=args.fixed_conf, iou=args.match_iou, focus_names=args.focus_classes),
    }
    if args.skip_coco:
        report["coco"] = {"status": "explicitly_skipped", "AP_small": None, "AP_medium": None, "AP_large": None}
    else:
        report["coco"] = evaluate_coco(ground_truth, predictions)
    if args.skip_profile:
        report["complexity"] = {"status": "explicitly_skipped"}
    else:
        report["complexity"] = profile_model(model, args.imgsz)
        report["complexity"]["deployed_parameters"] = report["complexity"]["parameters"]
        report["complexity"]["parameters"] = checkpoint_parameters
        report["complexity"]["parameter_note"] = "parameters is the checkpoint count; deployed_parameters is measured after validation fusion."
    if not args.skip_benchmark:
        report["benchmark"] = benchmark_model(
            model, images, imgsz=args.imgsz, device=args.device, half=args.half,
            warmup=args.warmup, runs=args.benchmark_runs, conf=args.fixed_conf, iou=args.iou, max_det=args.max_det,
        )
    save_json(directory / "metrics.json", report)
    write_comparison_csv(directory / "metrics.csv", {label: report})
    LOGGER.info("%s results: %s", label, directory / "metrics.json")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Trained best.pt/last.pt; model YAML evaluates random weights")
    parser.add_argument("--baseline-weights", help="Optional separately fine-tuned YOLO11n baseline checkpoint")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--conf", type=float, default=0.001, help="AP confidence floor; use a low floor for PR/AP")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--fixed-conf", type=float, default=0.25, help="Confidence for operational TP/FP/FN")
    parser.add_argument("--match-iou", type=float, default=0.5, help="IoU for operational one-to-one matching")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--focus-classes", nargs="+", default=["person", "box", "laptop", "chair"])
    parser.add_argument("--class-names", nargs="+", help="Evaluate only these dataset classes, retaining all images and negatives")
    parser.add_argument("--project", default="runs/dynamic_yolo/eval")
    parser.add_argument("--name", default="comparison")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--skip-coco", action="store_true", help="Explicitly skip area AP if pycocotools is unavailable")
    parser.add_argument("--skip-profile", action="store_true", help="Skip FLOP profiling to save memory")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--benchmark-runs", type=int, default=50)
    return parser


def main() -> None:
    from utils.common import ensure_conda, resolve_data_config, resolve_path, setup_logging

    ensure_conda()
    from ultralytics.utils.files import increment_path
    args = build_parser().parse_args()
    if not (0 <= args.conf <= args.fixed_conf <= 1 and 0 < args.iou <= 1 and 0 < args.match_iou <= 1):
        raise ValueError("Thresholds must be valid and --conf must not exceed --fixed-conf.")
    if args.imgsz < 32 or args.imgsz % 32 or args.batch < 1 or args.max_det < 1:
        raise ValueError("imgsz must be a positive multiple of 32, batch/max-det must be positive.")
    output = increment_path(resolve_path(args.project) / args.name, exist_ok=args.exist_ok, mkdir=True)
    setup_logging(output / "evaluation.log")
    data = resolve_data_config(args.data)
    spec = load_data_yaml(data)
    images = resolve_images(spec, args.split)
    ground_truth, image_ids = build_coco_ground_truth(images, spec.names)
    names = list(spec.names)
    if args.class_names:
        if len(set(args.class_names)) != len(args.class_names) or set(args.class_names) - set(names):
            raise ValueError("--class-names must be unique names present in the dataset")
        names = args.class_names
        mapping = {spec.names.index(name) + 1: index + 1 for index, name in enumerate(names)}
        ground_truth["annotations"] = [item for item in ground_truth["annotations"] if item["category_id"] in mapping]
        for item in ground_truth["annotations"]:
            item["category_id"] = mapping[item["category_id"]]
        ground_truth["categories"] = [{"id": index + 1, "name": name} for index, name in enumerate(names)]
    save_json(output / "coco_ground_truth.json", ground_truth)
    reports = {"dg": evaluate_one(args.weights, "dg", args, output, data, ground_truth, image_ids, images, names, list(spec.names))}
    if args.baseline_weights:
        reports["baseline"] = evaluate_one(args.baseline_weights, "baseline", args, output, data, ground_truth, image_ids, images, names, list(spec.names))
        reports["dg"]["comparison_note"] = "Use the same data splits, fine-tuning schedule, seed and evaluation thresholds for architecture ablations."
        plot_pr_comparison(output, reports)
    save_json(output / "comparison.json", reports)
    write_comparison_csv(output / "comparison.csv", reports)
    LOGGER.info("Evaluation and comparisons saved to %s", output)


def plot_pr_comparison(output: Path, reports: dict[str, Any]) -> None:
    """Plot mean and class-wise PR@0.5 from this evaluation's numerical curves."""
    import matplotlib.pyplot as plt

    names = reports["dg"]["target_names"]
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(4 * (len(names) + 1), 3.8), squeeze=False)
    main_fig, main_ax = plt.subplots(figsize=(6.4, 5.2))
    for label, color in (("baseline", "#2878B5"), ("dg", "#D95319")):
        with np.load(output / label / "pr_curve.npz", allow_pickle=False) as curve:
            for index, name in enumerate(["All classes", *names]):
                if index == 0:
                    # Missing-GT classes cannot define a macro PR comparison.
                    if len(curve["class_ids"]) != len(names):
                        raise ValueError("Every target class needs validation GT for the macro PR comparison.")
                    precision = curve["precision"].mean(axis=0)
                    ap = reports[label]["ultralytics"]["mAP50"]
                else:
                    matches = np.flatnonzero(curve["class_ids"] == index - 1)
                    if not len(matches):
                        continue
                    precision = curve["precision"][matches[0]]
                    ap = curve["ap50"][matches[0]]
                display = "Improved YOLO11n"
                if label == "baseline":
                    display = "YOLO11n"
                    if reports[label]["model_names"] != names:
                        display += " (pretrained reference)"
                axes[0, index].plot(curve["recall"], precision, color=color, lw=1.8,
                                    label=f"{display} ({ap:.3f})")
                if index == 0:
                    main_ax.plot(curve["recall"], precision, color=color, lw=2,
                                 label=f"{display} (mAP@0.5={ap:.3f})")
    for ax, name in zip(axes[0], ["All classes", *names]):
        ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Recall", ylabel="Precision", title=name)
        ax.grid(alpha=0.2)
        ax.legend(loc="lower left", fontsize=7, title="AP@0.5", title_fontsize=8)
    fig.tight_layout()
    for extension in ("png", "svg"):
        fig.savefig(output / f"PR_per_class.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    main_ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Recall", ylabel="Precision",
                title="Precision-Recall comparison (IoU=0.5)")
    main_ax.grid(alpha=0.2)
    main_ax.legend(loc="lower left", fontsize=8)
    main_fig.tight_layout()
    for extension in ("png", "pdf", "svg"):
        main_fig.savefig(output / f"PR_comparison.{extension}", dpi=300, bbox_inches="tight")
    plt.close(main_fig)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        LOGGER.error("Evaluation failed: %s", error)
        raise SystemExit(1) from error
