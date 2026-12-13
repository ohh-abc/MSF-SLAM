"""Original-pixel COCO evaluation, operating-point errors, and measured runtime.

Area AP uses COCO's native 32²/96² pixel ranges, not normalized box areas or
letterboxed training dimensions. Counts never invent a true-negative box set.
"""
from __future__ import annotations

import copy
import csv
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from utils.data import image_to_label_path, read_yolo_labels, xywhn_to_xyxy

LOGGER = logging.getLogger(__name__)


def build_coco_ground_truth(
    images: Sequence[Path], names: Sequence[str]
) -> tuple[dict[str, Any], dict[Path, int]]:
    """Assign deterministic image/category IDs and convert YOLO GT to COCO boxes."""
    dataset: dict[str, Any] = {
        "info": {"description": "YOLO detection validation in original image coordinates"}, "licenses": [],
        "images": [], "annotations": [], "categories": [{"id": index + 1, "name": name} for index, name in enumerate(names)],
    }
    image_ids: dict[Path, int] = {}
    for image_id, path in enumerate(images, start=1):
        path = path.resolve()
        image_ids[path] = image_id
        with Image.open(path) as image:
            width, height = image.size
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"EXIF-rotated image {path}: bake orientation into pixels and labels before evaluation.")
        dataset["images"].append({"id": image_id, "file_name": str(path), "width": width, "height": height})
        labels = read_yolo_labels(image_to_label_path(path), len(names), missing_ok=False)
        boxes = xywhn_to_xyxy(labels, width, height)
        for label, (x1, y1, x2, y2) in zip(labels, boxes):
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Degenerate GT after clipping: {path}")
            dataset["annotations"].append({
                "id": len(dataset["annotations"]) + 1, "image_id": image_id, "category_id": int(label[0]) + 1,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0,
            })
    return dataset, image_ids


def nullable_average(values: Any) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    valid = values[np.isfinite(values) & (values >= 0)]
    return float(valid.mean()) if valid.size else None


def evaluate_coco(ground_truth: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute standard COCO bbox AP. Missing GT in a class/area is JSON null."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:
        raise RuntimeError("AP_small/medium/large requires pycocotools; install project requirements in the existing conda env.") from error
    coco_gt = COCO()
    coco_gt.dataset = copy.deepcopy(ground_truth)
    coco_gt.createIndex()
    if predictions:
        coco_dt = coco_gt.loadRes(copy.deepcopy(predictions))
    else:
        # COCO.loadRes([]) indexes anns[0]; construct a genuinely empty result API instead.
        coco_dt = COCO()
        coco_dt.dataset = {
            "info": copy.deepcopy(ground_truth.get("info", {})),
            "images": copy.deepcopy(ground_truth["images"]),
            "categories": copy.deepcopy(ground_truth["categories"]), "annotations": [],
        }
        coco_dt.createIndex()
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.params.imgIds = [image["id"] for image in ground_truth["images"]]
    evaluator.params.catIds = [category["id"] for category in ground_truth["categories"]]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval["precision"]  # T x R x K x A x M
    recall = evaluator.eval["recall"]  # T x K x A x M
    stats = evaluator.stats
    metric_names = ("mAP50_95", "mAP50", "mAP75", "AP_small", "AP_medium", "AP_large", "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large")
    result: dict[str, Any] = {name: (float(value) if value >= 0 else None) for name, value in zip(metric_names, stats)}
    result["per_class"] = {}
    for index, category in enumerate(ground_truth["categories"]):
        result["per_class"][category["name"]] = {
            "AP50_95": nullable_average(precision[:, :, index, 0, -1]),
            "AP50": nullable_average(precision[0, :, index, 0, -1]),
            "AP_small": nullable_average(precision[:, :, index, 1, -1]),
            "AP_medium": nullable_average(precision[:, :, index, 2, -1]),
            "AP_large": nullable_average(precision[:, :, index, 3, -1]),
            "AR_100": nullable_average(recall[:, index, 0, -1]),
        }
    result["definition"] = {
        "coordinates": "original image pixels", "iou": "0.50:0.05:0.95", "max_detections": [1, 10, 100],
        "small_pixels_squared": [0, 32 ** 2], "medium_pixels_squared": [32 ** 2, 96 ** 2],
        "large_pixels_squared": [96 ** 2, 1e10], "undefined": "null when no eligible GT",
        "crowd_note": "YOLO txt has no crowd/ignore information; all supplied boxes are iscrowd=0.",
    }
    return result


def pairwise_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    boxes1, boxes2 = np.asarray(boxes1).reshape(-1, 4), np.asarray(boxes2).reshape(-1, 4)
    intersection = np.maximum(
        np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:]) - np.maximum(boxes1[:, None, :2], boxes2[None, :, :2]), 0
    ).prod(axis=-1)
    area1 = np.maximum(boxes1[:, 2:] - boxes1[:, :2], 0).prod(axis=-1)
    area2 = np.maximum(boxes2[:, 2:] - boxes2[:, :2], 0).prod(axis=-1)
    return intersection / np.maximum(area1[:, None] + area2[None, :] - intersection, 1e-12)


def xywh_to_xyxy(box: Sequence[float]) -> list[float]:
    x, y, width, height = box
    return [x, y, x + width, y + height]


def fixed_threshold_metrics(
    ground_truth: dict[str, Any], predictions: list[dict[str, Any]], *, conf: float = 0.25, iou: float = 0.5,
    focus_names: Sequence[str] = ("person", "box", "laptop", "chair"),
) -> dict[str, Any]:
    """Score-sorted one-to-one, same-class IoU matching at an explicit operating point."""
    if not (0 <= conf <= 1 and 0 < iou <= 1):
        raise ValueError("Invalid confidence or matching IoU threshold.")
    gt_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    pred_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for item in ground_truth["annotations"]:
        gt_groups[(item["image_id"], item["category_id"])].append(item)
    for item in predictions:
        if item["score"] >= conf:
            pred_groups[(item["image_id"], item["category_id"])].append(item)
    counts: dict[int, dict[str, int]] = {category["id"]: {"TP": 0, "FP": 0, "FN": 0, "GT": 0} for category in ground_truth["categories"]}
    for key in gt_groups.keys() | pred_groups.keys():
        gt = gt_groups[key]
        pred = sorted(pred_groups[key], key=lambda value: value["score"], reverse=True)
        gt_boxes = np.asarray([xywh_to_xyxy(item["bbox"]) for item in gt], dtype=np.float64).reshape(-1, 4)
        pred_boxes = np.asarray([xywh_to_xyxy(item["bbox"]) for item in pred], dtype=np.float64).reshape(-1, 4)
        overlaps = pairwise_iou(pred_boxes, gt_boxes)
        matched = np.zeros(len(gt), dtype=bool)
        true_positive = 0
        for row in overlaps:
            candidates = np.where((row >= iou) & ~matched)[0]
            if len(candidates):
                best = candidates[np.argmax(row[candidates])]
                matched[best] = True
                true_positive += 1
        class_counts = counts[key[1]]
        class_counts["TP"] += true_positive
        class_counts["FP"] += len(pred) - true_positive
        class_counts["FN"] += len(gt) - true_positive
        class_counts["GT"] += len(gt)

    def summarize(count: Mapping[str, int]) -> dict[str, Any]:
        tp, fp, fn = count["TP"], count["FP"], count["FN"]
        return {
            **count, "Precision": tp / (tp + fp) if tp + fp else None,
            "Recall": tp / (tp + fn) if tp + fn else None,
            "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "false_discovery_rate": fp / (tp + fp) if tp + fp else None,
            "FP_per_image": fp / len(ground_truth["images"]) if ground_truth["images"] else None,
        }

    per_class = {category["name"]: summarize(counts[category["id"]]) for category in ground_truth["categories"]}
    totals = {key: sum(value[key] for value in counts.values()) for key in ("TP", "FP", "FN", "GT")}
    return {
        "confidence": conf, "matching_iou": iou, "micro": summarize(totals), "per_class": per_class,
        "focus": {name: per_class.get(name, {"status": "not_in_dataset"}) for name in focus_names},
        "definition": "FP/(TP+FP) is false discovery rate; true-negative FPR is undefined for open-set box detection.",
    }


def profile_model(model: Any, imgsz: int = 640) -> dict[str, Any]:
    """Count parameters and approximate FLOPs at actual input size, with custom sampling costs.

    THOP counts standard module MACs. Add sampling/mixing FLOPs for deformable
    aggregation and matrix multiplication in YOLO Attention; the remaining
    activations/softmax/coordinate arithmetic are explicitly omitted.
    """
    import torch

    # Ultralytics YOLO itself is an nn.Module; DetectionModel.model is a graph
    # container that cannot execute skip/concat routing on its own.
    core = model.model if hasattr(model, "predictor") and hasattr(model, "task") else model
    result: dict[str, Any] = {
        "parameters": sum(parameter.numel() for parameter in core.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in core.parameters() if parameter.requires_grad),
        "imgsz": [imgsz, imgsz], "batch": 1,
    }
    hooks: list[Any] = []
    try:
        import thop

        network = copy.deepcopy(core).eval()
        parameter = next(network.parameters())
        sample = torch.zeros(1, 3, imgsz, imgsz, device=parameter.device, dtype=parameter.dtype)
        extra: dict[str, float] = {"deformable_sampling_flops": 0.0, "attention_matmul_flops": 0.0}
        unknown_dcn: list[str] = []

        def sampling_hook(module: Any, inputs: Any, output: Any) -> None:
            effective_backend = getattr(module, "export_mode", None) or getattr(module, "backend", "")
            if str(effective_backend) in {"conv", "static"}:
                return
            if not isinstance(output, torch.Tensor):
                unknown_dcn.append(type(module).__name__)
                return
            kernel = getattr(module, "kernel_size", getattr(module, "k", None))
            if kernel is None:
                unknown_dcn.append(type(module).__name__)
                return
            points = int(kernel) ** 2 if isinstance(kernel, int) else int(kernel[0]) * int(kernel[1])
            # Bilinear interpolation: 4 multiplies + 3 adds; modulation + sum: 2.
            extra["deformable_sampling_flops"] += float(output.numel() * points * 9)

        def attention_hook(module: Any, inputs: Any, output: Any) -> None:
            feature = inputs[0]
            if feature.ndim == 4 and all(hasattr(module, name) for name in ("num_heads", "key_dim", "head_dim")):
                batch, _, height, width = feature.shape
                tokens = height * width
                extra["attention_matmul_flops"] += float(2 * batch * module.num_heads * tokens ** 2 * (module.key_dim + module.head_dim))

        for module in network.modules():
            if type(module).__name__ == "DCNv3":
                hooks.append(module.register_forward_hook(sampling_hook))
            if type(module).__name__ == "Attention":
                hooks.append(module.register_forward_hook(attention_hook))
        with torch.inference_mode():
            macs, _ = thop.profile(network, inputs=(sample,), verbose=False)
        result.update({
            "standard_thop_gmacs": float(macs / 1e9), "standard_thop_gflops": float(2 * macs / 1e9),
            "estimated_gflops": float((2 * macs + sum(extra.values())) / 1e9),
            "custom_gflops": {key: value / 1e9 for key, value in extra.items()},
            "unsupported_sampling_modules": unknown_dcn,
            "flops_note": "Estimate: standard THOP MACs x2 + analytic bilinear/modulation/mixing + Attention matmuls. "
                          "Excludes softmax, activations, DyHead resize/mixing, coordinate arithmetic, memory traffic and framework overhead. "
                          "Use measured latency/FPS for deployment comparisons.",
        })
        if extra["deformable_sampling_flops"] or unknown_dcn:
            LOGGER.warning("Custom DCN FLOPs are an analytic estimate; standard THOP alone undercounts sampling.")
    except (ImportError, RuntimeError, ValueError, AttributeError, TypeError) as error:
        LOGGER.warning("FLOPs could not be counted: %s", error)
        result.update({"estimated_gflops": None, "flops_error": str(error)})
    finally:
        for hook in hooks:
            hook.remove()
    return result


def benchmark_model(
    model: Any, images: Sequence[Path], *, imgsz: int = 640, device: str = "0", half: bool = False,
    warmup: int = 10, runs: int = 50, conf: float = 0.25, iou: float = 0.7, max_det: int = 300,
) -> dict[str, Any]:
    """Measure synchronized batch=1 raw forward and complete in-memory prediction."""
    import cv2
    import torch
    from ultralytics.utils.torch_utils import select_device

    if runs < 1 or warmup < 0:
        raise ValueError("Benchmark runs must be >=1 and warmup >=0.")
    selected = select_device(device)
    if half and selected.type != "cuda":
        raise ValueError("FP16 benchmarking requires CUDA; use FP32 on CPU.")
    network = model.model.to(selected).eval()
    network.half() if half else network.float()
    sample = torch.zeros(1, 3, imgsz, imgsz, device=selected, dtype=torch.float16 if half else torch.float32)

    def synchronize() -> None:
        if selected.type == "cuda":
            torch.cuda.synchronize(selected)

    def summarize(milliseconds: list[float]) -> dict[str, float]:
        values = np.asarray(milliseconds, dtype=np.float64)
        mean = float(values.mean())
        return {"latency_ms_mean": mean, "latency_ms_median": float(np.median(values)), "latency_ms_p95": float(np.percentile(values, 95)), "FPS": 1000.0 / mean}

    forward_times: list[float] = []
    with torch.inference_mode():
        for _ in range(warmup):
            network(sample)
        synchronize()
        for _ in range(runs):
            synchronize()
            start = time.perf_counter()
            network(sample)
            synchronize()
            forward_times.append((time.perf_counter() - start) * 1000)
    cached_images = []
    for path in images[:min(16, len(images))]:
        loaded = cv2.imread(str(path))
        if loaded is None:
            raise OSError(f"OpenCV failed to decode benchmark image: {path}")
        cached_images.append(loaded)
    if not cached_images:
        raise ValueError("No images for pipeline benchmark.")
    options = dict(imgsz=imgsz, device=device, half=half, conf=conf, iou=iou, max_det=max_det, verbose=False, save=False, rect=False)
    # Predictor creation and AutoBackend initialization must not enter the timed region.
    model.predict(source=cached_images[0], **options)
    for index in range(warmup):
        model.predict(source=cached_images[index % len(cached_images)], **options)
    synchronize()
    pipeline_times: list[float] = []
    for index in range(runs):
        synchronize()
        start = time.perf_counter()
        model.predict(source=cached_images[index % len(cached_images)], **options)
        synchronize()
        pipeline_times.append((time.perf_counter() - start) * 1000)
    return {
        "device": str(selected), "gpu_name": torch.cuda.get_device_name(selected) if selected.type == "cuda" else None,
        "precision": "FP16" if half else "FP32", "imgsz": [imgsz, imgsz], "batch": 1,
        "warmup": warmup, "iterations": runs, "cuda_synchronized": selected.type == "cuda",
        "raw_forward": summarize(forward_times), "prediction_pipeline": summarize(pipeline_times),
        "definition": "Raw forward uses an allocated square tensor and excludes preprocessing/NMS. "
                      "Pipeline uses cached original images and includes preprocess, transfer, inference, NMS and Results construction. "
                      "Both exclude file decoding, SAM2, SLAM and rendering; output transfer to CPU is not timed.",
        "confidence": conf, "nms_iou": iou, "max_det": max_det,
    }


def write_comparison_csv(path: str | Path, reports: Mapping[str, dict[str, Any]]) -> None:
    """Write one comparable model per row, preserving missing measurements as blanks."""
    rows = []
    for label, report in reports.items():
        metrics, coco = report["ultralytics"], report.get("coco", {})
        complexity, speed = report.get("complexity", {}), report.get("benchmark", {})
        rows.append({
            "model": label, "weights": report["weights"], "images": report["images"],
            "mAP50": metrics.get("mAP50"), "mAP50_95": metrics.get("mAP50_95"),
            "Precision": metrics.get("Precision"), "Recall": metrics.get("Recall"), "F1": metrics.get("F1"),
            "AP_small": coco.get("AP_small"), "AP_medium": coco.get("AP_medium"), "AP_large": coco.get("AP_large"),
            "parameters": complexity.get("parameters"), "estimated_GFLOPs": complexity.get("estimated_gflops"),
            "raw_forward_latency_ms": speed.get("raw_forward", {}).get("latency_ms_mean"),
            "raw_forward_FPS": speed.get("raw_forward", {}).get("FPS"),
            "pipeline_latency_ms": speed.get("prediction_pipeline", {}).get("latency_ms_mean"),
            "pipeline_FPS": speed.get("prediction_pipeline", {}).get("FPS"),
        })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
