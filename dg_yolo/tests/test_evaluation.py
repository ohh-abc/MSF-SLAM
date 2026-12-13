"""Evaluation tests cover empty predictions, area units, and duplicate matches."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from utils.evaluation import build_coco_ground_truth, evaluate_coco, fixed_threshold_metrics


def ground_truth() -> dict:
    return {
        "info": {}, "images": [{"id": 1, "file_name": "a.png", "height": 100, "width": 100}],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "cat"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "area": 400, "iscrowd": 0}],
    }


def test_duplicate_predictions_only_match_once() -> None:
    predictions = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "score": .9},
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "score": .8},
        {"image_id": 1, "category_id": 2, "bbox": [0, 0, 20, 20], "score": .7},
    ]
    counts = fixed_threshold_metrics(ground_truth(), predictions)
    person = counts["per_class"]["person"]
    assert (person["TP"], person["FP"], person["FN"]) == (1, 1, 0)
    assert person["Precision"] == person["false_discovery_rate"] == .5
    assert counts["per_class"]["cat"]["Recall"] is None
    assert counts["per_class"]["cat"]["FP"] == 1
    assert counts["focus"]["box"]["status"] == "not_in_dataset"


def test_no_predictions_means_false_negatives() -> None:
    person = fixed_threshold_metrics(ground_truth(), [])["per_class"]["person"]
    assert person["TP"] == person["FP"] == 0
    assert person["FN"] == 1 and person["Recall"] == 0
    assert person["Precision"] is None
    assert person["F1"] == 0


def test_area_ap_empty_results_are_zero_and_absent_areas_null() -> None:
    pytest.importorskip("pycocotools.cocoeval")
    metrics = evaluate_coco(ground_truth(), [])
    assert metrics["mAP50_95"] == metrics["AP_small"] == 0
    assert metrics["AP_medium"] is None and metrics["AP_large"] is None
    assert metrics["per_class"]["cat"]["AP50_95"] is None


def test_coco_perfect_small_box() -> None:
    pytest.importorskip("pycocotools.cocoeval")
    predictions = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "score": .9}]
    metrics = evaluate_coco(ground_truth(), predictions)
    assert metrics["AP_small"] == pytest.approx(1.0)


def test_gt_area_uses_original_image_pixels(tmp_path: Path) -> None:
    image = tmp_path / "images/val/a.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (1000, 500)).save(image)
    label = tmp_path / "labels/val/a.txt"
    label.parent.mkdir(parents=True)
    label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    gt, identifiers = build_coco_ground_truth([image], ["person"])
    assert gt["annotations"][0]["bbox"] == pytest.approx([450, 225, 100, 50])
    assert gt["annotations"][0]["area"] == pytest.approx(5000)
    assert identifiers[image.resolve()] == 1
