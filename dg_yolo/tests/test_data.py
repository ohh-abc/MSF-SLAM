"""Regression tests for class semantics, clipping, and sequence-safe conversion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from scripts.auto_label import build_class_map, read_target_names, write_image_manifest
from scripts.convert_dataset import DatasetWriter, assert_valid_audit, convert_coco, convert_voc, masks_to_boxes, sequence_split_map
from utils.data import audit_dataset, clipped_xyxy_to_yolo, load_data_yaml, read_yolo_labels, xywhn_to_xyxy


def test_clipping_is_in_original_pixels() -> None:
    normalized = clipped_xyxy_to_yolo((-20, -10, 120, 60), 100, 50)
    assert normalized == (0.5, 0.5, 1.0, 1.0)
    labels = np.asarray([[0, *normalized]])
    assert np.allclose(xywhn_to_xyxy(labels, 100, 50), [[0, 0, 100, 50]])
    assert clipped_xyxy_to_yolo((10, 20, 10, 30), 100, 50) is None


def test_sequence_cannot_leak_to_validation() -> None:
    with pytest.raises(ValueError, match="assigned more than once"):
        sequence_split_map({"train": ["walking_xyz"], "val": ["walking_xyz"]})
    assert sequence_split_map({"train": ["seq-a"], "val": ["seq-b"]}) == {"seq-a": "train", "seq-b": "val"}


def test_teacher_names_are_mapped_without_inventing_box() -> None:
    mapping, missing = build_class_map({0: "person", 1: "dining table", 2: "cat"}, ["cat", "table", "box", "person"])
    assert mapping == {0: 3, 1: 1, 2: 0}
    assert missing == ["box"]
    exact, absent = build_class_map({0: "dining table"}, ["dining table"])
    assert exact == {0: 0} and absent == []


def test_existing_labels_are_preserved(tmp_path: Path) -> None:
    source = tmp_path / "input.jpg"
    Image.new("RGB", (100, 50)).save(source)
    destination = tmp_path / "out"
    first = DatasetWriter(destination, ["person"], overwrite=False)
    first.write(source, Path("a.jpg"), "train", [(0, (10, 5, 30, 25))])
    first.finish()
    label = destination / "labels/train/a.txt"
    original = label.read_bytes()
    second = DatasetWriter(destination, ["person"], overwrite=False)
    second.write(source, Path("a.jpg"), "train", [])
    second.finish()
    assert label.read_bytes() == original
    assert second.counts["skipped_existing"] == 1


def test_pseudo_label_names_do_not_require_dataset_root(tmp_path: Path) -> None:
    data = tmp_path / "indoor.yaml"
    classes = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "cat", "dog", "box", "laptop", "chair", "table"]
    data.write_text(yaml.safe_dump({"path": str(tmp_path / "future_dataset"), "names": classes, "nc": 12}), encoding="utf-8")
    target_names = read_target_names(data)
    assert target_names == classes
    _, missing = build_class_map({0: "person", 1: "dining table"}, target_names)
    assert "box" in missing and "table" not in missing


def test_image_manifest_contains_paths_and_preserves_labels(tmp_path: Path) -> None:
    source = tmp_path / "frames_帧"
    source.mkdir()
    images = [source / "001.png", source / "002.png"]
    for image in images:
        Image.new("RGB", (8, 8)).save(image)
    label = tmp_path / "labels/001.txt"
    label.parent.mkdir()
    label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    original = label.read_bytes()
    manifest = write_image_manifest(images, tmp_path / "pseudo/source_images.txt")
    assert manifest.read_text().splitlines() == [str(image.resolve()) for image in images]
    assert label.read_bytes() == original


def test_missing_annotation_fails_audit(tmp_path: Path) -> None:
    image = tmp_path / "images/val/a.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(image)
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp_path), "val": "images/val", "names": ["person"]}), encoding="utf-8")
    report = audit_dataset(data)
    assert report["splits"]["val"]["missing_labels"] == 1
    with pytest.raises(ValueError, match="missing labels"):
        assert_valid_audit(report)


def test_coco_non_contiguous_ids_and_sequence_split(tmp_path: Path) -> None:
    images = tmp_path / "source"
    (images / "seq-a").mkdir(parents=True)
    (images / "seq-b").mkdir(parents=True)
    Image.new("RGB", (100, 50)).save(images / "seq-a/1.png")
    Image.new("RGB", (100, 50)).save(images / "seq-b/2.png")
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps({
        "categories": [{"id": 99, "name": "dog"}, {"id": 7, "name": "person"}],
        "images": [{"id": 10, "file_name": "seq-a/1.png", "width": 100, "height": 50},
                   {"id": 20, "file_name": "seq-b/2.png", "width": 100, "height": 50}],
        "annotations": [{"id": 1, "image_id": 10, "category_id": 99, "bbox": [-10, 0, 40, 20]}],
    }), encoding="utf-8")
    writer = DatasetWriter(tmp_path / "out", ["person", "dog"], overwrite=False)
    args = argparse.Namespace(images=images, annotations=annotations, aliases={}, include_crowd=False,
                              sequence_splits={"seq-a": "train", "seq-b": "val"}, sequence_depth=1)
    convert_coco(args, writer)
    dataset = writer.finish()
    labels = read_yolo_labels(tmp_path / "out/labels/train/seq-a/1.txt", 2)
    assert labels[0, 0] == 1
    assert np.allclose(labels[0, 1:], [0.15, 0.2, 0.3, 0.4])
    report = audit_dataset(dataset)
    assert report["splits"]["train"]["instances"] == {"person": 0, "dog": 1}
    assert report["splits"]["val"]["empty_negative_labels"] == 1


def test_pascal_voc_one_based_inclusive_coordinates(tmp_path: Path) -> None:
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    images.mkdir()
    annotations.mkdir()
    Image.new("RGB", (100, 50)).save(images / "a.png")
    (annotations / "a.xml").write_text(
        "<annotation><filename>a.png</filename><object><name>person</name><bndbox>"
        "<xmin>1</xmin><ymin>1</ymin><xmax>100</xmax><ymax>50</ymax>"
        "</bndbox></object></annotation>", encoding="utf-8",
    )
    writer = DatasetWriter(tmp_path / "out", ["person"], overwrite=False)
    args = argparse.Namespace(images=images, annotations=annotations, aliases={}, include_difficult=False,
                              split="val", sequence_splits=None)
    convert_voc(args, writer)
    assert np.allclose(read_yolo_labels(tmp_path / "out/labels/val/a.txt", 1), [[0, .5, .5, 1, 1]])


def test_semantic_components_and_instance_ids() -> None:
    pytest.importorskip("cv2")
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[1:4, 1:4] = 1
    mask[7:10, 7:10] = 1
    assert len(masks_to_boxes(mask, {1: 0}, mode="semantic")) == 2
    assert masks_to_boxes(mask, {1: 0}, mode="instance") == [(0, (1, 1, 10, 10))]


def test_invalid_class_and_copied_linux_path_fail(tmp_path: Path) -> None:
    label = tmp_path / "bad.txt"
    label.write_text("7 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        read_yolo_labels(label, 3)
    data = tmp_path / "bad.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp_path / "nonexistent"), "names": ["person"]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="local dataset"):
        load_data_yaml(data)
