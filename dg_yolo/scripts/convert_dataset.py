"""Convert explicit COCO/VOC/mask dataset splits to YOLO detection labels.

Video sequences must be assigned as a unit with --split-manifest. This script
never randomly partitions adjacent frames or changes the source dataset.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.data import (  # noqa: E402
    IMAGE_SUFFIXES, audit_dataset, clipped_xyxy_to_yolo, normalize_names, save_json,
)

LOGGER = logging.getLogger("dg_yolo.convert")
NAME_ALIASES = {"dining table": "table", "motorbike": "motorcycle"}


def read_mapping(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as stream:
        value = json.load(stream) if path.suffix.lower() == ".json" else yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return {str(key): item for key, item in value.items()}


def sequence_split_map(manifest: Mapping[str, Any]) -> dict[str, str]:
    """Validate {train: [sequence names], val: [...], test: [...]} without leakage."""
    result: dict[str, str] = {}
    for split, sequences in manifest.items():
        if split not in {"train", "val", "test"} or not isinstance(sequences, list):
            raise ValueError("Split manifest must be {train: [...], val: [...], test: [...]}.")
        for sequence in sequences:
            sequence = str(sequence).replace("\\", "/").strip("/")
            if sequence in result:
                raise ValueError(f"Sequence {sequence!r} assigned more than once ({result[sequence]}, {split}).")
            result[sequence] = split
    if not result:
        raise ValueError("Split manifest cannot be empty.")
    return result


def infer_sequence(relative: Path, depth: int, declared: Any = None) -> str:
    if declared is not None:
        return str(declared)
    parts = relative.parent.parts
    return "/".join(parts[:depth]) if parts else "."


def category_target(source_name: str, names: list[str], aliases: Mapping[str, Any]) -> int | None:
    mapped = aliases.get(source_name, source_name if source_name in names else NAME_ALIASES.get(source_name, source_name))
    if isinstance(mapped, int):
        if not 0 <= mapped < len(names):
            raise ValueError(f"Invalid target class ID {mapped} for {source_name}")
        return mapped
    return names.index(str(mapped)) if str(mapped) in names else None


def safe_relative(path: str | Path) -> Path:
    value = Path(path)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError(f"Image filename must stay inside image root: {path}")
    return value


class DatasetWriter:
    """Write new image/label pairs while rejecting collisions and existing-file overwrites."""

    def __init__(self, output: Path, names: list[str], *, overwrite: bool, min_size: float = 1.0) -> None:
        self.output = output.resolve()
        self.names = names
        self.overwrite = overwrite
        self.min_size = min_size
        self.counts: Counter[str] = Counter()
        self.claimed: set[tuple[str, str]] = set()
        data_yaml = self.output / "data.yaml"
        if data_yaml.exists():
            existing = read_mapping(data_yaml)
            if normalize_names(existing.get("names")) != names:
                raise ValueError(f"Existing {data_yaml} has a different class ordering.")

    def write(self, source: Path, relative: Path, split: str, boxes: list[tuple[int, tuple[float, ...]]]) -> None:
        if not source.is_file():
            raise FileNotFoundError(f"Missing source image: {source}")
        relative = safe_relative(relative)
        key = (split, relative.with_suffix(".txt").as_posix().lower())
        if key in self.claimed:
            raise ValueError(f"Two source images produce the same label: {key}")
        self.claimed.add(key)
        image_out = self.output / "images" / split / relative
        label_out = self.output / "labels" / split / relative.with_suffix(".txt")
        if (image_out.exists() or label_out.exists()) and not self.overwrite:
            LOGGER.warning("Skipping existing destination pair: %s (use --overwrite explicitly)", label_out)
            self.counts["skipped_existing"] += 1
            return
        with Image.open(source) as image:
            width, height = image.size
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"{source}: EXIF rotation must be baked into pixels and annotations before conversion.")
        lines: list[str] = []
        for category, box in boxes:
            normalized = clipped_xyxy_to_yolo(box, width, height, min_size=self.min_size)
            if normalized is None:
                self.counts["skipped_degenerate_boxes"] += 1
                continue
            lines.append(f"{category} " + " ".join(f"{value:.8f}" for value in normalized))
            self.counts[f"instances/{self.names[category]}"] += 1
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != image_out.resolve():
            shutil.copy2(source, image_out)
        label_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        self.counts[f"images/{split}"] += 1
        if not lines:
            self.counts["negative_images"] += 1

    def finish(self) -> Path:
        self.output.mkdir(parents=True, exist_ok=True)
        data = {"path": self.output.as_posix(), "names": dict(enumerate(self.names))}
        for split in ("train", "val", "test"):
            if (self.output / "images" / split).exists():
                data[split] = f"images/{split}"
        destination = self.output / "data.yaml"
        destination.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        save_json(self.output / "conversion_report.json", dict(self.counts))
        return destination


def choose_split(relative: Path, args: argparse.Namespace, declared_sequence: Any = None) -> str:
    if args.sequence_splits is None:
        return args.split
    sequence = infer_sequence(relative, args.sequence_depth, declared_sequence)
    if sequence not in args.sequence_splits:
        raise ValueError(f"Sequence {sequence!r} missing from --split-manifest; image={relative}")
    return args.sequence_splits[sequence]


def convert_coco(args: argparse.Namespace, writer: DatasetWriter) -> None:
    with args.annotations.open("r", encoding="utf-8") as stream:
        source = json.load(stream)
    categories: dict[int, int] = {}
    for category in source["categories"]:
        target = category_target(str(category["name"]), writer.names, args.aliases)
        if target is not None:
            categories[int(category["id"])] = target
        else:
            LOGGER.info("Ignoring source category outside target names: %s", category["name"])
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in source.get("annotations", []):
        grouped[int(annotation["image_id"])].append(annotation)
    video_names = {int(item["id"]): str(item.get("name", item["id"])) for item in source.get("videos", [])}
    for image in source["images"]:
        relative = safe_relative(image["file_name"])
        boxes: list[tuple[int, tuple[float, ...]]] = []
        for annotation in grouped.get(int(image["id"]), []):
            if int(annotation["category_id"]) not in categories:
                continue
            # YOLO txt has no crowd/ignore region field. Such annotations need separate ignore-aware training.
            if (annotation.get("iscrowd", 0) or annotation.get("ignore", 0)) and not args.include_crowd:
                writer.counts["skipped_crowd_or_ignore"] += 1
                continue
            x, y, width, height = [float(value) for value in annotation["bbox"]]
            boxes.append((categories[int(annotation["category_id"])], (x, y, x + width, y + height)))
        sequence = image.get("sequence", image.get("sequence_id"))
        if sequence is None and "video_id" in image:
            sequence = video_names.get(int(image["video_id"]), str(image["video_id"]))
        with Image.open(args.images / relative) as actual_image:
            actual_size = actual_image.size
        expected_size = (int(image["width"]), int(image["height"]))
        if actual_size != expected_size:
            raise ValueError(f"COCO dimensions {expected_size} disagree with image {relative}: {actual_size}")
        writer.write(args.images / relative, relative, choose_split(relative, args, sequence), boxes)
    if writer.counts["skipped_crowd_or_ignore"]:
        LOGGER.warning("Skipped crowd/ignore boxes: YOLO txt cannot encode ignore regions. Review crowded scenes manually.")


def convert_voc(args: argparse.Namespace, writer: DatasetWriter) -> None:
    for annotation in sorted(args.annotations.rglob("*.xml")):
        tree = ET.parse(annotation).getroot()
        filename = tree.findtext("filename")
        if not filename:
            raise ValueError(f"Missing VOC filename: {annotation}")
        folder = annotation.relative_to(args.annotations).parent
        candidate = folder / safe_relative(filename)
        relative = candidate if (args.images / candidate).is_file() else safe_relative(filename)
        boxes: list[tuple[int, tuple[float, ...]]] = []
        for obj in tree.findall("object"):
            target = category_target(str(obj.findtext("name")), writer.names, args.aliases)
            if target is None:
                continue
            if obj.findtext("difficult", "0") == "1" and not args.include_difficult:
                writer.counts["skipped_difficult"] += 1
                continue
            bbox = obj.find("bndbox")
            if bbox is None:
                raise ValueError(f"Missing bndbox in {annotation}")
            # VOC convention is one-based inclusive; internal xyxy is zero-based half-open.
            xmin = float(bbox.findtext("xmin", "nan")) - 1.0
            ymin = float(bbox.findtext("ymin", "nan")) - 1.0
            xmax = float(bbox.findtext("xmax", "nan"))
            ymax = float(bbox.findtext("ymax", "nan"))
            boxes.append((target, (xmin, ymin, xmax, ymax)))
        writer.write(args.images / relative, relative, choose_split(relative, args), boxes)


def masks_to_boxes(mask: np.ndarray, class_map: Mapping[int, int], *, mode: str = "semantic") -> list[tuple[int, tuple[float, ...]]]:
    """Extract each connected semantic component or each explicitly mapped instance ID.

    A single semantic mask cannot distinguish touching instances of the same class.
    For an instance-ID mask, provide one class-map entry per instance ID.
    """
    if mask.ndim != 2:
        raise ValueError("Masks must be integer HxW IDs; RGB colors require an explicit color-to-ID conversion.")
    result: list[tuple[int, tuple[float, ...]]] = []
    for pixel_id, class_id in class_map.items():
        binary = (mask == pixel_id).astype(np.uint8)
        if not binary.any():
            continue
        if mode == "instance":
            yy, xx = np.nonzero(binary)
            result.append((class_id, (float(xx.min()), float(yy.min()), float(xx.max() + 1), float(yy.max() + 1))))
        else:
            try:
                import cv2
            except ImportError as error:
                raise RuntimeError("Semantic connected components require opencv-python.") from error
            count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for index in range(1, count):
                x, y, width, height, _ = stats[index]
                result.append((class_id, (float(x), float(y), float(x + width), float(y + height))))
    return result


def convert_masks(args: argparse.Namespace, writer: DatasetWriter) -> None:
    if not args.class_map:
        raise ValueError("Mask conversion requires --class-map JSON/YAML: {mask_id: target_class_name}.")
    raw_map = read_mapping(args.class_map)
    class_map: dict[int, int] = {}
    for pixel, name in raw_map.items():
        target = category_target(str(name), writer.names, args.aliases) if not isinstance(name, int) else name
        if target is None or not 0 <= target < len(writer.names):
            raise ValueError(f"Unknown target class in mask mapping: {name}")
        class_map[int(pixel)] = target
    for image in sorted(args.images.rglob("*")):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = image.relative_to(args.images)
        mask_path = args.annotations / relative.with_suffix(args.mask_suffix)
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask for {image}: {mask_path}; unlabeled images are not negatives.")
        with Image.open(mask_path) as opened:
            mask = np.asarray(opened)
        with Image.open(image) as opened:
            expected_size = opened.size
        if mask.shape[:2] != (expected_size[1], expected_size[0]):
            raise ValueError(f"Mask/image shape mismatch: {mask_path}")
        writer.write(image, relative, choose_split(relative, args), masks_to_boxes(mask, class_map, mode=args.mask_mode))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("coco", "voc", "masks", "verify"), required=True)
    parser.add_argument("--images", type=Path, help="Source image root; sequence folders are preserved")
    parser.add_argument("--annotations", type=Path, help="COCO JSON, VOC XML directory, or mask directory")
    parser.add_argument("--output", type=Path, help="New YOLO dataset root")
    parser.add_argument("--data", type=Path, help="Existing YOLO dataset YAML for --format verify")
    parser.add_argument("--names", nargs="+", help="Exact target names and ordering; e.g. person cat dog")
    splitting = parser.add_mutually_exclusive_group()
    splitting.add_argument("--split", choices=("train", "val", "test"), help="Explicit source split; never random")
    splitting.add_argument("--split-manifest", type=Path, help="YAML/JSON {train: [seqA], val: [seqB]}")
    parser.add_argument("--sequence-depth", type=int, default=1, help="Leading directory levels used as sequence ID")
    parser.add_argument("--aliases", type=Path, help="JSON/YAML source-category -> target name or ID")
    parser.add_argument("--class-map", type=Path, help="Mask pixel ID -> target class name or ID")
    parser.add_argument("--mask-mode", choices=("semantic", "instance"), default="semantic")
    parser.add_argument("--mask-suffix", default=".png")
    parser.add_argument("--min-size", type=float, default=1.0, help="Minimum clipped box side in original pixels")
    parser.add_argument("--include-crowd", action="store_true")
    parser.add_argument("--include-difficult", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-images", action="store_true", help="Decode/verify every image during dataset audit")
    parser.add_argument("--report", type=Path, help="Audit JSON output")
    return parser


def assert_valid_audit(report: Mapping[str, Any]) -> None:
    """Unlabeled images must not silently pass as annotated negative examples."""
    problems = any(
        split["invalid_files"] or split["missing_labels"] for split in report["splits"].values()
    )
    if problems or any(report["same_path_split_overlap"].values()):
        raise ValueError("Dataset audit failed: invalid labels/images, missing labels, or cross-split path overlap.")


def main() -> None:
    from utils.common import ensure_conda, setup_logging

    ensure_conda()
    setup_logging()
    args = build_parser().parse_args()
    if args.format == "verify":
        if not args.data:
            raise ValueError("--format verify requires --data.")
        from utils.common import resolve_data_config

        report = audit_dataset(resolve_data_config(args.data), check_images=args.check_images)
        if args.report:
            save_json(args.report, report)
        LOGGER.info("Dataset audit:\n%s", json.dumps(report, indent=2, ensure_ascii=False))
        assert_valid_audit(report)
        return
    if not all((args.images, args.annotations, args.output, args.names)):
        raise ValueError("Conversion requires --images, --annotations, --output, --names.")
    if not args.split and not args.split_manifest:
        raise ValueError("Assign --split explicitly or use --split-manifest to keep sequences disjoint.")
    if args.sequence_depth < 1 or args.min_size <= 0:
        raise ValueError("--sequence-depth and --min-size must be positive.")
    args.images, args.annotations = args.images.resolve(), args.annotations.resolve()
    args.aliases = read_mapping(args.aliases) if args.aliases else {}
    args.sequence_splits = sequence_split_map(read_mapping(args.split_manifest)) if args.split_manifest else None
    writer = DatasetWriter(args.output, normalize_names(args.names), overwrite=args.overwrite, min_size=args.min_size)
    {"coco": convert_coco, "voc": convert_voc, "masks": convert_masks}[args.format](args, writer)
    data_yaml = writer.finish()
    LOGGER.info("Converted dataset: %s\n%s", data_yaml, json.dumps(dict(writer.counts), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        LOGGER.error("Conversion failed: %s", error)
        raise SystemExit(1) from error
