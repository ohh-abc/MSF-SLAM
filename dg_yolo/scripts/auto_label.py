"""Generate reviewable YOLO pseudo labels in a separate dataset root.

COCO has no 'box' class. Missing class names are reported, never assigned an
invented COCO ID. Existing labels/images are retained unless --overwrite is set.
"""
from __future__ import annotations

import argparse
import locale
import logging
import sys
from pathlib import Path
from typing import Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.convert_dataset import DatasetWriter, NAME_ALIASES  # noqa: E402
from utils.data import IMAGE_SUFFIXES, normalize_names, save_json  # noqa: E402

LOGGER = logging.getLogger("dg_yolo.auto_label")


def build_class_map(
    source_names: Mapping[int, str] | list[str], target_names: list[str]
) -> tuple[dict[int, int], list[str]]:
    """Map class names rather than IDs, allowing table <- dining table."""
    source = normalize_names(source_names)
    mapping: dict[int, int] = {}
    for source_id, name in enumerate(source):
        target = name if name in target_names else NAME_ALIASES.get(name, name)
        if target in target_names:
            mapping[source_id] = target_names.index(target)
    covered = set(mapping.values())
    missing = [name for index, name in enumerate(target_names) if index not in covered]
    return mapping, missing


def read_target_names(data: str | Path) -> list[str]:
    """Read class metadata independently of whether a future dataset root exists."""
    from utils.common import load_yaml

    raw = load_yaml(data)
    names = normalize_names(raw.get("names"))
    if "nc" in raw and int(raw["nc"]) != len(names):
        raise ValueError("Dataset nc disagrees with the explicit names mapping.")
    return names


def write_image_manifest(images: Sequence[Path], path: Path) -> Path:
    """Use the file loader to decode batches lazily, avoiding a list-backed RAM preload."""
    paths = [str(image.resolve()) for image in images]
    if any("\n" in item or "\r" in item for item in paths):
        raise ValueError("Image filenames containing line breaks cannot be written to a manifest.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Ultralytics 8.3.231 reads the manifest with Path.read_text()'s default
    # encoding. Match it on Windows, where UTF-8 is not always the locale default.
    path.write_text("\n".join(paths) + "\n", encoding=locale.getpreferredencoding(False))
    return path


def main() -> None:
    from utils.common import ensure_conda, resolve_path, setup_logging

    ensure_conda()
    from models.yolo11n_dg import load_model
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Image root; nested sequence directories are retained")
    parser.add_argument("--output", type=Path, required=True, help="New YOLO dataset root, separate from source")
    parser.add_argument("--split", required=True, choices=("train", "val", "test"), help="Explicit preassigned split")
    parser.add_argument("--data", default="configs/data.yaml", help="YAML defining target class names")
    parser.add_argument("--weights", default="yolo11n.pt", help="COCO or custom detector checkpoint")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace existing output pairs")
    args = parser.parse_args()
    if not (0 < args.conf <= 1 and 0 < args.iou <= 1):
        raise ValueError("Confidence and IoU must be in (0, 1].")
    source = resolve_path(args.source).resolve()
    output = resolve_path(args.output).resolve()
    if source == output or source in output.parents:
        raise ValueError("--output must be separate from --source and cannot be nested inside it.")
    if not source.is_dir():
        raise FileNotFoundError(f"Image source directory not found: {source}")
    images = sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No source images in {source}")
    names = read_target_names(args.data)
    model = load_model(args.weights)
    mapping, missing = build_class_map(model.names, names)
    if missing:
        LOGGER.warning("Teacher cannot pseudo-label these target classes: %s. Annotate them manually.", ", ".join(missing))
    if not mapping:
        raise ValueError("Teacher and target dataset have no matching class names.")
    LOGGER.info("Teacher -> target mapping: %s", {model.names[key]: names[value] for key, value in mapping.items()})
    writer = DatasetWriter(output, names, overwrite=args.overwrite)
    manifest = write_image_manifest(images, output / "source_images.txt")
    # Restrict classes before NMS; output boxes retain source/teacher class IDs.
    predictions = model.predict(
        source=str(manifest), stream=True, conf=args.conf, iou=args.iou,
        imgsz=args.imgsz, device=args.device, batch=args.batch, max_det=args.max_det,
        classes=list(mapping), verbose=False, save=False,
    )
    for index, result in enumerate(predictions, start=1):
        source_image = Path(result.path).resolve()
        boxes: list[tuple[int, tuple[float, ...]]] = []
        if result.boxes is not None:
            xyxy = result.boxes.xyxy.detach().cpu().numpy()
            classes = result.boxes.cls.detach().cpu().numpy().astype(int)
            for category, box in zip(classes, xyxy):
                if int(category) in mapping:
                    boxes.append((mapping[int(category)], tuple(float(value) for value in box)))
        writer.write(source_image, source_image.relative_to(source), args.split, boxes)
        if index % 100 == 0:
            LOGGER.info("Pseudo-labelled %d/%d images", index, len(images))
    destination = writer.finish()
    save_json(output / "pseudo_label_metadata.json", {
        "teacher": args.weights, "source": str(source), "image_manifest": str(manifest),
        "image_manifest_encoding": locale.getpreferredencoding(False),
        "loader": "streaming file manifest; original image decoding occurs per batch",
        "split": args.split, "confidence": args.conf,
        "nms_iou": args.iou, "mapping": {str(key): value for key, value in mapping.items()},
        "unmapped_target_classes": missing, "review_required": True,
        "warning": "Pseudo labels are incomplete teacher predictions, not ground truth. Review before training or evaluation.",
    })
    LOGGER.info("Pseudo labels written to %s. Review labels, especially teacher misses, before use.", destination)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        LOGGER.error("Pseudo-labelling failed: %s", error)
        raise SystemExit(1) from error
