"""Dataset paths, strict YOLO detection labels, and read-only dataset auditing."""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

LOGGER = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def normalize_names(value: Sequence[str] | Mapping[Any, str]) -> list[str]:
    """Require contiguous zero-based class IDs; never guess or reorder class labels."""
    if isinstance(value, Mapping):
        indexed = {int(key): str(name) for key, name in value.items()}
        if sorted(indexed) != list(range(len(indexed))):
            raise ValueError("Class IDs in names must be contiguous and start at 0.")
        names = [indexed[index] for index in range(len(indexed))]
    elif isinstance(value, (list, tuple)):
        names = [str(name) for name in value]
    else:
        raise ValueError("Dataset YAML must explicitly define names as a list or integer-keyed mapping.")
    if not names or any(not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError("Class names must be nonempty and unique.")
    return names


@dataclass(frozen=True)
class DatasetSpec:
    yaml_path: Path
    root: Path
    names: tuple[str, ...]
    splits: dict[str, str | list[str]]

    @property
    def nc(self) -> int:
        return len(self.names)


def load_data_yaml(path: str | Path) -> DatasetSpec:
    yaml_path = Path(path).expanduser().resolve()
    with yaml_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid dataset YAML: {yaml_path}")
    root = Path(str(raw.get("path", "."))).expanduser()
    if not root.is_absolute():
        root = yaml_path.parent / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset root does not exist: {root}. Set path to the local dataset directory; "
            "copied Linux paths are not portable to Windows."
        )
    names = tuple(normalize_names(raw.get("names")))
    if "nc" in raw and int(raw["nc"]) != len(names):
        raise ValueError("Dataset nc disagrees with the explicit names mapping.")
    splits = {key: raw[key] for key in ("train", "val", "test") if key in raw and raw[key] is not None}
    return DatasetSpec(yaml_path, root, names, splits)


def resolve_images(spec: DatasetSpec, split: str = "val") -> list[Path]:
    """Resolve directories or image-list files with deterministic ordering."""
    if split not in spec.splits:
        raise ValueError(f"Dataset YAML does not define split {split!r}.")
    entries = spec.splits[split]
    entries = entries if isinstance(entries, list) else [entries]
    images: list[Path] = []
    for entry in entries:
        path = Path(str(entry)).expanduser()
        if not path.is_absolute():
            path = spec.root / path
        if path.is_dir():
            images.extend(file.resolve() for file in path.rglob("*") if file.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line:
                    continue
                image_path = Path(line)
                if not image_path.is_absolute():
                    # Ultralytics interprets './' relative to the list file, other paths relative to cwd.
                    # Prefer list-file relative paths; support dataset-root-relative manifests as well.
                    local = path.parent / image_path
                    image_path = local if local.exists() else spec.root / image_path
                images.append(image_path.resolve())
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path.resolve())
        else:
            raise FileNotFoundError(f"Invalid dataset split entry: {path}")
    images = sorted(set(images), key=lambda item: item.as_posix())
    if not images:
        raise ValueError(f"No images found for {split}: {spec.yaml_path}")
    for path in images:
        if not path.is_file():
            raise FileNotFoundError(f"Missing listed image: {path}")
    return images


def image_to_label_path(image_path: str | Path) -> Path:
    """Mirror the last /images/ component as /labels/, as YOLO does."""
    path = Path(image_path)
    parts = list(path.parts)
    indices = [index for index, part in enumerate(parts) if part.lower() == "images"]
    if not indices:
        raise ValueError(f"Image path must contain an images directory: {path}")
    parts[indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_yolo_labels(path: str | Path, nc: int, *, missing_ok: bool = True) -> np.ndarray:
    """Return (N, 5) class/cx/cy/w/h labels; fail on segmentation or malformed labels."""
    path = Path(path)
    if not path.exists():
        if missing_ok:
            return np.empty((0, 5), dtype=np.float64)
        raise FileNotFoundError(f"Missing detection label: {path}")
    labels: list[list[float]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            fields = [float(value) for value in line.split()]
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: non-numeric label") from error
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 detection fields, got {len(fields)}")
        category, cx, cy, width, height = fields
        if not all(math.isfinite(value) for value in fields):
            raise ValueError(f"{path}:{line_number}: non-finite label")
        if category != int(category) or not 0 <= category < nc:
            raise ValueError(f"{path}:{line_number}: class {category} outside [0, {nc - 1}]")
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{path}:{line_number}: normalized box outside valid range")
        labels.append(fields)
    return np.asarray(labels, dtype=np.float64).reshape(-1, 5)


def xywhn_to_xyxy(labels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert normalized centers to clipped, original-image pixel xyxy boxes."""
    coordinates = np.asarray(labels, dtype=np.float64).reshape(-1, 5)[:, 1:]
    result = np.empty((len(coordinates), 4), dtype=np.float64)
    result[:, 0] = (coordinates[:, 0] - coordinates[:, 2] / 2) * width
    result[:, 1] = (coordinates[:, 1] - coordinates[:, 3] / 2) * height
    result[:, 2] = (coordinates[:, 0] + coordinates[:, 2] / 2) * width
    result[:, 3] = (coordinates[:, 1] + coordinates[:, 3] / 2) * height
    result[:, [0, 2]] = np.clip(result[:, [0, 2]], 0, width)
    result[:, [1, 3]] = np.clip(result[:, [1, 3]], 0, height)
    return result


def clipped_xyxy_to_yolo(
    box: Iterable[float], width: int, height: int, *, min_size: float = 1.0
) -> tuple[float, float, float, float] | None:
    """Clip a half-open xyxy box and return normalized cx, cy, w, h."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    coords = [float(value) for value in box]
    if len(coords) != 4 or not all(math.isfinite(value) for value in coords):
        raise ValueError(f"Invalid xyxy box: {coords}")
    x1, y1, x2, y2 = coords
    x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
    y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)


def audit_dataset(path: str | Path, *, check_images: bool = False) -> dict[str, Any]:
    """Read labels without changing the dataset; report negative/missing labels separately."""
    spec = load_data_yaml(path)
    report: dict[str, Any] = {"yaml": str(spec.yaml_path), "path": str(spec.root), "names": list(spec.names), "splits": {}}
    split_paths: dict[str, set[Path]] = {}
    for split in spec.splits:
        images = resolve_images(spec, split)
        split_paths[split] = set(images)
        counts: Counter[int] = Counter()
        missing: list[str] = []
        errors: list[str] = []
        negative = 0
        duplicate_rows = 0
        for image in images:
            try:
                label = image_to_label_path(image)
                if not label.exists():
                    missing.append(str(label))
                labels = read_yolo_labels(label, spec.nc)
                if len(labels) == 0 and label.exists():
                    negative += 1
                counts.update(int(value) for value in labels[:, 0])
                duplicate_rows += len(labels) - len(np.unique(labels, axis=0))
                if check_images:
                    from PIL import Image

                    with Image.open(image) as opened:
                        opened.verify()
            except (ValueError, OSError) as error:
                errors.append(str(error))
        report["splits"][split] = {
            "images": len(images), "instances": {name: counts[index] for index, name in enumerate(spec.names)},
            "empty_negative_labels": negative, "missing_labels": len(missing),
            "missing_label_examples": missing[:10], "invalid_files": len(errors), "error_examples": errors[:20],
            "duplicate_label_rows": duplicate_rows,
        }
    overlaps: dict[str, int] = {}
    split_names = list(split_paths)
    for index, first in enumerate(split_names):
        for second in split_names[index + 1:]:
            overlaps[f"{first}/{second}"] = len(split_paths[first] & split_paths[second])
    report["same_path_split_overlap"] = overlaps
    report["leakage_note"] = "Path overlap is checked; temporal/content leakage requires sequence manifests or hashes."
    return report


def save_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
