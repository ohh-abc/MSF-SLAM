"""Common entrypoint helpers. Paths are resolved relative to the project."""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
# Disable dependency auto-install before importing Ultralytics. Preserve CUDA stack.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
(ROOT / ".ultralytics").mkdir(parents=True, exist_ok=True)


def resolve_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    if value.is_absolute():
        return value
    if value.exists():
        return value.resolve()
    return (ROOT / value).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    target = resolve_path(path)
    with target.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping: {target}")
    return data


def ensure_conda() -> None:
    """Accept activated Conda or conda run; reject an unrelated Python install."""
    if not (Path(sys.prefix) / "conda-meta").is_dir():
        raise RuntimeError("Use the existing Conda environment: conda run -n yolov11 python ...")
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10+ is required; use the existing yolov11 Conda environment.")


def setup_logging(logfile: str | Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if logfile:
        target = resolve_path(logfile)
        target.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(target, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers, force=True)


def resolve_data_config(path: str | Path) -> Path:
    """Materialize an absolute-path dataset config without editing the dataset."""
    source = resolve_path(path)
    data = load_yaml(source)
    declared = Path(str(data.get("path", "."))).expanduser()
    if declared.is_absolute():
        dataset_root = declared
    else:
        dataset_root = (source.parent / declared).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}. Fix path in {source}.")
    names = data.get("names")
    if not isinstance(names, (dict, list)) or not names:
        raise ValueError("data.yaml must explicitly contain nonempty names.")
    if isinstance(names, dict) and sorted(int(k) for k in names) != list(range(len(names))):
        raise ValueError("Class IDs must be contiguous starting at zero.")
    if data.get("nc", len(names)) != len(names):
        raise ValueError("nc must equal the number of class names.")
    data["path"] = dataset_root.as_posix()
    data["nc"] = len(names)
    # Ultralytics can execute a YAML download block. This project expects local data.
    data.pop("download", None)
    out = ROOT / ".cache" / "data" / f"{source.stem}-{abs_hash(source)}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def abs_hash(path: Path) -> str:
    import hashlib
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:10]


def write_json(path: str | Path, data: Any) -> None:
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
