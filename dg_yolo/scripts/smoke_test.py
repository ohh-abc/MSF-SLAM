"""Prepare a tiny COPY of real Dynamic-SLAM-YOLO images for an integration run.

This is a functionality check, not an accuracy benchmark or training split.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.common import ROOT, ensure_conda, load_yaml, resolve_data_config, resolve_path
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--train-images", type=int, default=8)
    parser.add_argument("--val-images", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", default="runs/smoke_dataset", help="Directory for the small dataset COPY")
    args = parser.parse_args()
    ensure_conda()
    config = load_yaml(resolve_data_config(args.data))
    source = Path(config["path"])
    dest = resolve_path(args.output)
    for split, count in (("train", args.train_images), ("val", args.val_images)):
        if count < 1:
            raise ValueError("Sample counts must be positive")
        images = sorted((source / config[split]).glob("*.jpg"))[:count]
        if len(images) < count:
            raise RuntimeError(f"Not enough images in {split}")
        (dest / "images" / split).mkdir(parents=True, exist_ok=True)
        (dest / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image in images:
            shutil.copy2(image, dest / "images" / split / image.name)
            label = source / "labels" / split / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(label)
            shutil.copy2(label, dest / "labels" / split / label.name)
    config["path"] = dest.as_posix()
    config["train"], config["val"] = "images/train", "images/val"
    data_path = dest / "data.yaml"
    data_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(data_path)
    if not args.prepare_only:
        command = [sys.executable, str(ROOT / "train.py"), "--data", str(data_path),
                   "--epochs", "1", "--batch", "2", "--accumulate", "1", "--imgsz", "128",
                   "--workers", "0", "--name", "smoke_full", "--set", "warmup_epochs=0",
                   "--set", "close_mosaic=0", "--set", "exist_ok=true"]
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
