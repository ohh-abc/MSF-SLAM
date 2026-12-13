"""Run the detection frontend and write original-pixel SAM2 prompts as JSONL."""
from __future__ import annotations

import argparse
import json
import logging
import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from models.yolo11n_dg import load_model
from utils.box_prompt import result_to_prompt_record
from utils.common import ensure_conda, resolve_path

LOGGER = logging.getLogger("dg_yolo.predict")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="runs/dynamic_yolo/yolo11n_dg/weights/best.pt")
    parser.add_argument("--source", required=True, help="Image, directory, video, stream URL, or camera index.")
    parser.add_argument("--output", default="runs/predict/prompts.jsonl")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="0")
    parser.add_argument("--classes", type=int, nargs="+", help="Class IDs to keep; all classes by default.")
    parser.add_argument("--vid-stride", type=int, default=1)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--save", action="store_true", help="Save annotated images/videos using Ultralytics.")
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="dynamic")
    parser.add_argument("--half", action="store_true", help="Use FP16 on a supported CUDA backend.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ensure_conda()
    model = load_model(args.model)
    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source: str | int = int(args.source) if args.source.isdigit() else args.source
    # Streaming prevents accumulating video frames or webcam results in RAM.
    results = model.predict(
        source=source,
        stream=True,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        classes=args.classes,
        vid_stride=args.vid_stride,
        max_det=args.max_det,
        save=args.save,
        project=args.project,
        name=args.name,
        half=args.half,
        verbose=False,
    )
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        try:
            for frame_index, result in enumerate(results):
                record = result_to_prompt_record(result, frame_index)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                count += 1
        except KeyboardInterrupt:
            LOGGER.info("Prediction interrupted; %d completed frames remain saved.", count)
        finally:
            if hasattr(results, "close"):
                results.close()
    LOGGER.info("Saved %d frame records with pixel-coordinate boxes to %s", count, output)


if __name__ == "__main__":
    main()
