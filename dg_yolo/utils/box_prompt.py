"""Original-image pixel boxes for a separately initialized SAM2 predictor.

SAM2 is deliberately optional: this file neither imports nor trains it.
"""
from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class ImagePredictor(Protocol):
    """Subset of the SAM2ImagePredictor API used by this integration."""

    def predict(self, **kwargs: Any) -> tuple[Any, Any, Any]: ...


def boxes_to_sam2_prompts(
    boxes_xyxy: Any,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Return contiguous float32 ``[N,4]`` XYXY boxes in image pixels.

    ``image_shape`` is ``(height, width)``. Coordinates are clipped to its
    boundary when given. There is no normalization or letterbox transform:
    Ultralytics Results.boxes.xyxy already refers to the original image.
    """
    if hasattr(boxes_xyxy, "detach"):
        boxes_xyxy = boxes_xyxy.detach().cpu().numpy()
    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    if boxes.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if boxes.ndim == 1 and boxes.shape[0] == 4:
        boxes = boxes.reshape(1, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Expected [N, 4] xyxy boxes, received {boxes.shape}.")
    if not np.isfinite(boxes).all():
        raise ValueError("Box coordinates must be finite.")
    boxes = boxes.copy()
    if image_shape is not None:
        height, width = image_shape
        if height <= 0 or width <= 0:
            raise ValueError("Image height and width must be positive.")
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
    if np.any(boxes[:, 2] <= boxes[:, 0]) or np.any(boxes[:, 3] <= boxes[:, 1]):
        raise ValueError("Every box must have x2 > x1 and y2 > y1 after clipping.")
    return np.ascontiguousarray(boxes)


def result_to_prompt_record(result: Any, frame_index: int = 0) -> dict[str, Any]:
    """Serialize one Ultralytics Results instance without GPU tensors."""
    height, width = map(int, result.orig_shape)
    if result.boxes is None or len(result.boxes) == 0:
        boxes = np.empty((0, 4), dtype=np.float32)
        classes: list[int] = []
        confidences: list[float] = []
    else:
        boxes = boxes_to_sam2_prompts(result.boxes.xyxy, (height, width))
        classes = [int(value) for value in result.boxes.cls.detach().cpu().tolist()]
        confidences = result.boxes.conf.detach().cpu().tolist()
    names = result.names
    return {
        "source": str(result.path),
        "frame_index": int(frame_index),
        "image_shape": [height, width],
        "coordinate_format": "xyxy_original_pixels",
        "boxes": boxes.tolist(),
        "class_ids": classes,
        "class_names": [str(names[index]) for index in classes],
        "confidence": [float(value) for value in confidences],
        "sam2_prompts": {"boxes": boxes.tolist()},
    }


def predict_sam2_from_boxes(
    predictor: ImagePredictor,
    boxes_xyxy: Any,
    image_shape: tuple[int, int] | None = None,
    multimask_output: bool = False,
) -> list[dict[str, Any]]:
    """Predict masks per object after the caller has used ``set_image(rgb)``.

    A per-box call avoids assuming the optional SAM2 version supports batched
    boxes. The caller owns image embedding lifetime and SAM2 initialization.
    """
    prompts = boxes_to_sam2_prompts(boxes_xyxy, image_shape)
    predictions: list[dict[str, Any]] = []
    for box in prompts:
        masks, scores, logits = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box,
            multimask_output=multimask_output,
        )
        predictions.append({"box": box, "masks": masks, "scores": scores, "logits": logits})
    return predictions
