"""Image geometry helpers: polygons, letterbox, NMS, YOLO decode."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .config import Polygon

LETTERBOX_SIZE = 640
LETTERBOX_COLOR = (114, 114, 114)
PERSON_CLASS_ID = 0


def percent_polygon_to_px(
    polygon: Sequence[tuple[float, float]], width: int, height: int
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for x_pct, y_pct in polygon:
        x = min(max(x_pct, 0.0), 100.0) / 100.0 * width
        y = min(max(y_pct, 0.0), 100.0) / 100.0 * height
        points.append((x, y))
    return points


def mask_exclusion_polygons(
    image: Image.Image, polygons: Iterable[Polygon]
) -> Image.Image:
    """Return a copy of *image* with exclusion polygons painted solid black."""
    masked = image.copy()
    if not polygons:
        return masked
    draw = ImageDraw.Draw(masked)
    width, height = masked.size
    for polygon in polygons:
        pixels = percent_polygon_to_px(polygon, width, height)
        if len(pixels) >= 3:
            draw.polygon(pixels, fill=(0, 0, 0))
    return masked


def letterbox(
    image: Image.Image,
    size: int = LETTERBOX_SIZE,
    color: tuple[int, int, int] = LETTERBOX_COLOR,
) -> tuple[np.ndarray, float, int, int]:
    """Resize with unchanged aspect ratio and pad to *size* x *size*.

    Returns NCHW float32 tensor in [0, 1], scale, pad_x, pad_y.
    """
    width, height = image.size
    scale = min(size / height, size / width)
    new_w = int(round(width * scale))
    new_h = int(round(height * scale))
    resized = image.resize((new_w, new_h), Image.BILINEAR)

    canvas = Image.new("RGB", (size, size), color)
    pad_w = (size - new_w) / 2.0
    pad_h = (size - new_h) / 2.0
    pad_x = int(round(pad_w - 0.1))
    pad_y = int(round(pad_h - 0.1))
    canvas.paste(resized, (pad_x, pad_y))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[None, ...]
    return tensor, scale, pad_x, pad_y


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    converted = np.empty_like(boxes, dtype=np.float32)
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return converted


def unletterbox_boxes(
    boxes: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    width: int,
    height: int,
) -> np.ndarray:
    if boxes.size == 0:
        return boxes.reshape(0, 4).astype(np.float32)
    restored = boxes.astype(np.float32).copy()
    restored[:, [0, 2]] = (restored[:, [0, 2]] - pad_x) / scale
    restored[:, [1, 3]] = (restored[:, [1, 3]] - pad_y) / scale
    restored[:, [0, 2]] = np.clip(restored[:, [0, 2]], 0, width)
    restored[:, [1, 3]] = np.clip(restored[:, [1, 3]], 0, height)
    return restored


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if boxes.size == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        ious = box_iou(boxes[current], boxes[order[1:]])
        order = order[1:][ious <= iou_threshold]
    return keep


def normalize_yolo_output(output: np.ndarray) -> np.ndarray:
    """Return predictions as [num_anchors, 84] from [1, 84, 8400] or [1, 8400, 84]."""
    array = np.asarray(output)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"Unexpected YOLO output shape: {output.shape}")
    rows, cols = array.shape
    if rows < cols and rows <= 84 + 32:
        array = array.T
    elif cols < rows and cols <= 84 + 32:
        pass
    elif rows == 84:
        array = array.T
    elif cols == 84:
        pass
    else:
        raise ValueError(f"Unexpected YOLO output shape: {output.shape}")
    if array.shape[1] < 5:
        raise ValueError(f"YOLO output has too few attributes: {array.shape}")
    return array.astype(np.float32, copy=False)


def decode_person_detections(
    output: np.ndarray,
    confidence: float,
    iou_threshold: float,
    min_box_height_px: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    width: int,
    height: int,
) -> list[dict[str, float]]:
    predictions = normalize_yolo_output(output)
    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]
    if class_scores.shape[1] <= PERSON_CLASS_ID:
        return []
    person_scores = class_scores[:, PERSON_CLASS_ID]
    selected = person_scores >= confidence
    if not np.any(selected):
        return []

    boxes = xywh_to_xyxy(boxes_xywh[selected])
    scores = person_scores[selected]
    boxes = unletterbox_boxes(boxes, scale, pad_x, pad_y, width, height)

    heights = boxes[:, 3] - boxes[:, 1]
    widths = boxes[:, 2] - boxes[:, 0]
    valid = (heights >= float(min_box_height_px)) & (widths > 1.0) & (heights > 1.0)
    boxes = boxes[valid]
    scores = scores[valid]
    if boxes.size == 0:
        return []

    keep = nms(boxes, scores, iou_threshold)
    detections: list[dict[str, float]] = []
    for index in keep:
        x1, y1, x2, y2 = (float(v) for v in boxes[index])
        detections.append(
            {
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "confidence": round(float(scores[index]), 4),
            }
        )
    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return detections
