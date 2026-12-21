from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from app.geometry import (
    decode_person_detections,
    letterbox,
    mask_exclusion_polygons,
    nms,
    normalize_yolo_output,
    percent_polygon_to_px,
    unletterbox_boxes,
    xywh_to_xyxy,
)


def test_percent_polygon_to_px() -> None:
    pixels = percent_polygon_to_px([(0, 0), (100, 0), (50, 50)], 720, 576)
    assert pixels[0] == (0.0, 0.0)
    assert pixels[1] == (720.0, 0.0)
    assert pixels[2] == (360.0, 288.0)


def test_mask_paints_polygon_black_and_keeps_outside() -> None:
    image = Image.new("RGB", (100, 100), (10, 20, 30))
    masked = mask_exclusion_polygons(image, [[(0, 0), (50, 0), (50, 50), (0, 50)]])
    assert masked.getpixel((10, 10)) == (0, 0, 0)
    assert masked.getpixel((80, 80)) == (10, 20, 30)
    assert image.getpixel((10, 10)) == (10, 20, 30)


def test_letterbox_720x576_shape_and_padding() -> None:
    image = Image.new("RGB", (720, 576), (10, 20, 30))
    tensor, scale, pad_x, pad_y = letterbox(image)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert abs(scale - (640 / 720)) < 1e-6
    assert pad_x == 0
    assert pad_y == 64
    # Top padding row should be the gray letterbox color, not the image color.
    pad_pixel = tensor[0, :, 0, 320]
    expected = np.array([114, 114, 114], dtype=np.float32) / 255.0
    np.testing.assert_allclose(pad_pixel, expected, atol=1e-6)


def test_unletterbox_roundtrip() -> None:
    boxes = np.array([[100.0, 120.0, 200.0, 300.0]], dtype=np.float32)
    restored = unletterbox_boxes(boxes, scale=640 / 720, pad_x=0, pad_y=64, width=720, height=576)
    assert restored[0, 0] == pytest.approx(100.0 / (640 / 720))
    assert restored[0, 1] == pytest.approx((120.0 - 64) / (640 / 720))


def test_xywh_to_xyxy() -> None:
    boxes = np.array([[50.0, 40.0, 20.0, 10.0]], dtype=np.float32)
    converted = xywh_to_xyxy(boxes)
    np.testing.assert_allclose(converted[0], [40.0, 35.0, 60.0, 45.0])


def test_normalize_yolo_output_both_layouts() -> None:
    raw = np.zeros((1, 84, 8400), dtype=np.float32)
    raw[0, 0, 0] = 12.0
    normalized = normalize_yolo_output(raw)
    assert normalized.shape == (8400, 84)
    assert normalized[0, 0] == 12.0

    transposed = np.transpose(raw, (0, 2, 1))
    normalized_t = normalize_yolo_output(transposed)
    assert normalized_t.shape == (8400, 84)
    assert normalized_t[0, 0] == 12.0


def test_nms_suppresses_overlap() -> None:
    boxes = np.array(
        [
            [0, 0, 10, 10],
            [1, 1, 11, 11],
            [50, 50, 60, 60],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, iou_threshold=0.45)
    assert keep == [0, 2]


def test_decode_filters_confidence_and_min_height() -> None:
    output = np.zeros((1, 84, 8400), dtype=np.float32)
    # Strong person, tall enough after identity letterbox (scale=1, no pad).
    output[0, 0, 0] = 50  # cx
    output[0, 1, 0] = 50  # cy
    output[0, 2, 0] = 20  # w
    output[0, 3, 0] = 40  # h
    output[0, 4, 0] = 0.9  # person
    # Weak person
    output[0, 0, 1] = 80
    output[0, 1, 1] = 80
    output[0, 2, 1] = 20
    output[0, 3, 1] = 40
    output[0, 4, 1] = 0.1
    # Strong but too short
    output[0, 0, 2] = 120
    output[0, 1, 2] = 20
    output[0, 2, 2] = 30
    output[0, 3, 2] = 8
    output[0, 4, 2] = 0.95

    detections = decode_person_detections(
        output=output,
        confidence=0.35,
        iou_threshold=0.45,
        min_box_height_px=20,
        scale=1.0,
        pad_x=0,
        pad_y=0,
        width=200,
        height=200,
    )
    assert len(detections) == 1
    assert detections[0]["confidence"] == 0.9
    assert detections[0]["y2"] - detections[0]["y1"] >= 20
