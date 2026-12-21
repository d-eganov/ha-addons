from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.config import Options
from app.detector import Detector
from app.geometry import mask_exclusion_polygons


def test_model_loads_and_detects_person(model_file: Path, bus_image: Path) -> None:
    options = Options(confidence=0.35, min_box_height_px=20)
    detector = Detector(model_file, options)
    assert detector.model_loaded
    image = Image.open(bus_image).convert("RGB")
    boxes, inference_ms = detector.detect(image, polygons=[])
    assert inference_ms >= 0
    assert len(boxes) >= 1
    assert boxes[0]["confidence"] >= 0.35
    assert boxes[0]["y2"] > boxes[0]["y1"]


def test_full_frame_exclusion_hides_person(model_file: Path, bus_720: Path) -> None:
    options = Options(confidence=0.35, min_box_height_px=20)
    detector = Detector(model_file, options)
    image = Image.open(bus_720).convert("RGB")
    visible, _ = detector.detect(image, polygons=[])
    assert len(visible) >= 1

    covered, _ = detector.detect(
        image, polygons=[[(0, 0), (100, 0), (100, 100), (0, 100)]]
    )
    assert covered == []


def test_mask_blacks_out_person_region(bus_image: Path) -> None:
    image = Image.open(bus_image).convert("RGB")
    masked = mask_exclusion_polygons(
        image, [[(0, 0), (100, 0), (100, 100), (0, 100)]]
    )
    assert masked.getpixel((10, 10)) == (0, 0, 0)
    assert masked.getpixel((image.size[0] // 2, image.size[1] // 2)) == (0, 0, 0)
