from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from download_model import ensure_model  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CACHE = Path(__file__).resolve().parent / ".cache"


@pytest.fixture(scope="session")
def model_file() -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    return ensure_model(CACHE / "yolov8n.onnx")


@pytest.fixture
def bus_image() -> Path:
    return FIXTURES / "bus.jpg"


@pytest.fixture
def bus_720() -> Path:
    return FIXTURES / "bus_720x576.jpeg"


@pytest.fixture
def options_file(tmp_path: Path) -> Path:
    payload = {
        "confidence": 0.35,
        "iou_threshold": 0.45,
        "min_box_height_px": 20,
        "debug_save": True,
        "debug_dir": str(tmp_path / "debug"),
        "debug_keep_last": 3,
        "exclude_zones_json": json.dumps(
            {
                "CH1": [[[0, 0], [100, 0], [100, 15], [0, 15]]],
                "CH2": [[[0, 85], [100, 85], [100, 100], [0, 100]]],
            }
        ),
    }
    path = tmp_path / "options.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path
