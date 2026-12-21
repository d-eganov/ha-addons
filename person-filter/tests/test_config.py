from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import ConfigError, load_options, parse_exclude_zones


def test_parse_valid_exclude_zones() -> None:
    raw = json.dumps(
        {
            "ch1": [[[0, 0], [100, 0], [100, 15], [0, 15]]],
            "CH2": [[[0, 85], [100, 85], [50, 100]]],
        }
    )
    zones, error = parse_exclude_zones(raw)
    assert error is None
    assert set(zones) == {"CH1", "CH2"}
    assert zones["CH1"][0][0] == (0.0, 0.0)
    assert len(zones["CH2"][0]) == 3


def test_parse_invalid_json() -> None:
    zones, error = parse_exclude_zones("{not json")
    assert zones == {}
    assert error is not None
    assert "not valid JSON" in error


@pytest.mark.parametrize(
    "raw, fragment",
    [
        ("[]", "JSON object"),
        ('{"CH1": "nope"}', "polygons must be a list"),
        ('{"CH1": [[[0, 0], [1, 1]]]}', "at least 3 points"),
        ('{"CH1": [[[0, 0], [1, 1], [2]]]}', "[x_pct, y_pct]"),
        ('{"CH1": [[[0, 0], [1, 1], [101, 0]]]}', "outside 0..100"),
        ('{"CH1": [[[0, 0], [1, 1], ["a", 2]]]}', "must be numbers"),
        ('{"": [[[0, 0], [1, 0], [0, 1]]]}', "invalid channel key"),
    ],
)
def test_parse_invalid_structure(raw: str, fragment: str) -> None:
    zones, error = parse_exclude_zones(raw)
    assert zones == {}
    assert error is not None
    assert fragment in error


def test_load_options_from_file(options_file: Path) -> None:
    options = load_options(options_file)
    assert options.confidence == 0.35
    assert options.iou_threshold == 0.45
    assert options.min_box_height_px == 20
    assert options.debug_save is True
    assert options.debug_keep_last == 3
    assert "CH1" in options.exclude_zones
    assert options.exclude_zones_error is None


def test_load_options_logs_invalid_zones(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "options.json"
    path.write_text(
        json.dumps({"exclude_zones_json": "{broken", "confidence": 0.4}),
        encoding="utf-8",
    )
    with caplog.at_level("ERROR"):
        options = load_options(path)
    assert options.confidence == 0.4
    assert options.exclude_zones == {}
    assert options.exclude_zones_error is not None
    assert "Invalid exclude_zones_json" in caplog.text


def test_load_options_missing_file_uses_defaults(tmp_path: Path) -> None:
    options = load_options(tmp_path / "missing.json")
    assert options.confidence == 0.35
    assert options.exclude_zones_json == "{}"
    assert options.exclude_zones == {}
    assert options.exclude_zones_error is None


def test_load_options_rejects_non_object(tmp_path: Path) -> None:
    path = tmp_path / "options.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_options(path)
