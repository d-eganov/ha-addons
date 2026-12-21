"""Load and validate Person Filter add-on options."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("person_filter")

DEFAULT_OPTIONS: dict[str, Any] = {
    "confidence": 0.35,
    "iou_threshold": 0.45,
    "min_box_height_px": 20,
    "debug_save": True,
    "debug_dir": "/share/smtp2mqtt/debug",
    "debug_keep_last": 100,
    "exclude_zones_json": "{}",
}

Polygon = list[tuple[float, float]]
ChannelZones = dict[str, list[Polygon]]


class ConfigError(ValueError):
    """Raised when options.json cannot be parsed as an object."""


@dataclass
class Options:
    confidence: float = 0.35
    iou_threshold: float = 0.45
    min_box_height_px: int = 20
    debug_save: bool = True
    debug_dir: str = "/share/smtp2mqtt/debug"
    debug_keep_last: int = 100
    exclude_zones_json: str = DEFAULT_OPTIONS["exclude_zones_json"]
    exclude_zones: ChannelZones = field(default_factory=dict)
    exclude_zones_error: str | None = None


def options_path() -> Path:
    return Path(os.environ.get("OPTIONS_PATH", "/data/options.json"))


def allowed_root() -> Path:
    return Path(os.environ.get("ALLOWED_ROOT", "/share"))


def model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH", "/opt/models/yolov8n.onnx"))


def _as_float(value: Any, name: str, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Option {name} must be a number, got {value!r}") from exc


def _as_int(value: Any, name: str, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Option {name} must be an integer, got {value!r}") from exc


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def parse_exclude_zones(raw: Any) -> tuple[ChannelZones, str | None]:
    """Parse exclude_zones_json.

    Expected structure:
      { "CH1": [ [[x_pct, y_pct], ...], ... ], ... }
    Coordinates are percentages in 0..100. Invalid input returns ({}, error).
    """
    if raw is None or raw == "":
        return {}, None

    if isinstance(raw, dict):
        data = raw
    elif isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return {}, f"exclude_zones_json is not valid JSON: {exc}"
    else:
        return {}, f"exclude_zones_json must be a JSON string or object, got {type(raw).__name__}"

    if not isinstance(data, dict):
        return {}, "exclude_zones_json must be a JSON object of channel -> polygons"

    zones: ChannelZones = {}
    for channel, polygons in data.items():
        if not isinstance(channel, str) or not channel.strip():
            return {}, f"exclude_zones_json has an invalid channel key: {channel!r}"
        channel_key = channel.strip().upper()
        if not isinstance(polygons, list):
            return {}, f"Channel {channel_key}: polygons must be a list"
        parsed_polygons: list[Polygon] = []
        for index, polygon in enumerate(polygons):
            if not isinstance(polygon, list) or len(polygon) < 3:
                return {}, (
                    f"Channel {channel_key}: polygon #{index + 1} must contain at least 3 points"
                )
            points: Polygon = []
            for point_index, point in enumerate(polygon):
                if (
                    not isinstance(point, (list, tuple))
                    or len(point) != 2
                    or isinstance(point[0], bool)
                    or isinstance(point[1], bool)
                ):
                    return {}, (
                        f"Channel {channel_key}: polygon #{index + 1} point #{point_index + 1} "
                        "must be [x_pct, y_pct]"
                    )
                try:
                    x_pct = float(point[0])
                    y_pct = float(point[1])
                except (TypeError, ValueError):
                    return {}, (
                        f"Channel {channel_key}: polygon #{index + 1} point #{point_index + 1} "
                        "coordinates must be numbers"
                    )
                if not (0.0 <= x_pct <= 100.0 and 0.0 <= y_pct <= 100.0):
                    return {}, (
                        f"Channel {channel_key}: polygon #{index + 1} point #{point_index + 1} "
                        f"is outside 0..100: {[x_pct, y_pct]}"
                    )
                points.append((x_pct, y_pct))
            parsed_polygons.append(points)
        zones[channel_key] = parsed_polygons
    return zones, None


def load_options(path: Path | str | None = None) -> Options:
    path = Path(path) if path is not None else options_path()
    data: dict[str, Any] = dict(DEFAULT_OPTIONS)

    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Cannot parse options file {path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"Options file {path} must contain a JSON object")
        data.update(loaded)
    else:
        LOGGER.warning("Options file %s not found, using defaults", path)

    options = Options(
        confidence=_as_float(data.get("confidence"), "confidence", 0.35),
        iou_threshold=_as_float(data.get("iou_threshold"), "iou_threshold", 0.45),
        min_box_height_px=_as_int(data.get("min_box_height_px"), "min_box_height_px", 20),
        debug_save=_as_bool(data.get("debug_save"), True),
        debug_dir=str(data.get("debug_dir") or DEFAULT_OPTIONS["debug_dir"]),
        debug_keep_last=_as_int(data.get("debug_keep_last"), "debug_keep_last", 100),
        exclude_zones_json=str(data.get("exclude_zones_json") or ""),
    )

    zones, error = parse_exclude_zones(data.get("exclude_zones_json"))
    options.exclude_zones = zones
    options.exclude_zones_error = error
    if error:
        LOGGER.error("Invalid exclude_zones_json: %s", error)
    else:
        LOGGER.info(
            "Loaded exclusion zones for channels: %s",
            ", ".join(sorted(zones)) or "(none)",
        )
    return options
