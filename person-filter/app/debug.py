"""Debug image rendering and retention."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .config import Polygon
from .geometry import percent_polygon_to_px

LOGGER = logging.getLogger("person_filter")
DEBUG_SUFFIXES = {".jpg", ".jpeg", ".png"}


def render_debug_image(
    image: Image.Image,
    polygons: list[Polygon],
    boxes: list[dict[str, float]],
) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = base.size
    for polygon in polygons:
        pixels = percent_polygon_to_px(polygon, width, height)
        if len(pixels) >= 3:
            draw.polygon(pixels, fill=(255, 0, 0, 90), outline=(255, 0, 0, 200))
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    painter = ImageDraw.Draw(composed)
    font = ImageFont.load_default()
    for box in boxes:
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        painter.rectangle([x1, y1, x2, y2], outline=(0, 220, 0), width=2)
        label = f"{box['confidence']:.2f}"
        text_y = y1 - 12 if y1 >= 12 else y1 + 2
        painter.text((x1 + 2, text_y), label, fill=(0, 220, 0), font=font)
    return composed


def prune_debug_dir(debug_dir: Path, keep_last: int) -> None:
    if keep_last < 0:
        keep_last = 0
    if not debug_dir.is_dir():
        return
    files = [
        path
        for path in debug_dir.iterdir()
        if path.is_file() and path.suffix.lower() in DEBUG_SUFFIXES
    ]
    files.sort(key=lambda path: path.stat().st_mtime)
    extra = len(files) - keep_last
    for path in files[: max(0, extra)]:
        try:
            path.unlink()
        except OSError as exc:
            LOGGER.warning("Failed to prune debug file %s: %s", path, exc)


def save_debug_image(
    image: Image.Image,
    polygons: list[Polygon],
    boxes: list[dict[str, float]],
    debug_dir: str | Path,
    keep_last: int,
    channel: str,
    source_name: str,
) -> str | None:
    directory = Path(debug_dir)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        safe_channel = channel or "NA"
        stem = Path(source_name).stem
        dest = directory / f"{stamp}_{safe_channel}_{stem}.jpg"
        rendered = render_debug_image(image, polygons, boxes)
        rendered.save(dest, format="JPEG", quality=85)
        prune_debug_dir(directory, keep_last)
        return str(dest)
    except OSError as exc:
        LOGGER.error("Failed to save debug image: %s", exc)
        return None
