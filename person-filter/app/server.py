"""HTTP API for the Person Filter add-on."""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image, UnidentifiedImageError

from .config import Options, allowed_root, load_options, model_path
from .debug import save_debug_image
from .detector import Detector

LOGGER = logging.getLogger("person_filter")
CHANNEL_RE = re.compile(r"(?:^|_)((?:CH)\d+)(?:_|\.|$)", re.IGNORECASE)
MAX_BODY_BYTES = 64 * 1024
JPEG_SUFFIXES = {".jpg", ".jpeg"}


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def extract_channel(filename: str) -> str | None:
    match = CHANNEL_RE.search(Path(filename).name)
    if not match:
        return None
    return match.group(1).upper()


def resolve_snapshot_path(raw_path: str, root: Path) -> Path:
    if not raw_path or not isinstance(raw_path, str):
        raise ApiError(400, "path is required")
    if "\x00" in raw_path:
        raise ApiError(400, "path is invalid")

    root_resolved = root.resolve()
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = root_resolved / candidate

    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise ApiError(400, f"path cannot be resolved: {exc}") from exc

    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ApiError(403, "path is outside the allowed directory") from exc

    if not resolved.exists():
        raise ApiError(404, "file not found")
    if not resolved.is_file():
        raise ApiError(400, "path is not a file")
    if resolved.suffix.lower() not in JPEG_SUFFIXES:
        raise ApiError(400, "only JPEG snapshots are supported")
    return resolved


class PersonFilterService:
    def __init__(
        self,
        options: Options,
        detector: Detector,
        root: Path | None = None,
    ) -> None:
        self.options = options
        self.detector = detector
        self.root = Path(root) if root is not None else allowed_root()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": bool(self.detector.model_loaded),
            "channels": sorted(self.options.exclude_zones),
        }

    def check(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_path = payload.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ApiError(400, "path is required")

        snapshot = resolve_snapshot_path(raw_path.strip(), self.root)
        channel = payload.get("channel")
        if channel is None or channel == "":
            channel = extract_channel(snapshot.name) or ""
        elif isinstance(channel, str):
            channel = channel.strip().upper()
        else:
            raise ApiError(400, "channel must be a string")

        polygons = self.options.exclude_zones.get(channel, [])

        try:
            with Image.open(snapshot) as image:
                image.load()
                rgb = image.convert("RGB")
        except UnidentifiedImageError as exc:
            raise ApiError(400, "file is not a valid image") from exc
        except OSError as exc:
            raise ApiError(400, f"cannot read image: {exc}") from exc

        boxes, inference_ms = self.detector.detect(rgb, polygons)
        count = len(boxes)
        max_confidence = max((box["confidence"] for box in boxes), default=0.0)
        debug_path = None
        if self.options.debug_save:
            debug_path = save_debug_image(
                image=rgb,
                polygons=polygons,
                boxes=boxes,
                debug_dir=self.options.debug_dir,
                keep_last=self.options.debug_keep_last,
                channel=channel,
                source_name=snapshot.name,
            )

        result = {
            "person": count > 0,
            "count": count,
            "max_confidence": round(float(max_confidence), 4),
            "channel": channel,
            "inference_ms": inference_ms,
            "boxes": boxes,
            "debug_path": debug_path,
        }
        LOGGER.info(
            "channel=%s file=%s person=%s count=%s max_conf=%.2f inference_ms=%s",
            channel or "-",
            snapshot.name,
            result["person"],
            count,
            result["max_confidence"],
            inference_ms,
        )
        return result


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def make_handler(service: PersonFilterService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = _json_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/health":
                self._send(200, service.health())
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path != "/check":
                self._send(404, {"error": "not found"})
                return
            try:
                length_header = self.headers.get("Content-Length", "0")
                try:
                    length = int(length_header)
                except ValueError as exc:
                    raise ApiError(400, "invalid Content-Length") from exc
                if length <= 0:
                    raise ApiError(400, "JSON body is required")
                if length > MAX_BODY_BYTES:
                    raise ApiError(400, "JSON body is too large")
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ApiError(400, "invalid JSON") from exc
                if not isinstance(payload, dict):
                    raise ApiError(400, "JSON body must be an object")
                result = service.check(payload)
                self._send(200, result)
            except ApiError as exc:
                self._send(exc.status, {"error": exc.message})
            except Exception:
                LOGGER.exception("Unhandled error in /check")
                self._send(500, {"error": "internal error"})

        def do_PUT(self) -> None:  # noqa: N802
            self._send(405, {"error": "method not allowed"})

        def do_DELETE(self) -> None:  # noqa: N802
            self._send(405, {"error": "method not allowed"})

    return Handler


def serve(host: str = "0.0.0.0", port: int | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    options = load_options()
    detector = Detector(model_path(), options)
    service = PersonFilterService(options, detector, allowed_root())
    listen_port = int(port if port is not None else os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, listen_port), make_handler(service))

    def _shutdown(signum: int, _frame: Any) -> None:
        LOGGER.info("Received signal %s, shutting down", signum)
        server.shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    LOGGER.info("Person Filter listening on %s:%s", host, listen_port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main() -> None:
    serve()


if __name__ == "__main__":
    main()
