from __future__ import annotations

import json
import shutil
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

import pytest

from app.config import load_options
from app.detector import Detector
from app.server import PersonFilterService, ThreadingHTTPServer, make_handler


@pytest.fixture
def api_server(tmp_path: Path, model_file: Path, options_file: Path, bus_720: Path):
    share = tmp_path / "share"
    snapshots = share / "smtp2mqtt"
    snapshots.mkdir(parents=True)
    snapshot = snapshots / "12345_CH1_2026-12-21_140000.jpeg"
    shutil.copy(bus_720, snapshot)

    options = load_options(options_file)
    options.debug_dir = str(tmp_path / "debug")
    options.debug_keep_last = 2
    detector = Detector(model_file, options)
    service = PersonFilterService(options, detector, root=share)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield {
            "host": host,
            "port": port,
            "share": share,
            "snapshot": snapshot,
            "debug_dir": Path(options.debug_dir),
            "service": service,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(server, method: str, path: str, body: dict | None = None, raw: bytes | None = None):
    conn = HTTPConnection(server["host"], server["port"], timeout=30)
    payload = raw
    headers = {}
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=payload, headers=headers)
    response = conn.getresponse()
    data = json.loads(response.read().decode("utf-8"))
    status = response.status
    conn.close()
    return status, data


def test_health(api_server) -> None:
    status, data = _request(api_server, "GET", "/health")
    assert status == 200
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["channels"] == ["CH1", "CH2"]


def test_check_detects_person_and_writes_debug(api_server) -> None:
    status, data = _request(
        api_server,
        "POST",
        "/check",
        {"path": str(api_server["snapshot"])},
    )
    assert status == 200
    assert data["person"] is True
    assert data["count"] >= 1
    assert data["channel"] == "CH1"
    assert data["inference_ms"] >= 0
    assert data["boxes"]
    assert data["debug_path"]
    debug_path = Path(data["debug_path"])
    assert debug_path.is_file()
    assert debug_path.parent == api_server["debug_dir"]


def test_check_exclusion_polygon_covers_frame(api_server) -> None:
    api_server["service"].options.exclude_zones["CH1"] = [
        [(0, 0), (100, 0), (100, 100), (0, 100)]
    ]
    status, data = _request(
        api_server,
        "POST",
        "/check",
        {"path": str(api_server["snapshot"]), "channel": "CH1"},
    )
    assert status == 200
    assert data["person"] is False
    assert data["count"] == 0


def test_path_traversal_rejected(api_server) -> None:
    status, data = _request(
        api_server,
        "POST",
        "/check",
        {"path": str(api_server["share"] / ".." / ".." / "etc" / "passwd")},
    )
    assert status == 403
    assert "outside" in data["error"]


def test_missing_file_404(api_server) -> None:
    status, data = _request(
        api_server,
        "POST",
        "/check",
        {"path": str(api_server["share"] / "smtp2mqtt" / "missing_CH1.jpeg")},
    )
    assert status == 404


def test_invalid_json_400(api_server) -> None:
    status, data = _request(api_server, "POST", "/check", raw=b"{nope")
    assert status == 400
    assert "JSON" in data["error"]


def test_debug_pruning(api_server) -> None:
    debug_dir = api_server["debug_dir"]
    debug_dir.mkdir(parents=True, exist_ok=True)
    for index in range(4):
        status, data = _request(
            api_server,
            "POST",
            "/check",
            {"path": str(api_server["snapshot"]), "channel": "CH2"},
        )
        assert status == 200
        time.sleep(0.02)
    files = list(debug_dir.glob("*.jpg"))
    assert len(files) <= 2
