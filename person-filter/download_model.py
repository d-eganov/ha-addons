#!/usr/bin/env python3
"""Download a verified YOLOv8n ONNX model for the Person Filter add-on."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

# Immutable GitHub release asset, then Hugging Face mirror.
MODEL_SOURCES = (
    (
        "https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.1.0/yolov8n.onnx",
        "e0bd17e5cb5aeccbb0cf89c9bf8b8425c5bf36f835ccd323dc8beeb235c9ce23",
    ),
    (
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
        "65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5",
    ),
)

DEFAULT_DEST = Path("/opt/models/yolov8n.onnx")
USER_AGENT = "person-filter-addon/1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def ensure_model(dest: Path | None = None) -> Path:
    dest = Path(dest or os.environ.get("MODEL_PATH") or DEFAULT_DEST)
    expected_hashes = {sha for _, sha in MODEL_SOURCES}

    if dest.is_file() and sha256_file(dest) in expected_hashes:
        return dest

    errors: list[str] = []
    for url, expected in MODEL_SOURCES:
        try:
            print(f"Downloading YOLOv8n ONNX from {url}", flush=True)
            download(url, dest)
            actual = sha256_file(dest)
            if actual != expected:
                dest.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA256 mismatch for {url}: expected {expected}, got {actual}"
                )
            print(f"Model saved to {dest} sha256={actual}", flush=True)
            return dest
        except Exception as exc:  # noqa: BLE001 - try the next public mirror
            errors.append(f"{url}: {exc}")
            print(f"Download failed: {exc}", flush=True)

    raise RuntimeError("Unable to download a verified yolov8n.onnx:\n" + "\n".join(errors))


def main() -> int:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    ensure_model(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
