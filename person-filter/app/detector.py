"""YOLOv8n ONNX person detector with serialized CPU inference."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import Options, Polygon
from .geometry import decode_person_detections, letterbox, mask_exclusion_polygons

LOGGER = logging.getLogger("person_filter")


class Detector:
    def __init__(self, model_file: Path | str, options: Options) -> None:
        self.options = options
        self.model_file = Path(model_file)
        if not self.model_file.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_file}")

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 2
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_file),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self._lock = threading.Lock()
        LOGGER.info("Loaded ONNX model %s", self.model_file)

    @property
    def model_loaded(self) -> bool:
        return self.session is not None

    def detect(
        self, image: Image.Image, polygons: list[Polygon]
    ) -> tuple[list[dict[str, float]], int]:
        rgb = image.convert("RGB")
        masked = mask_exclusion_polygons(rgb, polygons)
        tensor, scale, pad_x, pad_y = letterbox(masked)
        width, height = rgb.size

        started = time.perf_counter()
        with self._lock:
            outputs = self.session.run(None, {self.input_name: tensor})
        inference_ms = int(round((time.perf_counter() - started) * 1000.0))

        detections = decode_person_detections(
            output=np.asarray(outputs[0]),
            confidence=self.options.confidence,
            iou_threshold=self.options.iou_threshold,
            min_box_height_px=self.options.min_box_height_px,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            width=width,
            height=height,
        )
        return detections, inference_ms
