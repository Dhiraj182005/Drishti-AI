"""Object detection skill (the fast path): YOLO wrapped behind a small, stable interface.

The rest of the app only sees `Detection` objects with *normalized* box coordinates (0-1),
so swapping YOLO for another model later doesn't affect anything else.
"""

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    # Normalized box: 0..1 relative to image width/height
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


class ObjectDetector:
    """Loads a YOLO model once and runs it on BGR numpy images."""

    def __init__(self, model_path: str, confidence: float = 0.35, device: str | None = None):
        from ultralytics import YOLO  # imported here so the app can start without models in tests

        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.device = device  # None = let Ultralytics pick (GPU if available)
        self.class_names: dict[int, str] = self.model.names
        self._lock = threading.Lock()

        # Warm-up run: the first inference is always slow, so do it at startup, not on a user's request.
        self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False, device=self.device)
        logger.info("Loaded %s in %.1fs", model_path, time.perf_counter() - start)

    def detect(self, image: np.ndarray) -> list[Detection]:
        h, w = image.shape[:2]
        # One model instance is shared by all connections; Ultralytics models aren't thread-safe.
        with self._lock:
            result = self.model.predict(image, conf=self.confidence, verbose=False, device=self.device)[0]

        detections = []
        for box, conf, cls in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
        ):
            x1, y1, x2, y2 = box
            detections.append(
                Detection(
                    label=self.class_names[int(cls)],
                    confidence=round(conf, 3),
                    x1=x1 / w,
                    y1=y1 / h,
                    x2=x2 / w,
                    y2=y2 / h,
                )
            )
        return detections
