"""Integration test with the REAL YOLO model on Ultralytics' sample photo (a bus with people).

Slower (~seconds) and downloads weights on first run. Skip with:  pytest -m "not slow"
"""

import pytest

from app.config import get_settings
from app.core.response_builder import describe_objects
from app.core.spatial import locate

ultralytics = pytest.importorskip("ultralytics")


@pytest.mark.slow
def test_real_model_finds_bus_and_people():
    import cv2
    from ultralytics.utils import ASSETS

    from app.skills.detection import ObjectDetector

    settings = get_settings()
    detector = ObjectDetector(settings.yolo_model, settings.detection_confidence)
    image = cv2.imread(str(ASSETS / "bus.jpg"))

    detections = detector.detect(image)
    labels = {d.label for d in detections}

    assert {"bus", "person"} <= labels
    assert all(0 <= v <= 1 for d in detections for v in (d.x1, d.y1, d.x2, d.y2))

    sentence = describe_objects([locate(d) for d in detections])
    print("\nSpoken sentence:", sentence)
    assert sentence
