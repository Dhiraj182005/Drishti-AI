import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.routes_debug import get_detector
from app.main import app
from app.skills.detection import Detection


class FakeDetector:
    """Returns fixed detections so API tests don't need the real model."""

    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return self.detections


def make_jpeg(brightness=128, size=(640, 480), noisy=True) -> bytes:
    rng = np.random.default_rng(0)
    pixels = np.full((size[1], size[0], 3), brightness, dtype=np.uint8)
    if noisy:  # texture so the blur check doesn't flag it
        pixels = np.clip(pixels + rng.integers(-60, 60, pixels.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def client_with(request):
    def _make(detections):
        app.dependency_overrides[get_detector] = lambda: FakeDetector(detections)
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()


def test_detect_returns_sentence_and_objects(client_with):
    client = client_with([Detection("chair", 0.9, 0.2, 0.1, 0.4, 0.9)])
    r = client.post("/debug/detect", files={"image": ("a.jpg", make_jpeg(), "image/jpeg")})

    assert r.status_code == 200
    body = r.json()
    assert body["sentence"] == "A chair slightly to your left, close."
    assert body["objects"][0]["zone"] == "slightly_left"
    assert body["objects"][0]["distance"] == "near"
    assert "total" in body["timing_ms"]


def test_dark_image_with_nothing_found_gives_advice(client_with):
    client = client_with([])
    r = client.post(
        "/debug/detect", files={"image": ("a.jpg", make_jpeg(brightness=5, noisy=False), "image/jpeg")}
    )
    assert r.status_code == 200
    assert "dark" in r.json()["sentence"]


def test_invalid_image_is_rejected(client_with):
    client = client_with([])
    r = client.post("/debug/detect", files={"image": ("a.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_detector_not_loaded_returns_503():
    with TestClient(app) as client:  # LOAD_MODELS=false in conftest, so no detector
        r = client.post("/debug/detect", files={"image": ("a.jpg", make_jpeg(), "image/jpeg")})
    assert r.status_code == 503
