import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.live.protocol import ImageKind, ProtocolError, pack_frame, pack_image, unpack_image
from app.main import app
from app.skills.detection import Detection


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return self.detections


def jpeg_bytes() -> bytes:
    rng = np.random.default_rng(0)
    pixels = rng.integers(40, 220, (480, 640, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def live_client():
    """Yields a function that opens the app with a fake detector installed."""
    clients = []

    def _open(detections):
        client = TestClient(app)
        client.__enter__()  # runs startup (LOAD_MODELS=false, so no real model)
        app.state.detector = FakeDetector(detections)
        clients.append(client)
        return client

    yield _open
    for client in clients:
        client.__exit__(None, None, None)


# ---------------------------------------------------------------- protocol

def test_frame_pack_roundtrip():
    kind, frame_id, jpeg = unpack_image(pack_frame(42, b"\xff\xd8jpeg"))
    assert kind == ImageKind.LIVE and frame_id == 42 and jpeg == b"\xff\xd8jpeg"


def test_still_pack_roundtrip():
    kind, capture_id, _ = unpack_image(pack_image(ImageKind.STILL, 3, b"\xff\xd8"))
    assert kind == ImageKind.STILL and capture_id == 3


def test_bad_messages_are_rejected():
    with pytest.raises(ProtocolError):
        unpack_image(b"\x00\x01")                       # too short
    with pytest.raises(ProtocolError):
        unpack_image(b"\x07\x00\x00\x00\x01\xff\xd8")   # unknown kind


# ---------------------------------------------------------------- websocket

def test_ready_message_on_connect(live_client):
    client = live_client([])
    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
    assert msg == {"type": "status", "text": "Drishti is ready.", "state": "ready"}


def test_close_person_triggers_urgent_alert(live_client):
    client = live_client([Detection("person", 0.9, 0.35, 0.05, 0.65, 0.95)])
    with client.websocket_connect("/ws/live") as ws:
        ws.receive_json()  # ready
        ws.send_bytes(pack_frame(7, jpeg_bytes()))
        alert = ws.receive_json()
        result = ws.receive_json()

    assert alert["type"] == "alert"
    assert alert["text"] == "Person ahead, close."
    assert alert["level"] == "urgent"
    assert alert["frame"] == 7
    assert result["type"] == "frame_result"
    assert result["frame"] == 7
    assert result["obstacles"] == 1


def test_alert_not_repeated_on_next_frame(live_client):
    client = live_client([Detection("person", 0.9, 0.35, 0.05, 0.65, 0.95)])
    with client.websocket_connect("/ws/live") as ws:
        ws.receive_json()  # ready
        ws.send_bytes(pack_frame(1, jpeg_bytes()))
        assert ws.receive_json()["type"] == "alert"
        assert ws.receive_json()["type"] == "frame_result"

        ws.send_bytes(pack_frame(2, jpeg_bytes()))
        assert ws.receive_json()["type"] == "frame_result"  # no second alert


def test_no_obstacles_gives_only_frame_result(live_client):
    client = live_client([Detection("person", 0.9, 0.0, 0.1, 0.1, 0.9)])  # off to the side
    with client.websocket_connect("/ws/live") as ws:
        ws.receive_json()
        ws.send_bytes(pack_frame(1, jpeg_bytes()))
        result = ws.receive_json()
    assert result["type"] == "frame_result"
    assert result["objects"] == 1 and result["obstacles"] == 0


def test_ping_pong(live_client):
    client = live_client([])
    with client.websocket_connect("/ws/live") as ws:
        ws.receive_json()
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


def receive_until(ws, msg_type):
    """Skip other messages (frame results, alerts) until one of the given type arrives."""
    for _ in range(10):
        msg = ws.receive_json()
        if msg["type"] == msg_type:
            return msg
    raise AssertionError(f"no {msg_type} message received")


def test_question_answered_from_latest_frame(live_client):
    client = live_client([Detection("chair", 0.9, 0.2, 0.3, 0.38, 0.9)])
    with client.websocket_connect("/ws/live") as ws:
        ws.receive_json()  # ready
        ws.send_bytes(pack_frame(1, jpeg_bytes()))
        receive_until(ws, "frame_result")

        ws.send_json({"type": "question", "id": 5, "text": "is there a chair"})
        answer = receive_until(ws, "answer")

    assert answer["id"] == 5
    assert answer["intent"] == "find_object"
    assert answer["text"] == "Yes. A chair slightly to your left, close."


def test_pause_stops_alerts_and_resume_restarts_them(live_client):
    client = live_client([Detection("person", 0.9, 0.35, 0.05, 0.65, 0.95)])
    with client.websocket_connect("/ws/live") as ws:
        ws.receive_json()  # ready
        ws.send_json({"type": "question", "id": 1, "text": "pause"})
        assert "paused" in receive_until(ws, "answer")["text"]

        ws.send_bytes(pack_frame(1, jpeg_bytes()))
        assert ws.receive_json()["type"] == "frame_result"  # obstacle present, but no alert

        ws.send_json({"type": "question", "id": 2, "text": "resume"})
        receive_until(ws, "answer")
        ws.send_bytes(pack_frame(2, jpeg_bytes()))
        assert ws.receive_json()["type"] == "alert"  # announced again after resume


def test_repeat_returns_last_alert(live_client):
    client = live_client([Detection("person", 0.9, 0.35, 0.05, 0.65, 0.95)])
    with client.websocket_connect("/ws/live") as ws:
        ws.receive_json()
        ws.send_bytes(pack_frame(1, jpeg_bytes()))
        alert = receive_until(ws, "alert")
        ws.send_json({"type": "question", "id": 1, "text": "repeat"})
        assert receive_until(ws, "answer")["text"] == alert["text"]


def test_without_model_server_reports_error():
    with TestClient(app) as client:
        app.state.detector = None
        with client.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
    assert msg["state"] == "error"


def test_web_client_is_served():
    with TestClient(app) as client:
        r = client.get("/")
    assert r.status_code == 200
    assert "Drishti" in r.text
