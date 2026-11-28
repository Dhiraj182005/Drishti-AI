"""Section 6: voice settings commands, settings that survive reconnects, and the installable app."""

import asyncio
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.assistant import SPEECH_RATE_STEP, Assistant
from app.core.intent_router import Intent, IntentRouter
from app.live.protocol import pack_frame
from app.live.session import LiveSession
from app.main import app
from app.skills.detection import Detection


@pytest.fixture
def router():
    return IntentRouter(model_path=None)


@pytest.mark.parametrize("text, intent", [
    ("speak faster", Intent.SPEAK_FASTER),
    ("faster please", Intent.SPEAK_FASTER),
    ("slow down", Intent.SPEAK_SLOWER),
    ("talk slower", Intent.SPEAK_SLOWER),
    ("fewer alerts", Intent.FEWER_ALERTS),
    ("too many warnings", Intent.FEWER_ALERTS),
    ("only urgent alerts", Intent.FEWER_ALERTS),
    ("more alerts", Intent.MORE_ALERTS),
])
def test_settings_commands(router, text, intent):
    assert router.route(text).intent == intent


def ask(text, session):
    return asyncio.run(Assistant(IntentRouter(None)).answer(text, session))


def test_speech_rate_commands_return_phone_actions():
    session = LiveSession()
    faster = ask("speak faster", session)
    slower = ask("speak slower", session)
    assert faster.action == {"speech_rate_delta": SPEECH_RATE_STEP}
    assert slower.action == {"speech_rate_delta": -SPEECH_RATE_STEP}
    assert faster.text == "Speaking faster."


def test_fewer_and_more_alerts_change_session():
    session = LiveSession()
    assert "only warn you about things that are close" in ask("fewer alerts", session).text
    assert session.urgent_alerts_only
    ask("more alerts", session)
    assert not session.urgent_alerts_only


# ---------------------------------------------------------------- over the WebSocket

class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return self.detections


def jpeg_bytes():
    pixels = np.random.default_rng(0).integers(40, 220, (480, 640, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG")
    return buf.getvalue()


CHAIR_WARNING = Detection("chair", 0.9, 0.4, 0.5, 0.6, 0.85)       # a few steps away -> warning
PERSON_URGENT = Detection("person", 0.9, 0.35, 0.05, 0.65, 0.95)   # close -> urgent


def open_live(detections):
    client = TestClient(app)
    client.__enter__()
    app.state.detector = FakeDetector(detections)
    return client


def test_answer_includes_action_and_settings():
    client = open_live([])
    try:
        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()
            ws.send_json({"type": "question", "id": 1, "text": "fewer alerts"})
            answer = ws.receive_json()
            ws.send_json({"type": "question", "id": 2, "text": "speak faster"})
            faster = ws.receive_json()
    finally:
        client.__exit__(None, None, None)
    assert answer["settings"] == {"alerts_paused": False, "urgent_alerts_only": True}
    assert faster["action"] == {"speech_rate_delta": SPEECH_RATE_STEP}


def test_fewer_alerts_skips_warnings_but_keeps_urgent():
    client = open_live([CHAIR_WARNING])
    try:
        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()
            # Restored from the phone after a reconnect:
            ws.send_json({"type": "settings", "alerts_paused": False, "urgent_alerts_only": True})
            for frame in (1, 2, 3):  # a warning would normally be spoken by the 2nd frame
                ws.send_bytes(pack_frame(frame, jpeg_bytes()))
                assert ws.receive_json()["type"] == "frame_result"

            app.state.detector.detections = [PERSON_URGENT]
            ws.send_bytes(pack_frame(4, jpeg_bytes()))
            alert = ws.receive_json()
    finally:
        client.__exit__(None, None, None)
    assert alert["type"] == "alert" and alert["level"] == "urgent"


def test_settings_message_restores_pause():
    client = open_live([PERSON_URGENT])
    try:
        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()
            ws.send_json({"type": "settings", "alerts_paused": True})
            ws.send_bytes(pack_frame(1, jpeg_bytes()))
            msg = ws.receive_json()
    finally:
        client.__exit__(None, None, None)
    assert msg["type"] == "frame_result"  # paused: no alert even for a close person


# ---------------------------------------------------------------- installable app

def test_pwa_files_are_served():
    with TestClient(app) as client:
        manifest = client.get("/manifest.json")
        assert manifest.status_code == 200
        data = json.loads(manifest.text)
        assert data["display"] == "standalone" and data["start_url"] == "/"
        for icon in data["icons"]:
            assert client.get("/" + icon["src"]).status_code == 200
        assert client.get("/sw.js").status_code == 200
        assert 'rel="manifest"' in client.get("/").text
