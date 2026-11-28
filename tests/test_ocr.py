import asyncio
import io
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.assistant import Assistant
from app.core.intent_router import IntentRouter
from app.live.protocol import ImageKind, pack_frame, pack_image
from app.live.session import LiveSession
from app.main import app
from app.skills.detection import Detection
from app.skills.ocr import (
    TextBlock,
    compose_reading,
    cut_off_hint,
    fix_digit_confusions,
    reading_order_text,
)


def block(text, x1, y1, x2, y2, conf=0.9):
    return TextBlock(text=text, confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2)


# ---------------------------------------------------------------- reading order

def test_reading_order_lines_top_to_bottom_left_to_right():
    blocks = [
        block("WORLD", 0.55, 0.20, 0.80, 0.30),
        block("EXIT", 0.30, 0.60, 0.60, 0.70),
        block("HELLO", 0.20, 0.21, 0.50, 0.31),  # same line as WORLD, slightly lower
    ]
    assert reading_order_text(blocks) == ["HELLO WORLD", "EXIT"]


def test_compose_adds_pauses_between_lines():
    blocks = [block("Platform 2", 0.2, 0.2, 0.6, 0.3), block("Mumbai CST", 0.2, 0.5, 0.6, 0.6)]
    assert compose_reading(blocks) == "It says: Platform 2. Mumbai CST."


def test_compose_low_confidence_is_hedged():
    blocks = [block("Pharmacy", 0.2, 0.2, 0.6, 0.3, conf=0.4)]
    assert compose_reading(blocks).startswith("I'm not sure, but it might say: Pharmacy")


def test_compose_no_text_gives_guidance():
    assert "move a little closer" in compose_reading([])
    assert "blurry" in compose_reading([], image_blurry=True)


def test_long_text_is_cut_short():
    words = " ".join(f"word{i}" for i in range(100))
    answer = compose_reading([block(words, 0.1, 0.4, 0.9, 0.5)])
    assert answer.endswith("There's more text.")
    assert len(answer.split()) < 70


@pytest.mark.parametrize("raw, fixed", [
    ("1Opm", "10pm"),
    ("2O24", "2024"),
    ("Rs l5", "Rs 15"),
    ("Open", "Open"),          # plain words untouched
    ("Hello World", "Hello World"),
    ("Tel 022 2414", "Tel 022 2414"),
])
def test_fix_digit_confusions(raw, fixed):
    assert fix_digit_confusions(raw) == fixed


def test_cut_off_hint():
    assert cut_off_hint([block("ok", 0.2, 0.2, 0.8, 0.3)]) is None
    hint = cut_off_hint([block("cut", 0.0, 0.2, 0.995, 0.3)])
    assert "left and right" in hint


# ---------------------------------------------------------------- assistant (fake OCR)

class FakeReader:
    def __init__(self, blocks):
        self.blocks = blocks
        self.images = []

    def read(self, image):
        self.images.append(image)
        return self.blocks


def make_session():
    session = LiveSession()
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    session.remember(image, [], sharpness=100.0)
    return session


def test_read_text_uses_sharpest_recent_frame_when_no_still():
    reader = FakeReader([block("STOP", 0.3, 0.3, 0.6, 0.5)])
    assistant = Assistant(IntentRouter(None), text_reader=reader)
    session = make_session()
    sharp = np.full((480, 640, 3), 7, dtype=np.uint8)
    session.remember(sharp, [], sharpness=900.0)          # sharpest
    session.remember(np.zeros((480, 640, 3), np.uint8), [], sharpness=10.0)  # newest but blurry

    answer = asyncio.run(assistant.answer("read this", session))
    assert answer.text == "It says: STOP."
    assert reader.images[0][0, 0, 0] == 7  # the sharp frame was used


def test_read_text_prefers_requested_still():
    reader = FakeReader([block("MENU", 0.3, 0.3, 0.6, 0.5)])
    assistant = Assistant(IntentRouter(None), text_reader=reader, still_max_side=1280)
    session = make_session()

    still = np.full((960, 1280, 3), 200, dtype=np.uint8)
    jpeg = cv2.imencode(".jpg", still)[1].tobytes()

    async def phone_sends_still(capture_id, max_side):
        session.put_still(capture_id, jpeg)

    session.request_capture = phone_sends_still
    answer = asyncio.run(assistant.answer("what is written here", session))
    assert answer.text == "It says: MENU."
    assert reader.images[0].shape[1] == 1280  # the high-res still, not the 640px live frame


def test_read_text_falls_back_when_still_times_out():
    reader = FakeReader([block("EXIT", 0.3, 0.3, 0.6, 0.5)])
    assistant = Assistant(IntentRouter(None), text_reader=reader, still_timeout_s=0.1)
    session = make_session()

    async def phone_never_answers(capture_id, max_side):
        pass

    session.request_capture = phone_never_answers
    started = time.perf_counter()
    answer = asyncio.run(assistant.answer("read this", session))
    assert answer.text == "It says: EXIT."
    assert time.perf_counter() - started < 1.0


def test_read_text_without_ocr_loaded():
    assistant = Assistant(IntentRouter(None), text_reader=None)
    answer = asyncio.run(assistant.answer("read this", make_session()))
    assert "isn't available" in answer.text


# ---------------------------------------------------------------- websocket capture flow

def jpeg_bytes(size=(640, 480)):
    rng = np.random.default_rng(0)
    pixels = rng.integers(40, 220, (size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG")
    return buf.getvalue()


class FakeDetector:
    def detect(self, image):
        return [Detection("person", 0.9, 0.0, 0.1, 0.1, 0.9)]


def test_websocket_read_text_requests_still_from_phone():
    reader = FakeReader([block("BUS STOP", 0.3, 0.3, 0.6, 0.5)])
    with TestClient(app) as client:
        app.state.detector = FakeDetector()
        app.state.assistant = Assistant(IntentRouter(None), text_reader=reader)
        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()                                   # ready
            ws.send_bytes(pack_frame(1, jpeg_bytes()))
            assert ws.receive_json()["type"] == "frame_result"

            ws.send_json({"type": "question", "id": 9, "text": "read this"})
            capture = ws.receive_json()
            assert capture["type"] == "capture"
            assert capture["max_side"] == 960

            ws.send_bytes(pack_image(ImageKind.STILL, capture["id"], jpeg_bytes((1280, 960))))
            answer = ws.receive_json()

    assert answer["type"] == "answer" and answer["id"] == 9
    assert answer["text"] == "It says: BUS STOP."
    assert reader.images[0].shape[1] == 960  # bigger still is shrunk to the configured size


# ---------------------------------------------------------------- real EasyOCR

@pytest.mark.slow
def test_real_ocr_reads_rendered_text():
    pytest.importorskip("easyocr")
    from app.skills.ocr import TextReader

    image = np.full((400, 900, 3), 255, dtype=np.uint8)
    cv2.putText(image, "PLATFORM 4", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 6)
    cv2.putText(image, "EXIT", (60, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 6)

    reader = TextReader(["en"])
    answer = compose_reading(reader.read(image))
    print("\nOCR answer:", answer)
    assert "PLATFORM 4" in answer.upper()
    assert answer.upper().index("PLATFORM") < answer.upper().index("EXIT")
