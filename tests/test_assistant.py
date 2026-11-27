import asyncio
import time

import numpy as np
import pytest

from app.core.assistant import HELP_TEXT, Assistant
from app.core.intent_router import Intent, IntentRouter
from app.live.session import LiveSession
from app.skills.detection import Detection


def ask(assistant, text, session):
    return asyncio.run(assistant.answer(text, session))


@pytest.fixture
def assistant():
    return Assistant(IntentRouter(model_path=None))


def session_with(detections, age_s=0.0):
    session = LiveSession()
    session.latest_image = np.zeros((480, 640, 3), dtype=np.uint8)
    session.latest_image_at = time.monotonic() - age_s
    session.latest_detections = detections
    return session


CHAIR_LEFT = Detection("chair", 0.9, 0.2, 0.3, 0.38, 0.9)
PERSON_AHEAD = Detection("person", 0.9, 0.45, 0.4, 0.55, 0.75)


def test_describe_scene(assistant):
    answer = ask(assistant, "what's in front of me", session_with([CHAIR_LEFT, PERSON_AHEAD]))
    assert answer.intent == Intent.DESCRIBE_SCENE
    assert "chair slightly to your left" in answer.text.lower()
    assert "person ahead" in answer.text.lower()


def test_find_object_found(assistant):
    answer = ask(assistant, "is there a chair", session_with([CHAIR_LEFT, PERSON_AHEAD]))
    assert answer.text == "Yes. A chair slightly to your left, close."


def test_find_object_not_found_uses_spoken_name(assistant):
    answer = ask(assistant, "where is my phone", session_with([CHAIR_LEFT]))
    assert answer.text == "I don't see a phone right now."


def test_no_camera_frame_yet(assistant):
    answer = ask(assistant, "what's in front of me", LiveSession())
    assert "can't see anything yet" in answer.text


def test_stale_camera_frame(assistant):
    answer = ask(assistant, "what's in front of me", session_with([CHAIR_LEFT], age_s=30))
    assert "out of date" in answer.text


def test_control_commands_work_without_camera(assistant):
    session = LiveSession()
    assert "paused" in ask(assistant, "pause", session).text
    assert session.alerts_paused
    assert "back on" in ask(assistant, "resume", session).text
    assert not session.alerts_paused
    assert ask(assistant, "help", session).text == HELP_TEXT


def test_repeat(assistant):
    session = LiveSession()
    assert ask(assistant, "repeat", session).text == "I haven't said anything yet."
    session.last_spoken = "Person ahead, close."
    assert ask(assistant, "say that again", session).text == "Person ahead, close."


def test_not_yet_available_features_say_so(assistant):
    session = session_with([])
    assert "isn't available yet" in ask(assistant, "read this", session).text
    assert "isn't available yet" in ask(assistant, "how much money is this", session).text


def test_free_question_falls_back_to_description(assistant):
    answer = ask(assistant, "what colour is this", session_with([CHAIR_LEFT]))
    assert answer.intent == Intent.ASK_QUESTION
    assert "chair" in answer.text.lower()
