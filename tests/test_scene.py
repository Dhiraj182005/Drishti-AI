"""Vision-language skill and how the assistant uses it. No real API calls: the client is faked."""

import asyncio
import base64
from types import SimpleNamespace

import anthropic
import httpx2
import numpy as np
import pytest

from app.core.assistant import DESCRIBE_QUESTION, Assistant
from app.core.intent_router import Intent, IntentRouter
from app.live.session import LiveSession
from app.skills.detection import Detection
from app.skills.scene import ClaudeVision, VisionAnswer, VisionError, VisionRefused, to_speech


# ---------------------------------------------------------------- ClaudeVision with a fake API

def fake_response(text="A door is ahead, close.", stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=1200, output_tokens=40),
        model="claude-opus-5-5",
        _request_id="req_test",
    )


def make_vision(response=None, error=None):
    vision = ClaudeVision(api_key="test-key")
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        if error:
            raise error
        return response or fake_response()

    vision.client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    return vision, calls


def run(coro):
    return asyncio.run(coro)


def test_request_contains_image_question_and_settings():
    vision, calls = make_vision()
    answer = run(vision.ask(b"\xff\xd8jpeg", "Is the door open?", detector_hint="A door ahead."))

    assert isinstance(answer, VisionAnswer) and answer.text == "A door is ahead, close."
    req = calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"] == {"effort": "low"}
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    image, text = req["messages"][0]["content"]
    assert image["source"]["media_type"] == "image/jpeg"
    assert base64.standard_b64decode(image["source"]["data"]) == b"\xff\xd8jpeg"
    assert "Is the door open?" in text["text"] and "A door ahead." in text["text"]
    assert "blind" in req["system"]


def test_refusal_raises():
    vision, _ = make_vision(fake_response(text="", stop_reason="refusal"))
    with pytest.raises(VisionRefused):
        run(vision.ask(b"jpeg", "question"))


def test_empty_answer_raises():
    vision, _ = make_vision(fake_response(text="   "))
    with pytest.raises(VisionError):
        run(vision.ask(b"jpeg", "question"))


@pytest.mark.parametrize("error", [
    anthropic.APITimeoutError(request=httpx2.Request("POST", "https://api.anthropic.com")),
    anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com")),
])
def test_network_errors_become_vision_errors(error):
    vision, _ = make_vision(error=error)
    with pytest.raises(VisionError):
        run(vision.ask(b"jpeg", "question"))


def test_to_speech_strips_markdown():
    assert to_speech("**Careful:** there are *stairs* ahead.\n- step down") == (
        "Careful: there are stairs ahead. step down"
    )


# ---------------------------------------------------------------- assistant routing + fallbacks

class FakeVision:
    def __init__(self, text="There is a wooden door ahead, slightly open.", error=None):
        self.text, self.error, self.calls = text, error, []

    async def ask(self, jpeg, question, detector_hint=None):
        self.calls.append({"jpeg": jpeg, "question": question, "hint": detector_hint})
        if self.error:
            raise self.error
        return VisionAnswer(self.text, "fake", 1, 1, 1.0)


CHAIR = Detection("chair", 0.9, 0.2, 0.3, 0.38, 0.9)


def session_with_frame():
    session = LiveSession()
    session.remember(np.full((480, 640, 3), 120, np.uint8), [CHAIR], sharpness=200.0)
    return session


def ask(assistant, text, session):
    return run(assistant.answer(text, session))


def test_describe_uses_vision_with_detector_hint():
    vision = FakeVision()
    answer = ask(Assistant(IntentRouter(None), vision=vision), "what's in front of me", session_with_frame())

    assert answer.intent == Intent.DESCRIBE_SCENE
    assert answer.text == "There is a wooden door ahead, slightly open."
    call = vision.calls[0]
    assert call["question"].startswith(DESCRIBE_QUESTION)
    assert "chair" in call["hint"].lower()
    assert call["jpeg"][:2] == b"\xff\xd8"  # a real JPEG was sent


def test_free_question_goes_to_vision():
    vision = FakeVision(text="The shirt is dark blue.")
    answer = ask(Assistant(IntentRouter(None), vision=vision), "what colour is this shirt", session_with_frame())
    assert answer.text == "The shirt is dark blue."
    assert vision.calls[0]["question"] == "what colour is this shirt"


def test_find_unknown_object_goes_to_vision():
    vision = FakeVision(text="The door is on your right, a few steps away.")
    answer = ask(Assistant(IntentRouter(None), vision=vision), "where is the door", session_with_frame())
    assert "door" in answer.text
    assert vision.calls  # the detector doesn't know doors, so the model was asked


def test_find_known_object_stays_on_fast_detector():
    vision = FakeVision()
    answer = ask(Assistant(IntentRouter(None), vision=vision), "is there a chair", session_with_frame())
    assert answer.text.startswith("Yes. A chair")
    assert not vision.calls


def test_vision_failure_falls_back_to_detector():
    vision = FakeVision(error=VisionError("timeout"))
    answer = ask(Assistant(IntentRouter(None), vision=vision), "what's in front of me", session_with_frame())
    assert answer.text.startswith("I couldn't get a detailed answer right now.")
    assert "chair" in answer.text.lower()


def test_vision_refusal_falls_back_to_detector():
    vision = FakeVision(error=VisionRefused("declined"))
    answer = ask(Assistant(IntentRouter(None), vision=vision), "what colour is this", session_with_frame())
    assert answer.text.startswith("I can't help with that one.")


def test_without_vision_describe_uses_detector():
    answer = ask(Assistant(IntentRouter(None), vision=None), "what's in front of me", session_with_frame())
    assert answer.text == "A chair slightly to your left, close."


# ---------------------------------------------------------------- local model (SmolVLM2) helpers

from app.skills.local_vision import build_prompt, clean_answer  # noqa: E402


@pytest.mark.parametrize("raw, spoken", [
    ("The image shows a bus parked on the street.", "A bus parked on the street."),
    ("blue and white", "Blue and white."),
    ("One. Two. Three. Four. Five.", "One. Two. Three."),
    ("**A** chair on the left", "A chair on the left."),
])
def test_clean_answer(raw, spoken):
    assert clean_answer(raw) == spoken


def test_local_prompt_has_instruction_and_question():
    prompt = build_prompt("What colour is the bus?")
    assert "blind" in prompt and "holding" not in prompt and prompt.endswith("Question: What colour is the bus?")


@pytest.mark.slow
def test_real_local_model_answers_about_a_photo():
    pytest.importorskip("transformers")
    import cv2
    from ultralytics.utils import ASSETS

    from app.skills.local_vision import LocalVision

    vision = LocalVision()
    jpeg = cv2.imencode(".jpg", cv2.imread(str(ASSETS / "bus.jpg")))[1].tobytes()
    answer = run(vision.ask(jpeg, "What colour is the bus?"))
    print("\nLocal model:", answer.text, f"({answer.latency_ms:.0f} ms)")
    assert "blue" in answer.text.lower()


# ---------------------------------------------------------------- safety questions skip the model

PERSON_AHEAD_CLOSE = Detection("person", 0.9, 0.35, 0.05, 0.65, 0.95)


def path_session(detections):
    session = LiveSession()
    session.remember(np.full((480, 640, 3), 120, np.uint8), detections, sharpness=200.0)
    return session


def test_path_check_warns_about_obstacle_without_asking_model():
    vision = FakeVision()
    answer = ask(Assistant(IntentRouter(None), vision=vision), "is it safe to walk forward",
                 path_session([PERSON_AHEAD_CLOSE]))
    assert answer.intent == Intent.PATH_CHECK
    assert answer.text == "Careful. Person ahead, close."
    assert not vision.calls


def test_path_check_clear_path_is_honest():
    answer = ask(Assistant(IntentRouter(None)), "is anything in my way", path_session([CHAIR]))
    assert answer.text.startswith("I don't see any obstacles in your path")
    assert "can't see everything" in answer.text


def test_crossing_question_never_says_it_is_safe():
    answer = ask(Assistant(IntentRouter(None)), "is it safe to cross the road", path_session([]))
    assert "can't judge traffic" in answer.text
