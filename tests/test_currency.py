import asyncio

import numpy as np
import pytest

from app.core.assistant import Assistant
from app.core.intent_router import Intent, IntentRouter
from app.live.session import LiveSession
from app.skills.currency import HOW_TO_HOLD, CurrencyResult, describe_currency


def result(label, conf):
    return CurrencyResult(label=label, confidence=conf, runner_up="100", latency_ms=20.0)


@pytest.mark.parametrize("res, expected", [
    (result("500", 0.95), "This is a 500 rupee note."),
    (result("10", 0.81), "This is a 10 rupee note."),
    (result("200", 0.72), f"I'm not sure. It might be a 200 rupee note. {HOW_TO_HOLD}"),
    (result("500", 0.59), f"I can't recognise a note. {HOW_TO_HOLD}"),  # max seen on photos without money
    (result("50", 0.2), f"I can't recognise a note. {HOW_TO_HOLD}"),
    (result(None, 0.0), f"I can't recognise a note. {HOW_TO_HOLD}"),
])
def test_describe_currency(res, expected):
    assert describe_currency(res, threshold=0.8) == expected


def test_2000_note_mentions_withdrawal():
    assert "withdrawn from circulation" in describe_currency(result("2000", 0.9), threshold=0.8)


class FakeCurrency:
    def __init__(self, res):
        self.res, self.images = res, []

    def classify(self, image):
        self.images.append(image)
        return self.res


def session_with_frame():
    session = LiveSession()
    session.remember(np.full((480, 640, 3), 120, np.uint8), [], sharpness=200.0)
    return session


def test_assistant_answers_currency_question():
    fake = FakeCurrency(result("100", 0.93))
    assistant = Assistant(IntentRouter(None), currency=fake, currency_threshold=0.7)
    answer = asyncio.run(assistant.answer("how much is this note", session_with_frame()))
    assert answer.intent == Intent.CURRENCY
    assert answer.text == "This is a 100 rupee note."
    assert fake.images  # the model got a camera image


def test_assistant_uses_configured_threshold():
    fake = FakeCurrency(result("100", 0.85))
    strict = Assistant(IntentRouter(None), currency=fake, currency_threshold=0.9)
    answer = asyncio.run(strict.answer("which note is this", session_with_frame()))
    assert answer.text.startswith("I'm not sure")


@pytest.mark.slow
def test_real_model_on_held_out_notes_and_non_notes():
    """The trained model on test-split photos (never trained on) and on photos with no money."""
    from pathlib import Path

    import cv2

    from app.skills.currency import UNSURE_FLOOR, CurrencyClassifier

    model_path = Path("models/currency_cls.pt")
    test_dir = Path("ml/datasets/currency/test")
    if not model_path.exists() or not test_dir.exists():
        pytest.skip("train the model first: python -m ml.currency.prepare_dataset && python -m ml.currency.train")
    model = CurrencyClassifier(str(model_path))
    for label in ["10", "100", "500"]:
        image = cv2.imread(str(sorted((test_dir / label).glob("*.jpg"))[0]))
        assert model.classify(image).label == label
    wall = np.full((480, 640, 3), 120, np.uint8)
    assert model.classify(wall).confidence < UNSURE_FLOOR
