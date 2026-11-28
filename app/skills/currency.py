"""Recognise Indian currency notes ("How much is this note?").

A YOLO11n classifier trained on the Indian Currency Dataset (see ml/currency/). It recognises one
note held in front of the camera: ₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000.

A wrong amount is worse than no answer (someone could be short-changed), so below a confidence
threshold the app says it isn't sure and tells the user how to hold the note instead.
The threshold comes from the evaluation table in ml/currency/RESULTS.md.
"""

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

WORDS = {"10": "10", "20": "20", "50": "50", "100": "100", "200": "200", "500": "500", "2000": "2000"}
HOW_TO_HOLD = "Hold one note flat, about a hand's length from the camera, in good light."


@dataclass(frozen=True)
class CurrencyResult:
    label: str | None        # "500", or None if nothing was predicted
    confidence: float
    runner_up: str | None
    latency_ms: float


# The model only knows the 7 notes, so a photo with no money still gets some label. Measured on
# photos without notes (street, people, wall, noise, dark room, demo frames) the confidence never
# went above 0.59. Below this floor we say "I can't recognise a note" instead of "it might be ₹500".
UNSURE_FLOOR = 0.65


def describe_currency(result: CurrencyResult, threshold: float, unsure_floor: float = UNSURE_FLOOR) -> str:
    """Spoken answer for a classification result."""
    if result.label is None or result.confidence < unsure_floor:
        return f"I can't recognise a note. {HOW_TO_HOLD}"
    amount = WORDS.get(result.label, result.label)
    if result.confidence < threshold:
        return f"I'm not sure. It might be a {amount} rupee note. {HOW_TO_HOLD}"
    answer = f"This is a {amount} rupee note."
    if result.label == "2000":
        # RBI withdrew 2000 rupee notes from circulation in May 2023; many shops no longer take them.
        answer += " These notes have been withdrawn from circulation, so shops may not accept it."
    return answer


class CurrencyClassifier:
    def __init__(self, model_path: str):
        from ultralytics import YOLO  # imported here so the app can start without it in tests

        started = time.perf_counter()
        self.model = YOLO(model_path)
        self.names: dict[int, str] = self.model.names
        self._lock = threading.Lock()
        self.model.predict(np.zeros((224, 224, 3), dtype=np.uint8), verbose=False, device="cpu")  # warm-up
        logger.info("Loaded currency model %s (%s) in %.1fs", model_path,
                    ", ".join(self.names.values()), time.perf_counter() - started)

    def classify(self, image: np.ndarray) -> CurrencyResult:
        """image: BGR numpy array (any size; the model resizes to 224)."""
        started = time.perf_counter()
        with self._lock:
            probs = self.model.predict(image, verbose=False, device="cpu")[0].probs
        order = np.argsort(probs.data.cpu().numpy())[::-1]
        return CurrencyResult(
            label=self.names[int(order[0])],
            confidence=round(float(probs.data[order[0]]), 3),
            runner_up=self.names[int(order[1])] if len(order) > 1 else None,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
