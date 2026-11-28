"""The assistant: question text + the user's current view -> spoken answer.

Each intent has one handler:
  PATH_CHECK     -> obstacle detector ("is it safe to walk?" is never left to a model's guess)
  FIND_OBJECT    -> YOLO (instant, precise left/right/near/far)
  READ_TEXT      -> EasyOCR on a high-resolution still
  DESCRIBE_SCENE / ASK_QUESTION -> vision-language model (local SmolVLM2 or Claude), falling back to YOLO
  CURRENCY       -> Section 7 (custom model)
"""

import logging
import re
import time
from dataclasses import dataclass

import cv2
import numpy as np
from fastapi.concurrency import run_in_threadpool

from app.core.image_utils import BLUR_WARNING, InvalidImageError, check_quality, decode_image, resize_max_side
from app.core.intent_router import Intent, IntentResult, IntentRouter
from app.core.response_builder import NOTHING_FOUND, describe_objects, spoken_name
from app.core.spatial import locate
from app.live.alert_manager import format_alert
from app.live.obstacle import find_obstacles
from app.live.session import LiveSession
from app.skills.currency import CurrencyClassifier, describe_currency
from app.skills.ocr import TextReader, compose_reading
from app.skills.scene import VisionError, VisionModel, VisionRefused

logger = logging.getLogger(__name__)

STALE_VIEW_S = 5.0  # if the newest frame is older than this, the camera has probably stalled

HELP_TEXT = (
    "I warn you about obstacles automatically. You can also say Drishti, then ask: "
    "what's in front of me, is it safe to walk, is there a chair, read this, or how much is this note. "
    "You can also say: pause, resume, repeat, speak faster, speak slower, or fewer alerts."
)

# Commands the phone carries out itself (speech is produced on the phone). The server tells it what to do.
SPEECH_RATE_STEP = 0.2
_CLIENT_ACTIONS = {
    Intent.SPEAK_FASTER: ("Speaking faster.", {"speech_rate_delta": SPEECH_RATE_STEP}),
    Intent.SPEAK_SLOWER: ("Speaking slower.", {"speech_rate_delta": -SPEECH_RATE_STEP}),
}

DESCRIBE_QUESTION = "Describe what is in front of me."
_CROSSING = re.compile(r"\b(cross|crossing|road|street|traffic)\b")


@dataclass(frozen=True)
class Answer:
    text: str
    intent: Intent
    confidence: float
    source: str
    action: dict | None = None  # something the phone should do, e.g. {"speech_rate_delta": 0.2}


class Assistant:
    def __init__(
        self,
        router: IntentRouter,
        text_reader: TextReader | None = None,
        vision: VisionModel | None = None,
        currency: CurrencyClassifier | None = None,
        currency_threshold: float = 0.7,
        still_max_side: int = 960,
        still_timeout_s: float = 2.5,
    ):
        self.router = router
        self.text_reader = text_reader
        self.vision = vision
        self.currency = currency
        self.currency_threshold = currency_threshold
        self.still_max_side = still_max_side
        self.still_timeout_s = still_timeout_s

    async def answer(self, question: str, session: LiveSession) -> Answer:
        result = self.router.route(question)
        logger.info("Question %r -> %s (%.2f, %s)", question, result.intent.value, result.confidence, result.source)
        action = None
        if result.intent in _CLIENT_ACTIONS:
            text, action = _CLIENT_ACTIONS[result.intent]
        else:
            text = await self._handle(question, result, session)
        return Answer(text=text, intent=result.intent, confidence=result.confidence,
                      source=result.source, action=action)

    async def _handle(self, question: str, result: IntentResult, session: LiveSession) -> str:
        intent = result.intent

        # ---- control commands (don't need the camera)
        if intent == Intent.PAUSE:
            session.alerts_paused = True
            return "Alerts paused. Say Drishti resume to turn them back on."
        if intent == Intent.RESUME:
            session.alerts_paused = False
            return "Alerts are back on."
        if intent == Intent.REPEAT:
            return session.last_spoken or "I haven't said anything yet."
        if intent == Intent.HELP:
            return HELP_TEXT
        if intent == Intent.FEWER_ALERTS:
            session.urgent_alerts_only = True
            return "OK. I'll only warn you about things that are close. Say more alerts to undo."
        if intent == Intent.MORE_ALERTS:
            session.urgent_alerts_only = False
            return "OK. I'll warn you about everything in your path again."

        # ---- visual questions (need a recent camera frame)
        problem = self._view_problem(session)
        if problem:
            return problem

        if intent == Intent.PATH_CHECK:
            return self._check_path(question, session)
        if intent == Intent.FIND_OBJECT and result.target:
            return self._find(result.target, session)
        if intent == Intent.READ_TEXT:
            return await self._read_text(session)
        if intent == Intent.CURRENCY:
            return await self._recognise_currency(session)
        if intent == Intent.DESCRIBE_SCENE:
            return await self._ask_vision(DESCRIBE_QUESTION, session, original=question)

        # ASK_QUESTION, or FIND for something the detector doesn't know ("where is the door?")
        return await self._ask_vision(question, session)

    # ---------------------------------------------------------------- camera

    @staticmethod
    def _view_problem(session: LiveSession) -> str | None:
        if session.latest_image is None or session.latest_image_at is None:
            return "I can't see anything yet. Point the camera forward."
        if time.monotonic() - session.latest_image_at > STALE_VIEW_S:
            return "My camera view is out of date. Check that the camera is working."
        return None

    async def _best_image(self, session: LiveSession) -> np.ndarray | None:
        """A fresh high-resolution still from the phone if it arrives in time,
        otherwise the sharpest of the last few live frames."""
        jpeg = await session.capture_still(self.still_max_side, self.still_timeout_s)
        if jpeg is not None:
            try:
                return await run_in_threadpool(
                    lambda: resize_max_side(decode_image(jpeg), self.still_max_side)
                )
            except InvalidImageError:
                logger.warning("Received an unreadable still photo")
        return session.sharpest_recent_frame()

    # ---------------------------------------------------------------- handlers

    @staticmethod
    def _describe(session: LiveSession) -> str:
        located = [locate(d) for d in session.latest_detections]
        return describe_objects(located)

    async def _ask_vision(self, question: str, session: LiveSession, original: str | None = None) -> str:
        """Detailed answer from the vision-language model; YOLO description if that's not possible."""
        yolo_summary = self._describe(session)
        if self.vision is None:
            if original is None:  # a specific question we can't really answer without the model
                return "I can't answer detailed questions right now. Here's what I see. " + yolo_summary
            return yolo_summary

        image = await self._best_image(session)
        if image is None:
            return "I can't see anything yet. Point the camera forward."
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return yolo_summary

        asked = question if original is None else f"{question} (They asked: \"{original}\")"
        hint = None if yolo_summary == NOTHING_FOUND else yolo_summary
        try:
            answer = await self.vision.ask(encoded.tobytes(), asked, detector_hint=hint)
            return answer.text
        except VisionRefused:
            logger.warning("Vision model declined: %r", question)
            return "I can't help with that one. Here's what I see. " + yolo_summary
        except VisionError as exc:
            logger.warning("Vision model failed (%s); using detector instead", exc)
            return "I couldn't get a detailed answer right now. Here's what I see. " + yolo_summary

    async def _read_text(self, session: LiveSession) -> str:
        if self.text_reader is None:
            return "Reading text isn't available right now."
        image = await self._best_image(session)
        if image is None:
            return "I can't see anything yet. Point the camera at the text."
        blocks = await run_in_threadpool(self.text_reader.read, image)
        blurry = BLUR_WARNING in check_quality(image).warnings
        return compose_reading(blocks, image_blurry=blurry)

    async def _recognise_currency(self, session: LiveSession) -> str:
        if self.currency is None:
            return "Recognising money isn't available right now."
        image = await self._best_image(session)
        if image is None:
            return "I can't see anything yet. Hold the note in front of the camera."
        result = await run_in_threadpool(self.currency.classify, image)
        logger.info("Currency: %s (%.2f, runner-up %s) in %.0f ms",
                    result.label, result.confidence, result.runner_up, result.latency_ms)
        return describe_currency(result, self.currency_threshold)

    @staticmethod
    def _check_path(question: str, session: LiveSession) -> str:
        """Safety question: answer from measured obstacles in the walking path, never from a model's guess."""
        obstacles = find_obstacles(session.latest_detections)
        if obstacles:
            warnings = " ".join(format_alert(o) for o in obstacles[:2])
            answer = f"Careful. {warnings}"
        else:
            answer = "I don't see any obstacles in your path right now, but I can't see everything."
        if _CROSSING.search(question.lower()):
            answer += " I can't judge traffic safely, so please cross the way you usually do."
        return answer

    @staticmethod
    def _find(target: str, session: LiveSession) -> str:
        matches = [d for d in session.latest_detections if d.label == target]
        if not matches:
            return f"I don't see a {spoken_name(target)} right now."
        return "Yes. " + describe_objects([locate(d) for d in matches])
