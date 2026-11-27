"""The assistant: question text + the user's current view -> spoken answer.

Each intent has one handler. Later sections plug in their skills here:
  Section 4 -> READ_TEXT (OCR), Section 5 -> DESCRIBE_SCENE / ASK_QUESTION (vision-language model),
  Section 7 -> CURRENCY (custom model).
"""

import logging
import time
from dataclasses import dataclass

from app.core.intent_router import Intent, IntentResult, IntentRouter
from app.core.response_builder import describe_objects, spoken_name
from app.core.spatial import locate
from app.live.session import LiveSession

logger = logging.getLogger(__name__)

STALE_VIEW_S = 5.0  # if the newest frame is older than this, the camera has probably stalled

HELP_TEXT = (
    "I warn you about obstacles automatically. You can also say Drishti, then ask: "
    "what's in front of me, is there a chair, read this, or how much is this note. "
    "Say Drishti pause to stop alerts, and Drishti repeat to hear the last message again."
)


@dataclass(frozen=True)
class Answer:
    text: str
    intent: Intent
    confidence: float
    source: str


class Assistant:
    def __init__(self, router: IntentRouter):
        self.router = router

    async def answer(self, question: str, session: LiveSession) -> Answer:
        result = self.router.route(question)
        logger.info("Question %r -> %s (%.2f, %s)", question, result.intent.value, result.confidence, result.source)
        text = await self._handle(result, session)
        return Answer(text=text, intent=result.intent, confidence=result.confidence, source=result.source)

    async def _handle(self, result: IntentResult, session: LiveSession) -> str:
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

        # ---- visual questions (need a recent camera frame)
        problem = self._view_problem(session)
        if problem:
            return problem

        if intent == Intent.FIND_OBJECT and result.target:
            return self._find(result.target, session)
        if intent == Intent.DESCRIBE_SCENE:
            return self._describe(session)
        if intent == Intent.READ_TEXT:
            return "Reading text isn't available yet. It's coming soon."
        if intent == Intent.CURRENCY:
            return "Recognizing money isn't available yet. It's coming soon."

        # ASK_QUESTION (or FIND without a known object): no visual Q&A model yet, so give the
        # best thing we can - what's in view - and be honest about the limit.
        return "I can't answer detailed questions yet. Here's what I see. " + self._describe(session)

    @staticmethod
    def _view_problem(session: LiveSession) -> str | None:
        if session.latest_image is None or session.latest_image_at is None:
            return "I can't see anything yet. Point the camera forward."
        if time.monotonic() - session.latest_image_at > STALE_VIEW_S:
            return "My camera view is out of date. Check that the camera is working."
        return None

    @staticmethod
    def _describe(session: LiveSession) -> str:
        located = [locate(d) for d in session.latest_detections]
        return describe_objects(located)

    @staticmethod
    def _find(target: str, session: LiveSession) -> str:
        matches = [d for d in session.latest_detections if d.label == target]
        if not matches:
            return f"I don't see a {spoken_name(target)} right now."
        return "Yes. " + describe_objects([locate(d) for d in matches])
