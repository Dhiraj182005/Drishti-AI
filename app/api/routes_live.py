"""Live mode WebSocket: camera frames and voice questions in, obstacle alerts and answers out.

Tasks per connection:
  receiver  - reads messages as fast as they arrive, stores the newest frame, starts question tasks
  processor - takes the newest frame, runs detection (in a worker thread), sends alerts
  question  - one short-lived task per question, answered from the newest frame
If the receiver or processor stops (phone disconnects, error), everything is cancelled.
"""

import asyncio
import json
import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool

from app.config import get_settings
from app.core.assistant import Assistant
from app.core.image_utils import (
    DARK_THRESHOLD,
    InvalidImageError,
    check_quality,
    decode_image,
    resize_max_side,
)
from app.live.obstacle import find_obstacles
from app.live.protocol import ProtocolError, status, unpack_frame
from app.live.session import LiveSession
from app.skills.detection import ObjectDetector

router = APIRouter(tags=["live"])
logger = logging.getLogger(__name__)

MAX_FRAME_BYTES = 2 * 1024 * 1024  # a 640px JPEG is ~30-80 KB; anything huge is a client bug
MAX_QUESTION_CHARS = 300
QUALITY_WARNING_EVERY_S = 15.0


class _Sender:
    """Starlette WebSockets aren't safe for concurrent sends from two tasks: serialize them."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.lock = asyncio.Lock()

    async def send(self, message: dict) -> None:
        async with self.lock:
            await self.ws.send_json(message)


@router.websocket("/ws/live")
async def live(ws: WebSocket) -> None:
    await ws.accept()
    sender = _Sender(ws)

    detector: ObjectDetector | None = getattr(ws.app.state, "detector", None)
    if detector is None:
        await sender.send(status("The vision model is not loaded on the server.", "error"))
        await ws.close(code=1011)
        return

    assistant: Assistant = ws.app.state.assistant
    session = LiveSession()
    await sender.send(status("Drishti is ready.", "ready"))
    logger.info("Live session started")

    question_tasks: set[asyncio.Task] = set()
    receiver = asyncio.create_task(_receive_loop(ws, sender, session, assistant, question_tasks))
    processor = asyncio.create_task(_process_loop(sender, session, detector))
    done, pending = await asyncio.wait({receiver, processor}, return_when=asyncio.FIRST_COMPLETED)
    for task in pending | question_tasks:
        task.cancel()
    for task in done:
        exc = task.exception()
        if exc and not isinstance(exc, WebSocketDisconnect):
            logger.error("Live session error", exc_info=exc)

    s = session.stats
    logger.info(
        "Live session ended: %d frames received, %d processed, %d dropped, %d alerts, %d questions, "
        "avg %.0f ms/frame",
        s.frames_received, s.frames_processed, s.frames_dropped, s.alerts_sent, s.questions_answered,
        s.avg_server_ms,
    )


async def _answer_question(
    sender: _Sender, session: LiveSession, assistant: Assistant, question_id, text: str
) -> None:
    """Runs as its own task so slow answers never hold up obstacle alerts."""
    started = time.perf_counter()
    try:
        answer = await assistant.answer(text, session)
        reply = answer.text
        intent = answer.intent.value
    except Exception:
        logger.exception("Failed to answer %r", text)
        reply, intent = "Sorry, something went wrong. Please try again.", "error"

    session.stats.questions_answered += 1
    if intent != "repeat":
        session.last_spoken = reply
    await sender.send({
        "type": "answer",
        "id": question_id,
        "question": text,
        "intent": intent,
        "text": reply,
        "server_ms": round((time.perf_counter() - started) * 1000, 1),
    })


async def _receive_loop(
    ws: WebSocket, sender: _Sender, session: LiveSession, assistant: Assistant, tasks: set[asyncio.Task]
) -> None:
    while True:
        message = await ws.receive()
        if message["type"] == "websocket.disconnect":
            return

        if message.get("bytes") is not None:
            data = message["bytes"]
            if len(data) > MAX_FRAME_BYTES:
                await sender.send(status("Frame too large", "error"))
                continue
            try:
                frame_id, jpeg = unpack_frame(data)
            except ProtocolError:
                continue
            session.put_frame(frame_id, jpeg)

        elif message.get("text") is not None:
            try:
                payload = json.loads(message["text"])
            except json.JSONDecodeError:
                continue
            kind = payload.get("type")
            if kind == "ping":
                await sender.send({"type": "pong"})
            elif kind == "question":
                text = str(payload.get("text", ""))[:MAX_QUESTION_CHARS]
                task = asyncio.create_task(
                    _answer_question(sender, session, assistant, payload.get("id"), text)
                )
                tasks.add(task)
                task.add_done_callback(tasks.discard)


async def _process_loop(sender: _Sender, session: LiveSession, detector: ObjectDetector) -> None:
    settings = get_settings()
    while True:
        frame_id, jpeg, received_at = await session.next_frame()

        try:
            image = await run_in_threadpool(
                lambda: resize_max_side(decode_image(jpeg), settings.image_max_side)
            )
        except InvalidImageError:
            continue

        detections = await run_in_threadpool(detector.detect, image)
        obstacles = find_obstacles(detections)
        session.latest_image = image
        session.latest_image_at = time.monotonic()
        session.latest_detections = detections

        # While paused, skip the alert manager entirely, so obstacles still present on
        # "resume" are treated as new and announced.
        alert = None if session.alerts_paused else session.alerts.update(obstacles)

        if alert:
            session.stats.alerts_sent += 1
            session.last_spoken = alert.text
            await sender.send({
                "type": "alert",
                "text": alert.text,
                "level": alert.level.value,
                "label": alert.label,
                "vibrate": alert.vibrate,
                "frame": frame_id,
            })
        elif not detections:
            await _maybe_warn_quality(sender, session, image)

        server_ms = (time.perf_counter() - received_at) * 1000
        session.stats.frames_processed += 1
        session.stats.total_server_ms += server_ms
        await sender.send({
            "type": "frame_result",
            "frame": frame_id,
            "server_ms": round(server_ms, 1),
            "objects": len(detections),
            "obstacles": len(obstacles),
        })


async def _maybe_warn_quality(sender: _Sender, session: LiveSession, image) -> None:
    """If the camera sees nothing because it's too dark, say so occasionally (never silent on failure).

    Only darkness is reported in live mode: plain walls and floors have no texture and would be
    wrongly flagged as "blurry" all the time.
    """
    quality = check_quality(image)
    if quality.brightness >= DARK_THRESHOLD:
        return
    now = time.monotonic()
    if session.last_quality_warning_at and now - session.last_quality_warning_at < QUALITY_WARNING_EVERY_S:
        return
    session.last_quality_warning_at = now
    await sender.send(status(quality.warnings[0], "info"))
