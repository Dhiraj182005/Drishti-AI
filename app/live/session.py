"""State for one connected phone.

Frames arrive faster than (or unevenly compared to) how fast we can process them. Instead of a
queue, which grows and adds lag, we keep a single "latest frame" slot: a new frame overwrites
an unprocessed old one. The processor always works on the newest view of the world.

The session can also ask the phone for one larger "still" photo (used for reading text),
and keeps the last few frames so the sharpest one can be used if the still doesn't arrive.
"""

import asyncio
import itertools
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np

from app.live.alert_manager import AlertManager
from app.skills.detection import Detection

RECENT_FRAMES = 6          # ~1.5-3 s of frames at 2-4 FPS
RECENT_MAX_AGE_S = 3.0


@dataclass
class SessionStats:
    frames_received: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    alerts_sent: int = 0
    questions_answered: int = 0
    stills_received: int = 0
    total_server_ms: float = 0.0

    @property
    def avg_server_ms(self) -> float:
        return self.total_server_ms / self.frames_processed if self.frames_processed else 0.0


@dataclass
class RecentFrame:
    image: np.ndarray
    at: float          # time.monotonic()
    sharpness: float


@dataclass
class LiveSession:
    alerts: AlertManager = field(default_factory=AlertManager)
    stats: SessionStats = field(default_factory=SessionStats)
    # Newest processed frame and what was detected in it: used to answer voice questions.
    latest_image: np.ndarray | None = None
    latest_image_at: float | None = None  # time.monotonic()
    latest_detections: list[Detection] = field(default_factory=list)
    recent_frames: deque[RecentFrame] = field(default_factory=lambda: deque(maxlen=RECENT_FRAMES))

    alerts_paused: bool = False
    urgent_alerts_only: bool = False  # "fewer alerts": skip warnings, keep close-obstacle alerts
    last_spoken: str | None = None  # for "repeat"
    last_quality_warning_at: float | None = None

    # Set by the WebSocket route: sends {"type": "capture", ...} to the phone.
    request_capture: Callable[[int, int], Awaitable[None]] | None = None

    _pending: tuple[int, bytes, float] | None = None
    _new_frame: asyncio.Event = field(default_factory=asyncio.Event)
    _stills: dict[int, asyncio.Future] = field(default_factory=dict)
    _capture_ids: itertools.count = field(default_factory=lambda: itertools.count(1))

    # ---------------------------------------------------------------- live frames

    def put_frame(self, frame_id: int, jpeg: bytes) -> None:
        self.stats.frames_received += 1
        if self._pending is not None:
            self.stats.frames_dropped += 1  # older frame was never processed: skip it
        self._pending = (frame_id, jpeg, time.perf_counter())
        self._new_frame.set()

    async def next_frame(self) -> tuple[int, bytes, float]:
        """Wait for and take the newest frame: (frame_id, jpeg, received_at)."""
        await self._new_frame.wait()
        self._new_frame.clear()
        frame, self._pending = self._pending, None
        assert frame is not None
        return frame

    def remember(self, image: np.ndarray, detections: list[Detection], sharpness: float) -> None:
        now = time.monotonic()
        self.latest_image = image
        self.latest_image_at = now
        self.latest_detections = detections
        self.recent_frames.append(RecentFrame(image, now, sharpness))

    def sharpest_recent_frame(self) -> np.ndarray | None:
        now = time.monotonic()
        fresh = [f for f in self.recent_frames if now - f.at <= RECENT_MAX_AGE_S]
        return max(fresh, key=lambda f: f.sharpness).image if fresh else None

    # ---------------------------------------------------------------- still photos

    async def capture_still(self, max_side: int, timeout_s: float) -> bytes | None:
        """Ask the phone for a larger photo and wait for it. None if it doesn't arrive in time."""
        if self.request_capture is None:
            return None
        capture_id = next(self._capture_ids)
        future = asyncio.get_running_loop().create_future()
        self._stills[capture_id] = future
        try:
            await self.request_capture(capture_id, max_side)
            return await asyncio.wait_for(future, timeout_s)
        except asyncio.TimeoutError:
            return None
        finally:
            self._stills.pop(capture_id, None)

    def put_still(self, capture_id: int, jpeg: bytes) -> None:
        self.stats.stills_received += 1
        future = self._stills.get(capture_id)
        if future is not None and not future.done():
            future.set_result(jpeg)
