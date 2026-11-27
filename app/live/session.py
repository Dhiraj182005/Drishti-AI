"""State for one connected phone.

Frames arrive faster than (or unevenly compared to) how fast we can process them. Instead of a
queue, which grows and adds lag, we keep a single "latest frame" slot: a new frame overwrites
an unprocessed old one. The processor always works on the newest view of the world.
"""

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np

from app.live.alert_manager import AlertManager
from app.skills.detection import Detection


@dataclass
class SessionStats:
    frames_received: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    alerts_sent: int = 0
    questions_answered: int = 0
    total_server_ms: float = 0.0

    @property
    def avg_server_ms(self) -> float:
        return self.total_server_ms / self.frames_processed if self.frames_processed else 0.0


@dataclass
class LiveSession:
    alerts: AlertManager = field(default_factory=AlertManager)
    stats: SessionStats = field(default_factory=SessionStats)
    # Newest processed frame and what was detected in it: used to answer voice questions.
    latest_image: np.ndarray | None = None
    latest_image_at: float | None = None  # time.monotonic()
    latest_detections: list[Detection] = field(default_factory=list)

    alerts_paused: bool = False
    last_spoken: str | None = None  # for "repeat"
    last_quality_warning_at: float | None = None

    _pending: tuple[int, bytes, float] | None = None
    _new_frame: asyncio.Event = field(default_factory=asyncio.Event)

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
