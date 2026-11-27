"""Decide WHEN to speak. Detection runs several times a second; the user must not hear it all.

Rules:
- A new obstacle is announced once. It's announced again only if it gets closer
  (warning -> urgent), or after a cooldown if it's still there, or if it disappeared and came back.
- "Warning" obstacles must be seen in a few frames in a row first (filters one-frame mistakes).
  "Urgent" ones are announced immediately.
- At most one alert per frame, and warnings keep a minimum gap between them.
  Urgent alerts skip that gap: safety beats politeness.

State is tracked per label group ("person", "vehicle"), not per individual object. Boxes jump around
a lot when someone walks with a phone, so this is much more stable than tracking each box.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from app.core.response_builder import DISTANCE_PHRASES, ZONE_PHRASES, spoken_name
from app.live.obstacle import Level, Obstacle

# YOLO often flips between similar classes for the same object (a bus up close becomes a "truck").
# Labels in the same group share alert state, so one object isn't announced twice.
ALERT_GROUPS = {
    "car": "vehicle", "bus": "vehicle", "truck": "vehicle", "train": "vehicle",
    "bicycle": "two-wheeler", "motorcycle": "two-wheeler",
    "couch": "seat", "chair": "seat", "bench": "seat",
    "dog": "animal", "cat": "animal", "horse": "animal", "sheep": "animal", "cow": "animal",
}


def alert_key(label: str) -> str:
    return ALERT_GROUPS.get(label, label)


VIBRATION = {
    Level.URGENT: [200, 100, 200, 100, 200],  # three strong pulses
    Level.WARNING: [150],                      # one short pulse
}


@dataclass
class AlertConfig:
    cooldown_s: float = 6.0          # repeat the same obstacle at the same level after this long
    min_gap_s: float = 1.5           # minimum time between two warnings
    forget_after_s: float = 3.0      # unseen this long = gone; announce again if it returns
    warning_confirm_frames: int = 2  # frames in a row before a warning is spoken


@dataclass
class Alert:
    text: str
    level: Level
    label: str
    vibrate: list[int]


@dataclass
class _LabelState:
    last_seen: float
    consecutive_frames: int = 0
    last_alert_time: float | None = None
    last_alert_level: Level | None = None


@dataclass
class AlertManager:
    config: AlertConfig = field(default_factory=AlertConfig)
    clock: Callable[[], float] = time.monotonic
    _states: dict[str, _LabelState] = field(default_factory=dict)
    _last_alert_time: float | None = None

    def update(self, obstacles: list[Obstacle]) -> Alert | None:
        """Feed this frame's obstacles (sorted most important first). Returns an alert to speak, or None."""
        now = self.clock()

        # Most important obstacle per label group in this frame.
        current: dict[str, Obstacle] = {}
        for obs in obstacles:
            current.setdefault(alert_key(obs.label), obs)

        # Groups not in this frame: break their streak, forget them if gone long enough.
        for key in list(self._states):
            if key not in current:
                state = self._states[key]
                state.consecutive_frames = 0
                if now - state.last_seen > self.config.forget_after_s:
                    del self._states[key]

        candidates = []
        for key, obs in current.items():
            state = self._states.setdefault(key, _LabelState(last_seen=now))
            state.last_seen = now
            state.consecutive_frames += 1
            if self._should_announce(obs, state, now):
                candidates.append(obs)

        if not candidates:
            return None
        best = min(candidates, key=lambda o: o.priority)

        if best.level == Level.WARNING and self._last_alert_time is not None:
            if now - self._last_alert_time < self.config.min_gap_s:
                return None

        state = self._states[alert_key(best.label)]
        state.last_alert_time = now
        state.last_alert_level = best.level
        self._last_alert_time = now
        return Alert(
            text=format_alert(best),
            level=best.level,
            label=best.label,
            vibrate=VIBRATION[best.level],
        )

    def _should_announce(self, obs: Obstacle, state: _LabelState, now: float) -> bool:
        if obs.level == Level.WARNING and state.consecutive_frames < self.config.warning_confirm_frames:
            return False
        if state.last_alert_time is None:
            return True  # new obstacle
        if obs.level == Level.URGENT and state.last_alert_level == Level.WARNING:
            return True  # it got closer
        return now - state.last_alert_time >= self.config.cooldown_s


def format_alert(obs: Obstacle) -> str:
    """Short and direct: "Person ahead, close." """
    name = spoken_name(obs.label)
    return f"{name[0].upper() + name[1:]} {ZONE_PHRASES[obs.zone]}, {DISTANCE_PHRASES[obs.distance]}."
