"""Turn bounding boxes into human directions: where is it (zone) and how close (distance).

Distance here is a *heuristic* based on how much of the frame the object fills.
It's good enough for "close / a few steps / far". A depth model can replace it later.
"""

from dataclasses import dataclass
from enum import Enum

from app.skills.detection import Detection


class Zone(str, Enum):
    LEFT = "left"
    SLIGHTLY_LEFT = "slightly_left"
    AHEAD = "ahead"
    SLIGHTLY_RIGHT = "slightly_right"
    RIGHT = "right"


class Distance(str, Enum):
    NEAR = "near"
    MEDIUM = "medium"
    FAR = "far"


# 5 equal vertical strips across the image, left to right.
_ZONES = [Zone.LEFT, Zone.SLIGHTLY_LEFT, Zone.AHEAD, Zone.SLIGHTLY_RIGHT, Zone.RIGHT]

# Fraction of the frame (largest of height/width) the object must fill.
NEAR_SIZE = 0.55
MEDIUM_SIZE = 0.25

# Small things look small even when close, so scale them up before comparing.
_SMALL_OBJECT_SCALE = {
    "cup": 3.0, "bottle": 2.5, "cell phone": 3.0, "remote": 3.0, "mouse": 3.0,
    "book": 2.0, "laptop": 1.5, "keyboard": 1.5, "clock": 2.0, "vase": 2.0,
    "bowl": 2.5, "scissors": 3.0, "toothbrush": 3.0, "spoon": 3.0, "fork": 3.0,
    "knife": 3.0, "wine glass": 3.0, "handbag": 1.8, "backpack": 1.5,
    "potted plant": 1.5, "fire hydrant": 1.5, "stop sign": 2.0, "traffic light": 2.0,
}

# Things that matter more for a person walking: mention them first.
HAZARD_LABELS = {
    "car", "bus", "truck", "motorcycle", "bicycle", "train",
    "dog", "horse", "cow", "fire hydrant", "bench",
}


@dataclass(frozen=True)
class LocatedObject:
    label: str
    zone: Zone
    distance: Distance
    confidence: float


def get_zone(center_x: float) -> Zone:
    index = min(int(center_x * len(_ZONES)), len(_ZONES) - 1)
    return _ZONES[max(index, 0)]


def get_distance(det: Detection) -> Distance:
    size = max(det.height, det.width) * _SMALL_OBJECT_SCALE.get(det.label, 1.0)
    if size >= NEAR_SIZE:
        return Distance.NEAR
    if size >= MEDIUM_SIZE:
        return Distance.MEDIUM
    return Distance.FAR


def locate(det: Detection) -> LocatedObject:
    return LocatedObject(
        label=det.label,
        zone=get_zone(det.center_x),
        distance=get_distance(det),
        confidence=det.confidence,
    )
