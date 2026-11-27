"""Decide which detected objects are *obstacles*: things in the user's walking path that are close.

The walking path is a vertical corridor in the middle of the frame (the phone is held at chest
height, pointing forward). An object counts as "in the path" if it overlaps that corridor enough,
so a wide table that spans the middle is caught even if its centre is off to one side.
"""

from dataclasses import dataclass
from enum import Enum

from app.core.spatial import HAZARD_LABELS, Distance, Zone, get_distance, get_zone
from app.skills.detection import Detection

# Central corridor, as fractions of image width.
PATH_LEFT = 0.30
PATH_RIGHT = 0.70
# In the path if the box covers this much of the corridor ...
MIN_CORRIDOR_COVERAGE = 0.25
# ... or this much of the box is inside the corridor (narrow things like a person or pole).
MIN_BOX_INSIDE = 0.5

# COCO classes that can physically block someone walking. Small held items (cups, phones, ...)
# and things that are usually high up (traffic lights, TVs on walls) are not obstacles.
OBSTACLE_LABELS = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "train",
    "dog", "cat", "horse", "sheep", "cow",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "suitcase", "refrigerator", "oven", "sink", "backpack", "umbrella",
}


class Level(str, Enum):
    URGENT = "urgent"    # close and in the path: interrupt and warn now
    WARNING = "warning"  # a few steps away in the path: heads-up


@dataclass(frozen=True)
class Obstacle:
    label: str
    zone: Zone
    distance: Distance
    level: Level
    size: float          # how much of the frame it fills (bigger = closer)
    confidence: float

    @property
    def priority(self) -> tuple:
        """Smaller sorts first: urgent, then hazards (vehicles, animals), then bigger/closer."""
        return (
            0 if self.level == Level.URGENT else 1,
            0 if self.label in HAZARD_LABELS else 1,
            -self.size,
        )


def in_walking_path(det: Detection) -> bool:
    overlap = max(0.0, min(det.x2, PATH_RIGHT) - max(det.x1, PATH_LEFT))
    corridor_coverage = overlap / (PATH_RIGHT - PATH_LEFT)
    box_inside = overlap / det.width if det.width > 0 else 0.0
    return corridor_coverage >= MIN_CORRIDOR_COVERAGE or box_inside >= MIN_BOX_INSIDE


def find_obstacles(detections: list[Detection]) -> list[Obstacle]:
    """Obstacles sorted most important first. Far objects are ignored."""
    obstacles = []
    for det in detections:
        if det.label not in OBSTACLE_LABELS or not in_walking_path(det):
            continue
        distance = get_distance(det)
        if distance == Distance.FAR:
            continue
        obstacles.append(
            Obstacle(
                label=det.label,
                zone=get_zone(det.center_x),
                distance=distance,
                level=Level.URGENT if distance == Distance.NEAR else Level.WARNING,
                size=max(det.width, det.height),
                confidence=det.confidence,
            )
        )
    return sorted(obstacles, key=lambda o: o.priority)
