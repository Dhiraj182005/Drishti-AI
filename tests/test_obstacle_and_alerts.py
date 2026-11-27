from app.core.spatial import Distance, Zone
from app.live.alert_manager import AlertConfig, AlertManager, format_alert
from app.live.obstacle import Level, Obstacle, find_obstacles, in_walking_path
from app.skills.detection import Detection


def det(label, x1, y1, x2, y2, conf=0.9):
    return Detection(label=label, confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2)


# ---------------------------------------------------------------- walking path

def test_person_in_middle_is_in_path():
    assert in_walking_path(det("person", 0.45, 0.1, 0.55, 0.9))


def test_person_at_far_edge_is_not_in_path():
    assert not in_walking_path(det("person", 0.0, 0.1, 0.15, 0.9))


def test_wide_table_spanning_the_middle_is_in_path():
    # Centre is at 0.3 (slightly left) but it covers a big part of the corridor.
    assert in_walking_path(det("dining table", 0.0, 0.5, 0.6, 1.0))


# ---------------------------------------------------------------- find_obstacles

def test_close_person_ahead_is_urgent():
    [obs] = find_obstacles([det("person", 0.35, 0.05, 0.65, 0.95)])
    assert obs.level == Level.URGENT
    assert obs.zone == Zone.AHEAD


def test_medium_distance_is_warning():
    [obs] = find_obstacles([det("chair", 0.4, 0.5, 0.6, 0.85)])
    assert obs.level == Level.WARNING


def test_far_objects_and_non_obstacles_are_ignored():
    detections = [
        det("person", 0.48, 0.45, 0.52, 0.55),  # far away
        det("cup", 0.3, 0.3, 0.7, 0.9),          # not an obstacle class
        det("person", 0.0, 0.0, 0.1, 0.9),       # close but off to the side
    ]
    assert find_obstacles(detections) == []


def test_obstacles_sorted_urgent_first():
    obstacles = find_obstacles([
        det("chair", 0.4, 0.5, 0.6, 0.85),       # warning
        det("person", 0.35, 0.05, 0.65, 0.95),   # urgent
    ])
    assert [o.label for o in obstacles] == ["person", "chair"]


# ---------------------------------------------------------------- alert manager

class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def obstacle(label="person", level=Level.URGENT, zone=Zone.AHEAD):
    distance = Distance.NEAR if level == Level.URGENT else Distance.MEDIUM
    return Obstacle(label=label, zone=zone, distance=distance, level=level, size=0.7, confidence=0.9)


def make_manager(**config):
    clock = FakeClock()
    return AlertManager(config=AlertConfig(**config), clock=clock), clock


def test_urgent_obstacle_is_announced_immediately():
    manager, _ = make_manager()
    alert = manager.update([obstacle()])
    assert alert is not None
    assert alert.text == "Person ahead, close."
    assert alert.level == Level.URGENT
    assert len(alert.vibrate) > 1


def test_same_obstacle_is_not_repeated_every_frame():
    manager, clock = make_manager(cooldown_s=6)
    assert manager.update([obstacle()])
    for _ in range(10):  # 10 frames over ~3 seconds
        clock.advance(0.3)
        assert manager.update([obstacle()]) is None


def test_repeated_after_cooldown_if_still_there():
    manager, clock = make_manager(cooldown_s=6)
    manager.update([obstacle()])
    clock.advance(6.1)
    assert manager.update([obstacle()]) is not None


def test_warning_needs_confirmation_frames():
    manager, clock = make_manager(warning_confirm_frames=2)
    assert manager.update([obstacle(level=Level.WARNING)]) is None   # 1st frame: could be noise
    clock.advance(0.3)
    assert manager.update([obstacle(level=Level.WARNING)]) is not None  # 2nd frame: confirmed


def test_escalation_from_warning_to_urgent_is_announced():
    manager, clock = make_manager(warning_confirm_frames=1)
    assert manager.update([obstacle(level=Level.WARNING)])
    clock.advance(0.3)
    alert = manager.update([obstacle(level=Level.URGENT)])
    assert alert is not None and alert.level == Level.URGENT


def test_obstacle_that_leaves_and_returns_is_announced_again():
    manager, clock = make_manager(forget_after_s=3, cooldown_s=60)
    manager.update([obstacle()])
    clock.advance(1)
    manager.update([])          # gone...
    clock.advance(3)
    manager.update([])          # ...long enough to be forgotten
    clock.advance(0.3)
    assert manager.update([obstacle()]) is not None


def test_brief_disappearance_does_not_cause_repeat():
    manager, clock = make_manager(forget_after_s=3, cooldown_s=60)
    manager.update([obstacle()])
    clock.advance(0.3)
    manager.update([])          # missed for one frame (detector flicker)
    clock.advance(0.3)
    assert manager.update([obstacle()]) is None


def test_warnings_keep_a_minimum_gap_but_urgent_does_not():
    manager, clock = make_manager(min_gap_s=1.5, warning_confirm_frames=1)
    assert manager.update([obstacle("chair", Level.WARNING)])
    clock.advance(0.3)
    assert manager.update([obstacle("bench", Level.WARNING)]) is None   # too soon after last alert
    clock.advance(0.3)
    assert manager.update([obstacle("car", Level.URGENT)]) is not None  # urgent skips the gap


def test_one_alert_per_frame_most_important_first():
    manager, _ = make_manager(warning_confirm_frames=1)
    alert = manager.update([obstacle("person", Level.URGENT), obstacle("chair", Level.WARNING)])
    assert alert.label == "person"


def test_similar_labels_share_state():
    # Same bus, YOLO calls it "truck" on the next frame: don't announce it twice.
    manager, clock = make_manager()
    assert manager.update([obstacle("bus")])
    clock.advance(0.3)
    assert manager.update([obstacle("truck")]) is None


def test_format_alert():
    assert format_alert(obstacle("dining table", zone=Zone.SLIGHTLY_LEFT)) == (
        "Table slightly to your left, close."
    )
