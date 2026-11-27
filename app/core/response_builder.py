"""Turn located objects into a short sentence that sounds natural when spoken aloud.

Rules (from the design rules in PROJECT_PLAN.md):
- most important first: near before far, ahead before sides, hazards before furniture
- group duplicates: "Two people ahead" instead of "person, person"
- say at most a few things; mention how many more were left out
"""

from collections import Counter

from app.core.spatial import HAZARD_LABELS, Distance, LocatedObject, Zone

ZONE_PHRASES = {
    Zone.LEFT: "on your left",
    Zone.SLIGHTLY_LEFT: "slightly to your left",
    Zone.AHEAD: "ahead",
    Zone.SLIGHTLY_RIGHT: "slightly to your right",
    Zone.RIGHT: "on your right",
}

DISTANCE_PHRASES = {
    Distance.NEAR: "close",
    Distance.MEDIUM: "a few steps away",
    Distance.FAR: "far",
}

_DISTANCE_RANK = {Distance.NEAR: 0, Distance.MEDIUM: 1, Distance.FAR: 2}
_ZONE_RANK = {
    Zone.AHEAD: 0, Zone.SLIGHTLY_LEFT: 1, Zone.SLIGHTLY_RIGHT: 1, Zone.LEFT: 2, Zone.RIGHT: 2,
}

_NUMBER_WORDS = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}

_IRREGULAR_PLURALS = {
    "person": "people", "mouse": "mice", "knife": "knives", "sheep": "sheep",
    "skis": "skis", "scissors": "scissors", "skateboard": "skateboards",
}

NOTHING_FOUND = "I don't see anything I recognize."

# How to say detector (COCO) labels out loud.
SPOKEN_NAMES = {
    "dining table": "table", "cell phone": "phone", "handbag": "bag", "potted plant": "plant",
    "tv": "TV", "motorcycle": "motorbike", "wine glass": "glass", "sports ball": "ball",
}


def spoken_name(label: str) -> str:
    return SPOKEN_NAMES.get(label, label)


def pluralize(label: str) -> str:
    if label in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[label]
    # Multi-word labels ("wine glass", "traffic light"): pluralize the last word.
    *head, last = label.split(" ")
    last = _IRREGULAR_PLURALS.get(last) or (
        last + "es" if last.endswith(("s", "x", "ch", "sh")) else last + "s"
    )
    return " ".join([*head, last])


def _with_count(label: str, count: int) -> str:
    label = spoken_name(label)
    if count == 1:
        article = "An" if label[0] in "aeiou" else "A"
        return f"{article} {label}"
    number = _NUMBER_WORDS.get(count, str(count))
    return f"{number} {pluralize(label)}"


def _priority(obj: LocatedObject) -> tuple:
    return (
        _DISTANCE_RANK[obj.distance],
        0 if obj.label in HAZARD_LABELS else 1,
        _ZONE_RANK[obj.zone],
        -obj.confidence,
    )


def describe_objects(objects: list[LocatedObject], max_items: int = 3) -> str:
    """e.g. "A chair slightly to your left, close. Two people ahead, a few steps away." """
    if not objects:
        return NOTHING_FOUND

    # Group identical (label, zone, distance), keeping the best-priority member to sort by.
    counts = Counter((o.label, o.zone, o.distance) for o in objects)
    best: dict[tuple, LocatedObject] = {}
    for o in sorted(objects, key=_priority):
        best.setdefault((o.label, o.zone, o.distance), o)

    groups = sorted(best.items(), key=lambda item: _priority(item[1]))
    sentences = []
    for (label, zone, distance), _ in groups[:max_items]:
        count = counts[(label, zone, distance)]
        sentences.append(
            f"{_with_count(label, count)} {ZONE_PHRASES[zone]}, {DISTANCE_PHRASES[distance]}."
        )

    remaining = sum(counts[key] for key, _ in groups[max_items:])
    if remaining:
        sentences.append(f"And {remaining} more {'thing' if remaining == 1 else 'things'}.")
    return " ".join(sentences)
