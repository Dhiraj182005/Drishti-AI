from app.core.response_builder import NOTHING_FOUND, describe_objects, pluralize
from app.core.spatial import Distance, LocatedObject, Zone, get_distance, get_zone, locate
from app.skills.detection import Detection


def box(label, x1, y1, x2, y2, conf=0.9):
    return Detection(label=label, confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2)


# ---------- zones ----------

def test_zones_split_image_into_five_strips():
    assert get_zone(0.05) == Zone.LEFT
    assert get_zone(0.30) == Zone.SLIGHTLY_LEFT
    assert get_zone(0.50) == Zone.AHEAD
    assert get_zone(0.70) == Zone.SLIGHTLY_RIGHT
    assert get_zone(0.95) == Zone.RIGHT
    assert get_zone(1.0) == Zone.RIGHT  # edge case: exactly at the border


# ---------- distance ----------

def test_big_object_is_near_small_is_far():
    assert get_distance(box("person", 0.3, 0.1, 0.6, 0.9)) == Distance.NEAR
    assert get_distance(box("person", 0.4, 0.4, 0.5, 0.75)) == Distance.MEDIUM
    assert get_distance(box("person", 0.45, 0.45, 0.48, 0.55)) == Distance.FAR


def test_small_objects_are_scaled_up():
    # A cup filling 20% of the frame is close; a person filling 20% is not.
    cup = box("cup", 0.4, 0.4, 0.55, 0.6)
    person = box("person", 0.4, 0.4, 0.55, 0.6)
    assert get_distance(cup) == Distance.NEAR
    assert get_distance(person) == Distance.FAR


# ---------- sentences ----------

def test_pluralize():
    assert pluralize("person") == "people"
    assert pluralize("chair") == "chairs"
    assert pluralize("bus") == "buses"
    assert pluralize("bench") == "benches"
    assert pluralize("wine glass") == "wine glasses"
    assert pluralize("traffic light") == "traffic lights"


def test_nothing_found():
    assert describe_objects([]) == NOTHING_FOUND


def test_single_object_sentence():
    sentence = describe_objects([LocatedObject("chair", Zone.SLIGHTLY_LEFT, Distance.NEAR, 0.9)])
    assert sentence == "A chair slightly to your left, close."


def test_article_an_for_vowels():
    sentence = describe_objects([LocatedObject("umbrella", Zone.AHEAD, Distance.FAR, 0.9)])
    assert sentence.startswith("An umbrella")


def test_duplicates_are_grouped():
    people = [LocatedObject("person", Zone.AHEAD, Distance.MEDIUM, 0.8) for _ in range(2)]
    assert describe_objects(people) == "Two people ahead, a few steps away."


def test_near_things_come_first():
    objects = [
        LocatedObject("tv", Zone.AHEAD, Distance.FAR, 0.99),
        LocatedObject("chair", Zone.RIGHT, Distance.NEAR, 0.6),
    ]
    assert describe_objects(objects).startswith("A chair on your right, close.")


def test_hazards_before_furniture_at_same_distance():
    objects = [
        LocatedObject("chair", Zone.AHEAD, Distance.MEDIUM, 0.9),
        LocatedObject("car", Zone.LEFT, Distance.MEDIUM, 0.7),
    ]
    assert describe_objects(objects).startswith("A car")


def test_long_lists_are_capped():
    objects = [
        LocatedObject(label, Zone.AHEAD, Distance.FAR, 0.9)
        for label in ["chair", "tv", "laptop", "book", "clock"]
    ]
    sentence = describe_objects(objects, max_items=3)
    assert sentence.endswith("And 2 more things.")


def test_locate_combines_zone_and_distance():
    obj = locate(box("person", 0.0, 0.1, 0.15, 0.9))
    assert obj.zone == Zone.LEFT
    assert obj.distance == Distance.NEAR
