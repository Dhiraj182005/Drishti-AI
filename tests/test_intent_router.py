import pytest

from app.core.intent_router import Intent, IntentRouter, extract_object, normalize, route_by_rules


@pytest.fixture
def rules_router():
    return IntentRouter(model_path=None)  # keyword rules only: deterministic


@pytest.mark.parametrize("text, intent", [
    ("pause", Intent.PAUSE),
    ("Be quiet.", Intent.PAUSE),
    ("resume", Intent.RESUME),
    ("say that again", Intent.REPEAT),
    ("repeat", Intent.REPEAT),
    ("help", Intent.HELP),
    ("what can you do", Intent.HELP),
])
def test_control_commands(rules_router, text, intent):
    assert rules_router.route(text).intent == intent


@pytest.mark.parametrize("text, intent", [
    ("what's in front of me", Intent.DESCRIBE_SCENE),
    ("describe my surroundings", Intent.DESCRIBE_SCENE),
    ("read this", Intent.READ_TEXT),
    ("what is written here", Intent.READ_TEXT),
    ("how much money is this", Intent.CURRENCY),
    ("is this a 500 rupee note", Intent.CURRENCY),
    ("what colour is this shirt", Intent.ASK_QUESTION),
])
def test_visual_intents_by_rules(rules_router, text, intent):
    assert rules_router.route(text).intent == intent


def test_find_object_extracts_target(rules_router):
    result = rules_router.route("Is there a chair in front of me?")
    assert result.intent == Intent.FIND_OBJECT
    assert result.target == "chair"


@pytest.mark.parametrize("text, label", [
    ("where is my phone", "cell phone"),
    ("any people ahead", "person"),
    ("find the table", "dining table"),
    ("is there a sofa", "couch"),
    ("where is the water bottle", "bottle"),   # longer phrase wins
    ("is there a door", None),                 # not something the detector knows
])
def test_extract_object(text, label):
    assert extract_object(text) == label


def test_normalize_strips_punctuation_and_case():
    assert normalize("  What's   IN front, of me?! ") == "what's in front of me"


def test_control_commands_must_match_whole_sentence():
    # "pause" inside a longer sentence isn't a command.
    assert route_by_rules("what does the pause button say") .intent == Intent.READ_TEXT


def test_empty_text_gives_help(rules_router):
    assert rules_router.route("   ").intent == Intent.HELP


def test_unknown_question_falls_back_to_ask(rules_router):
    result = rules_router.route("hmm what about that")
    assert result.intent == Intent.ASK_QUESTION


def test_trained_model_is_used_when_rules_dont_match(tmp_path):
    """Train a tiny model on the real data and check the router uses it."""
    import joblib

    from ml.intent_data import build_train
    from ml.train_intent import build_model

    train = build_train()
    model = build_model().fit([normalize(t) for t, _ in train], [y for _, y in train])
    path = tmp_path / "intent.joblib"
    joblib.dump(model, path)

    router = IntentRouter(str(path))
    # No keyword rule covers this phrasing; the model should know it's a currency question.
    result = router.route("what denomination is it")
    assert result.source == "model"
    assert result.intent == Intent.CURRENCY


@pytest.mark.parametrize("text", [
    "is it safe to walk forward", "can i cross the road", "is the path clear",
    "is anything in my way", "what is blocking me",
])
def test_path_check_questions(rules_router, text):
    assert rules_router.route(text).intent == Intent.PATH_CHECK
