"""Decide what the user wants from what they said.

Two layers:
1. Rules: exact control commands ("pause", "repeat") and strong keywords ("read", "rupee").
   Fast, predictable, easy to debug.
2. ML classifier (optional, trained by `python -m ml.train_intent`): handles the many ways people
   phrase visual questions. Uses character n-grams, so it tolerates speech-recognition typos.

If the classifier isn't trained or isn't confident, the keyword rules decide.
"""

import logging
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)


class Intent(str, Enum):
    DESCRIBE_SCENE = "describe_scene"  # "What's in front of me?"
    FIND_OBJECT = "find_object"        # "Is there a chair?" / "Where is my bag?"
    READ_TEXT = "read_text"            # "Read this" / "What is written here?"
    CURRENCY = "currency"              # "How much is this note?"
    ASK_QUESTION = "ask_question"      # anything else about the view: "Is the door open?"
    PATH_CHECK = "path_check"          # "Is it safe to walk forward?" - answered by the obstacle detector
    # Control commands (rules only)
    PAUSE = "pause"
    RESUME = "resume"
    REPEAT = "repeat"
    HELP = "help"
    SPEAK_FASTER = "speak_faster"
    SPEAK_SLOWER = "speak_slower"
    FEWER_ALERTS = "fewer_alerts"      # only urgent (close) obstacles
    MORE_ALERTS = "more_alerts"        # back to all obstacle alerts


@dataclass(frozen=True)
class IntentResult:
    intent: Intent
    confidence: float
    source: str                      # "rules" or "model"
    target: str | None = None        # COCO label for FIND_OBJECT, e.g. "chair"


# ---------------------------------------------------------------- object names

# Spoken words -> COCO labels the detector knows. Longer phrases are matched first.
OBJECT_SYNONYMS = {
    "person": "person", "people": "person", "man": "person", "woman": "person", "someone": "person",
    "anyone": "person", "anybody": "person", "somebody": "person", "child": "person", "kid": "person",
    "chair": "chair", "chairs": "chair", "seat": "chair",
    "sofa": "couch", "couch": "couch",
    "table": "dining table", "dining table": "dining table",
    "bed": "bed", "toilet": "toilet", "sink": "sink",
    "tv": "tv", "television": "tv",
    "laptop": "laptop", "computer": "laptop",
    "phone": "cell phone", "mobile": "cell phone", "cell phone": "cell phone", "cellphone": "cell phone",
    "bottle": "bottle", "water bottle": "bottle",
    "cup": "cup", "mug": "cup", "glass": "wine glass",
    "bag": "handbag", "handbag": "handbag", "purse": "handbag", "backpack": "backpack",
    "suitcase": "suitcase", "luggage": "suitcase",
    "umbrella": "umbrella", "book": "book", "clock": "clock", "keyboard": "keyboard",
    "mouse": "mouse", "remote": "remote", "scissors": "scissors", "bowl": "bowl",
    "car": "car", "cars": "car", "bus": "bus", "truck": "truck", "train": "train",
    "bike": "bicycle", "bicycle": "bicycle", "cycle": "bicycle",
    "motorbike": "motorcycle", "motorcycle": "motorcycle", "scooter": "motorcycle",
    "dog": "dog", "cat": "cat", "cow": "cow",
    "traffic light": "traffic light", "signal": "traffic light",
    "bench": "bench", "plant": "potted plant", "fridge": "refrigerator", "refrigerator": "refrigerator",
}

_OBJECT_PATTERN = re.compile(
    r"\b(" + "|".join(sorted((re.escape(k) for k in OBJECT_SYNONYMS), key=len, reverse=True)) + r")\b"
)


def extract_object(text: str) -> str | None:
    """Return the COCO label mentioned in the text, if any."""
    match = _OBJECT_PATTERN.search(normalize(text))
    return OBJECT_SYNONYMS[match.group(1)] if match else None


# ---------------------------------------------------------------- rules

_CONTROL_RULES = [
    (Intent.PAUSE, re.compile(r"^(pause|stop alerts?|be quiet|quiet|mute|silence|stop talking)$")),
    (Intent.RESUME, re.compile(r"^(resume|start( alerts?)?|unmute|continue|start again)$")),
    (Intent.REPEAT, re.compile(r"^(repeat|say (that|it) again|again|what did you say|pardon|come again)$")),
    (Intent.HELP, re.compile(r"^(help|what can you do|how do i use (this|you)|commands)$")),
    (Intent.SPEAK_FASTER, re.compile(r"^((speak|talk|go) faster|faster|speed up)( please)?$")),
    (Intent.SPEAK_SLOWER, re.compile(r"^((speak|talk|go) slower|slower|slow down)( please)?$")),
    (Intent.FEWER_ALERTS, re.compile(
        r"^((fewer|less) (alerts|warnings)|only (urgent|important|close) (alerts|warnings|things)|"
        r"urgent only|too many (alerts|warnings))( please)?$"
    )),
    (Intent.MORE_ALERTS, re.compile(r"^((more|all) (alerts|warnings)|warn me about everything)( please)?$")),
]

_KEYWORD_RULES = [
    (Intent.CURRENCY, re.compile(r"\b(money|rupees?|rs|notes?|currency|cash|how much is this)\b")),
    (Intent.READ_TEXT, re.compile(
        r"\b(read|written|writing|text|says?|label|sign|board|letters?|words?|menu|name of)\b"
    )),
    (Intent.DESCRIBE_SCENE, re.compile(
        r"\b(around me|in front of me|front|describe|surroundings|where am i|what do you see|"
        r"what can you see|what is here|what's here|look around|scene)\b"
    )),
]

# Safety questions about the way ahead. Answered from measured obstacles, never by a guessing model.
_PATH_PATTERN = re.compile(
    r"\b(safe to (walk|go|move|cross|step)|can i (walk|go|move|cross|step)|"
    r"(is|are) (the )?(way|path|road|street) (clear|free|safe|blocked)|clear (way|path)|"
    r"anything in (my|the) (way|path)|something in (my|the) (way|path)|blocking (my|the) (way|path)|"
    r"(is|what's|what is) blocking)\b"
)

_FIND_PATTERN = re.compile(r"\b(is there|are there|where is|where are|where's|find|any|see a|see an|see my)\b")


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def route_by_rules(text: str) -> IntentResult | None:
    """Control commands and strong keywords. None if nothing matched."""
    t = normalize(text)
    for intent, pattern in _CONTROL_RULES:
        if pattern.match(t):
            return IntentResult(intent, 1.0, "rules")

    if _PATH_PATTERN.search(t):
        return IntentResult(Intent.PATH_CHECK, 0.9, "rules")

    # "Is there a chair?" -> find. Checked before "describe" so "is there a chair in front of me" is a find.
    target = extract_object(t)
    if target and _FIND_PATTERN.search(t):
        return IntentResult(Intent.FIND_OBJECT, 0.9, "rules", target)

    for intent, pattern in _KEYWORD_RULES:
        if pattern.search(t):
            return IntentResult(intent, 0.8, "rules")
    return None


# ---------------------------------------------------------------- router

class IntentRouter:
    def __init__(self, model_path: str | None = None, min_model_confidence: float = 0.4):
        self.model = None
        self.min_model_confidence = min_model_confidence
        if model_path and Path(model_path).exists():
            import joblib

            self.model = joblib.load(model_path)
            logger.info("Loaded intent classifier from %s", model_path)
        else:
            logger.info("No intent classifier found; using keyword rules only")

    def route(self, text: str) -> IntentResult:
        t = normalize(text)
        if not t:
            return IntentResult(Intent.HELP, 1.0, "rules")

        # Precise rules first (commands, strong keywords); the model covers phrasings rules miss.
        # Measured on the hand-written test set: rules 87.5%, model 87.5%, rules-then-model 95%.
        rules = route_by_rules(t)
        if rules:
            return rules

        if self.model is not None:
            probs = self.model.predict_proba([t])[0]
            best = probs.argmax()
            intent, confidence = Intent(self.model.classes_[best]), float(probs[best])
            if confidence >= self.min_model_confidence:
                target = extract_object(t)
                if intent == Intent.FIND_OBJECT and target is None:
                    intent = Intent.ASK_QUESTION  # "where is the door?" - not something YOLO knows
                return IntentResult(intent, round(confidence, 3), "model", target)

        # Unknown phrasing about the view: treat as a free-form visual question.
        return IntentResult(Intent.ASK_QUESTION, 0.3, "rules")
