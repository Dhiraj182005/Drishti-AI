"""Read text in an image (OCR) and turn it into something good to listen to.

- EasyOCR finds text blocks (supports English, Hindi, Marathi, ... via `ocr_languages`).
- Blocks are put in natural reading order: top-to-bottom lines, left-to-right within a line.
- The answer tells the user how to get a better picture: text cut off at an edge, no text found.
"""

import logging
import re
import threading
import time
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

MIN_CONFIDENCE = 0.3        # drop blocks below this (mostly noise)
UNSURE_CONFIDENCE = 0.6     # average below this -> "I'm not sure, but..."
EDGE_MARGIN = 0.02          # text this close to the frame edge is probably cut off
MAX_SPOKEN_WORDS = 60       # long documents: read the start, say there's more


@dataclass(frozen=True)
class TextBlock:
    text: str
    confidence: float
    # Normalized box (0..1)
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def height(self) -> float:
        return self.y2 - self.y1


class TextReader:
    """Wraps EasyOCR. Loading takes a few seconds and downloads models on first use."""

    def __init__(self, languages: list[str], gpu: bool = False):
        import easyocr  # imported here so the app can start without it in tests

        start = time.perf_counter()
        self.reader = easyocr.Reader(languages, gpu=gpu, verbose=False)
        self._lock = threading.Lock()  # one shared model; not safe to call from two threads at once
        logger.info("Loaded OCR (%s) in %.1fs", ",".join(languages), time.perf_counter() - start)

    def read(self, image: np.ndarray) -> list[TextBlock]:
        h, w = image.shape[:2]
        with self._lock:
            results = self.reader.readtext(image, detail=1, paragraph=False)

        blocks = []
        for points, text, confidence in results:
            text = fix_digit_confusions(text.strip())
            if confidence < MIN_CONFIDENCE or not any(ch.isalnum() for ch in text):
                continue
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            blocks.append(TextBlock(
                text=text, confidence=round(float(confidence), 3),
                x1=min(xs) / w, y1=min(ys) / h, x2=max(xs) / w, y2=max(ys) / h,
            ))
        return blocks


# ---------------------------------------------------------------- clean-up

# Letters OCR often confuses with digits, only fixed when touching a digit: "1Opm" -> "10pm",
# "2O24" -> "2024", "l5" -> "15". Plain words ("Open", "Hello") are left alone.
_DIGIT_LOOKALIKES = {"O": "0", "o": "0", "l": "1", "I": "1"}
_LOOKALIKE_NEXT_TO_DIGIT = re.compile(r"(?<=\d)[OolI]|[OolI](?=\d)")


def fix_digit_confusions(text: str) -> str:
    return _LOOKALIKE_NEXT_TO_DIGIT.sub(lambda m: _DIGIT_LOOKALIKES[m.group()], text)


# ---------------------------------------------------------------- reading order + spoken answer

def group_into_lines(blocks: list[TextBlock]) -> list[list[TextBlock]]:
    """Blocks whose vertical centres are close belong to the same line."""
    lines: list[list[TextBlock]] = []
    for block in sorted(blocks, key=lambda b: b.center_y):
        if lines:
            line = lines[-1]
            line_center = sum(b.center_y for b in line) / len(line)
            line_height = sum(b.height for b in line) / len(line)
            if abs(block.center_y - line_center) < 0.5 * max(line_height, block.height):
                line.append(block)
                continue
        lines.append([block])
    return [sorted(line, key=lambda b: b.x1) for line in lines]


def reading_order_text(blocks: list[TextBlock]) -> list[str]:
    return [" ".join(b.text for b in line) for line in group_into_lines(blocks)]


def cut_off_hint(blocks: list[TextBlock]) -> str | None:
    sides = []
    if any(b.x1 < EDGE_MARGIN for b in blocks):
        sides.append("left")
    if any(b.x2 > 1 - EDGE_MARGIN for b in blocks):
        sides.append("right")
    if any(b.y1 < EDGE_MARGIN for b in blocks):
        sides.append("top")
    if any(b.y2 > 1 - EDGE_MARGIN for b in blocks):
        sides.append("bottom")
    if not sides:
        return None
    return f"Some text is cut off at the {' and '.join(sides)}. Move the phone back a little."


def compose_reading(blocks: list[TextBlock], image_blurry: bool = False) -> str:
    """The full spoken answer for "read this"."""
    if not blocks:
        if image_blurry:
            return "I can't read anything. The picture is blurry. Hold the phone still and try again."
        return "I don't see any text. Point the camera at the text and move a little closer."

    lines = reading_order_text(blocks)
    words = " ".join(lines).split()
    # Join lines with ". " so the speech engine pauses between them (unless already punctuated).
    spoken = ""
    for line in lines:
        spoken += line if not spoken else ("" if spoken[-1] in ".!?:;," else ".") + " " + line
    if len(words) > MAX_SPOKEN_WORDS:
        spoken = " ".join(spoken.split()[:MAX_SPOKEN_WORDS]) + "... There's more text."

    avg_conf = sum(b.confidence for b in blocks) / len(blocks)
    prefix = "I'm not sure, but it might say: " if avg_conf < UNSURE_CONFIDENCE else "It says: "
    answer = prefix + spoken
    if not answer.endswith((".", "!", "?")):
        answer += "."

    hint = cut_off_hint(blocks)
    return f"{answer} {hint}" if hint else answer
