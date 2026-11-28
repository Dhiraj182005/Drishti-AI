"""Scene description and visual Q&A with a vision-language model: shared types + the Claude version.
(The free local version is in local_vision.py.)

The slow, smart path: only called when the user asks something (never per frame).
Anything that goes wrong raises `VisionError`, and the assistant falls back to the fast YOLO
description, so the user always hears an answer.
"""

import base64
import logging
import re
import time
from dataclasses import dataclass
from typing import Protocol

import anthropic

logger = logging.getLogger(__name__)

# Written for someone who is listening, not reading. Kept stable (no timestamps or per-request
# data) so it could be prompt-cached; at its current length it's below the minimum cacheable size,
# so caching wouldn't change anything yet.
SYSTEM_PROMPT = """\
You are Drishti, the eyes of a blind or low-vision person. They are holding their phone camera \
pointing forward and asked a question by voice. Your answer will be read aloud by a speech engine.

How to answer:
- Answer the question directly in 1 to 3 short sentences. No lists, no markdown, no emojis.
- Put safety first: if there is a hazard (steps, stairs, a drop, traffic, a wet floor, an open \
door edge, something at head height), mention it before anything else.
- Give directions relative to the person: ahead, slightly left, on your right, close, a few steps \
away. Never use image terms like "in the top left of the image" or "the photo shows".
- If something can't be seen clearly (dark, blurry, cut off), say so briefly and tell them how to \
point the camera, for example "move the phone a little to the left".
- If you are not sure, say so instead of guessing. Never invent details.
- Do not identify people by name or guess sensitive traits about them. You may describe what they \
are doing, their clothing, and where they are.
- If text is important to the question, read it briefly.
"""

FALLBACK_BETA = "server-side-fallback-2026-07-01"

_MARKDOWN = re.compile(r"[*_#`>]+|^\s*[-•]\s+", re.MULTILINE)


class VisionError(Exception):
    """The model couldn't answer (network, timeout, auth, rate limit, empty answer)."""


class VisionRefused(VisionError):
    """The model declined to answer this request."""


@dataclass(frozen=True)
class VisionAnswer:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class VisionModel(Protocol):
    """Anything that can answer a question about a photo: ClaudeVision, LocalVision, test fakes."""

    async def ask(self, jpeg: bytes, question: str, detector_hint: str | None = None) -> VisionAnswer: ...


def to_speech(text: str) -> str:
    """Remove markdown leftovers and squash whitespace so the speech engine reads it cleanly."""
    text = _MARKDOWN.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class ClaudeVision:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "low",
        timeout_s: float = 12.0,
        api_key: str | None = None,
    ):
        # One attempt only: a blind user is waiting. If it fails, the YOLO fallback answers instantly.
        kwargs = {"timeout": timeout_s, "max_retries": 0}
        if api_key:
            kwargs["api_key"] = api_key
        self.client = anthropic.AsyncAnthropic(**kwargs)
        self.model = model
        self.effort = effort

    async def ask(self, jpeg: bytes, question: str, detector_hint: str | None = None) -> VisionAnswer:
        prompt = f"Question: {question}"
        if detector_hint:
            prompt += f"\n\nAn object detector also reported (may be incomplete or wrong): {detector_hint}"

        started = time.perf_counter()
        try:
            response = await self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,  # a ceiling, not a target: the prompt keeps answers to 1-3 sentences
                system=SYSTEM_PROMPT,
                # Thinking is adaptive by default on this model; low effort keeps answers quick.
                output_config={"effort": self.effort},
                # If the model declines, the API retries on a suitable fallback model in the same call.
                betas=[FALLBACK_BETA],
                fallbacks="default",
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64.standard_b64encode(jpeg).decode("ascii"),
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }],
            )
        except anthropic.AuthenticationError as exc:
            raise VisionError("Anthropic API key is missing or invalid") from exc
        except anthropic.RateLimitError as exc:
            raise VisionError("Rate limited by the Anthropic API") from exc
        except anthropic.APITimeoutError as exc:
            raise VisionError("The vision model took too long") from exc
        except anthropic.APIConnectionError as exc:
            raise VisionError("Could not reach the Anthropic API") from exc
        except anthropic.APIStatusError as exc:
            raise VisionError(f"Anthropic API error {exc.status_code}") from exc

        latency_ms = (time.perf_counter() - started) * 1000
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None) if response.stop_details else None
            raise VisionRefused(f"Model declined (category: {category})")

        text = to_speech(" ".join(b.text for b in response.content if b.type == "text"))
        if not text:
            raise VisionError("The model returned no text")

        logger.info(
            "Vision answer from %s in %.0f ms (%d in / %d out tokens, request %s)",
            response.model, latency_ms, response.usage.input_tokens, response.usage.output_tokens,
            getattr(response, "_request_id", None),
        )
        return VisionAnswer(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=round(latency_ms, 1),
        )
