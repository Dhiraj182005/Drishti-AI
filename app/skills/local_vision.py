"""Free, offline scene description and visual Q&A with a small open-source model (SmolVLM2).

Runs on this machine with PyTorch: no API key, no cost, photos never leave the computer.
Measured on a laptop CPU (SmolVLM2-500M, float32): ~1.5-4 s per answer.

Speed tricks (measured):
- do_image_splitting=False: SmolVLM normally cuts the image into many tiles (~880 prompt tokens).
  One tile (~85 tokens) is ~5x faster and still good enough for "what's in front of me".
- float32, not bfloat16: on this CPU bfloat16 was ~6x slower (no fast bf16 instructions).
- A warm-up generation at startup, so the first user question isn't the slow one.
"""

import asyncio
import io
import logging
import re
import threading
import time

from PIL import Image

from app.skills.scene import VisionAnswer, VisionError, to_speech

logger = logging.getLogger(__name__)

# Small models follow short, concrete instructions best. Long system prompts get ignored or echoed.
# Note: an earlier version said "a blind person who is holding a phone camera", and the model
# answered in the first person ("I'm holding a phone camera and looking at..."). Keep it about the view.
INSTRUCTION = (
    "Describe the camera view for a blind listener. "
    "Answer in one or two short, complete sentences about what is visible. "
    "If there is any danger, such as stairs, traffic or an obstacle, mention it first. "
    "Say where things are using left, right or ahead."
)

_IMAGE_TALK = re.compile(r"^(the|this|in the) (image|picture|photo)( shows| depicts|,)?\s*", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def clean_answer(text: str, max_sentences: int = 3) -> str:
    """Make small-model output good to listen to: no "The image shows", at most a few sentences."""
    text = to_speech(text)
    text = _IMAGE_TALK.sub("", text).strip()
    sentences = [s for s in _SENTENCE_END.split(text) if s]
    text = " ".join(sentences[:max_sentences])
    if text and text[-1] not in ".!?":
        text += "."
    return text[:1].upper() + text[1:]


def build_prompt(question: str) -> str:
    # The YOLO hint is deliberately NOT included: tested on sample photos, it didn't improve the
    # small model's answers and sometimes made descriptions shorter. (Claude does use it.)
    return f"{INSTRUCTION}\nQuestion: {question}"


class LocalVision:
    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        max_new_tokens: int = 60,
        timeout_s: float = 12.0,
        warm_up: bool = True,
    ):
        import torch  # imported here so the app (and tests) can start without loading the model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        started = time.perf_counter()
        self.torch = torch
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.timeout_s = timeout_s
        self.processor = AutoProcessor.from_pretrained(model_id, do_image_splitting=False)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float32).eval()
        self._lock = threading.Lock()  # one shared model; generate() isn't safe to run twice at once
        if warm_up:
            self._generate(Image.new("RGB", (256, 256), "gray"), "Describe this.", max_new_tokens=4)
        logger.info("Loaded local vision model %s in %.1fs", model_id, time.perf_counter() - started)

    def _generate(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        with self._lock, self.torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=1.1
            )
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

    async def ask(self, jpeg: bytes, question: str, detector_hint: str | None = None) -> VisionAnswer:
        try:
            image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        except OSError as exc:
            raise VisionError("Could not read the image") from exc

        started = time.perf_counter()
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(self._generate, image, build_prompt(question), self.max_new_tokens),
                self.timeout_s,
            )
        except asyncio.TimeoutError as exc:
            raise VisionError("The local vision model took too long") from exc
        except RuntimeError as exc:  # e.g. out of memory
            raise VisionError(f"Local vision model failed: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000
        text = clean_answer(raw)
        if not text:
            raise VisionError("The local model returned no text")
        logger.info("Local vision answer in %.0f ms: %r", latency_ms, text)
        return VisionAnswer(text=text, model=self.model_id, input_tokens=0, output_tokens=0,
                            latency_ms=round(latency_ms, 1))
