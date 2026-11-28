"""Debug/test endpoints: send one photo, get the result. The live WebSocket (Section 2) reuses the same code."""

import time

import cv2
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.core.image_utils import (
    BLUR_WARNING,
    InvalidImageError,
    check_quality,
    decode_image,
    resize_max_side,
)
from app.core.response_builder import describe_objects
from app.core.spatial import locate
from app.skills.detection import ObjectDetector
from app.skills.ocr import TextReader, compose_reading, reading_order_text
from app.skills.scene import VisionError

router = APIRouter(prefix="/debug", tags=["debug"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


class DetectedObject(BaseModel):
    label: str
    confidence: float
    zone: str
    distance: str
    box: list[float]  # normalized [x1, y1, x2, y2]


class ImageQualityInfo(BaseModel):
    brightness: float
    sharpness: float
    warnings: list[str]


class DetectResponse(BaseModel):
    sentence: str
    objects: list[DetectedObject]
    quality: ImageQualityInfo
    timing_ms: dict[str, float]


class TextBlockOut(BaseModel):
    text: str
    confidence: float
    box: list[float]  # normalized [x1, y1, x2, y2]


class OcrResponse(BaseModel):
    sentence: str
    lines: list[str]
    blocks: list[TextBlockOut]
    timing_ms: dict[str, float]


def get_text_reader(request: Request) -> TextReader:
    reader = getattr(request.app.state, "text_reader", None)
    if reader is None:
        raise HTTPException(status_code=503, detail="OCR is not loaded")
    return reader


async def _read_upload(image: UploadFile, max_side: int):
    data = await image.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")
    try:
        return resize_max_side(decode_image(data), max_side)
    except InvalidImageError:
        raise HTTPException(status_code=400, detail="Could not read the image")


@router.post("/ocr", response_model=OcrResponse)
async def ocr(
    image: UploadFile = File(..., description="A photo with text (JPEG/PNG)"),
    reader: TextReader = Depends(get_text_reader),
    settings: Settings = Depends(get_settings),
) -> OcrResponse:
    t0 = time.perf_counter()
    frame = await _read_upload(image, settings.still_max_side)
    t1 = time.perf_counter()
    blocks = await run_in_threadpool(reader.read, frame)
    t2 = time.perf_counter()
    blurry = BLUR_WARNING in check_quality(frame).warnings
    return OcrResponse(
        sentence=compose_reading(blocks, image_blurry=blurry),
        lines=reading_order_text(blocks),
        blocks=[
            TextBlockOut(text=b.text, confidence=b.confidence,
                         box=[round(v, 4) for v in (b.x1, b.y1, b.x2, b.y2)])
            for b in blocks
        ],
        timing_ms={
            "decode": round((t1 - t0) * 1000, 1),
            "ocr": round((t2 - t1) * 1000, 1),
            "total": round((time.perf_counter() - t0) * 1000, 1),
        },
    )


class AskResponse(BaseModel):
    answer: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


@router.post("/ask", response_model=AskResponse)
async def ask(
    request: Request,
    image: UploadFile = File(..., description="A photo (JPEG/PNG)"),
    question: str = Form("Describe what is in front of me."),
    settings: Settings = Depends(get_settings),
) -> AskResponse:
    """Ask the vision-language model (Claude) about one photo. Needs ANTHROPIC_API_KEY in .env."""
    vision = getattr(request.app.state, "vision", None)
    if vision is None:
        raise HTTPException(status_code=503, detail="Vision model not configured (set ANTHROPIC_API_KEY)")
    frame = await _read_upload(image, settings.still_max_side)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    try:
        answer = await vision.ask(jpeg.tobytes(), question[:300])
    except VisionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return AskResponse(
        answer=answer.text, model=answer.model, input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens, latency_ms=answer.latency_ms,
    )


def get_detector(request: Request) -> ObjectDetector:
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(status_code=503, detail="Object detector is not loaded")
    return detector


@router.post("/detect", response_model=DetectResponse)
async def detect(
    image: UploadFile = File(..., description="A photo (JPEG/PNG)"),
    detector: ObjectDetector = Depends(get_detector),
    settings: Settings = Depends(get_settings),
) -> DetectResponse:
    t0 = time.perf_counter()
    data = await image.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")
    try:
        frame = resize_max_side(decode_image(data), settings.image_max_side)
    except InvalidImageError:
        raise HTTPException(status_code=400, detail="Could not read the image")
    t1 = time.perf_counter()

    quality = check_quality(frame)
    # YOLO is CPU/GPU-heavy: run it in a worker thread so the server keeps serving other requests.
    detections = await run_in_threadpool(detector.detect, frame)
    t2 = time.perf_counter()

    located = [locate(d) for d in detections]
    sentence = describe_objects(located)
    # If the image is bad AND nothing was found, the advice is more useful than "nothing found".
    if not detections and quality.warnings:
        sentence = quality.warnings[0]

    return DetectResponse(
        sentence=sentence,
        objects=[
            DetectedObject(
                label=d.label,
                confidence=d.confidence,
                zone=o.zone.value,
                distance=o.distance.value,
                box=[round(v, 4) for v in (d.x1, d.y1, d.x2, d.y2)],
            )
            for d, o in zip(detections, located)
        ],
        quality=ImageQualityInfo(
            brightness=quality.brightness, sharpness=quality.sharpness, warnings=quality.warnings
        ),
        timing_ms={
            "decode": round((t1 - t0) * 1000, 1),
            "detect": round((t2 - t1) * 1000, 1),
            "total": round((time.perf_counter() - t0) * 1000, 1),
        },
    )
