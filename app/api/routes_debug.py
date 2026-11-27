"""Debug/test endpoints: send one photo, get the result. The live WebSocket (Section 2) reuses the same code."""

import time

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.core.image_utils import InvalidImageError, check_quality, decode_image, resize_max_side
from app.core.response_builder import describe_objects
from app.core.spatial import locate
from app.skills.detection import ObjectDetector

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
