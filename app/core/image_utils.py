"""Image helpers: decode uploads, fix phone rotation, resize, and check image quality."""

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Tuned for phone photos resized to ~640px. Adjust after testing with your own videos.
DARK_THRESHOLD = 40.0  # mean brightness (0-255) below this = too dark
BLUR_THRESHOLD = 60.0  # variance of the Laplacian below this = too blurry

DARK_WARNING = "It's very dark. Try turning on a light."
BLUR_WARNING = "The image is blurry. Hold the phone still."


class InvalidImageError(ValueError):
    """The uploaded bytes are not a readable image."""


@dataclass
class ImageQuality:
    brightness: float
    sharpness: float
    warnings: list[str] = field(default_factory=list)

    @property
    def is_usable(self) -> bool:
        return not self.warnings


def decode_image(data: bytes) -> np.ndarray:
    """Bytes (JPEG/PNG/...) -> BGR numpy array (the format OpenCV and YOLO expect).

    Uses Pillow so the EXIF orientation from phone cameras is applied;
    otherwise portrait photos arrive sideways and "left/right" would be wrong.
    """
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("Could not read the image") from exc
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    """Shrink so the longest side is <= max_side. Never upscales."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return image
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def check_quality(image: np.ndarray) -> ImageQuality:
    """Detect images that are too dark or too blurry to be useful, with spoken-style advice."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    warnings = []
    if brightness < DARK_THRESHOLD:
        warnings.append(DARK_WARNING)
    elif sharpness < BLUR_THRESHOLD:
        warnings.append(BLUR_WARNING)
    return ImageQuality(brightness=round(brightness, 1), sharpness=round(sharpness, 1), warnings=warnings)
