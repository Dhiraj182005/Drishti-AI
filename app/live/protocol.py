"""Messages exchanged over the /ws/live WebSocket.

Phone -> server
  * Binary message = an image: 1-byte kind + 4-byte big-endian id + JPEG bytes.
      kind 0 = live frame (640px, several per second, id = frame number)
      kind 1 = still photo (larger, sent when the server asks for one, id = capture id)
    (Binary instead of base64-in-JSON: ~33% smaller and no encode/decode cost.)
  * Text message (JSON):
      {"type": "question", "id": 3, "text": "is there a chair"}   - a voice question
      {"type": "settings", "alerts_paused": false, "urgent_alerts_only": true}  - restore after reconnect
      {"type": "ping"}

Server -> phone (always JSON text)
  * {"type": "status", "text": ..., "state": "ready" | "error" | "info"}
  * {"type": "alert", "text": ..., "level": "urgent" | "warning", "label": ..., "vibrate": [...], "frame": n}
  * {"type": "capture", "id": n, "max_side": 1280}   - "send me a still photo now" (e.g. to read text)
  * {"type": "answer", "id": 3, "question": ..., "intent": ..., "text": ...,
     "action": {"speech_rate_delta": 0.2} | null, "settings": {...}, "server_ms": ...}
  * {"type": "frame_result", "frame": n, "server_ms": ..., "objects": k, "obstacles": k}
  * {"type": "pong"}
"""

import struct
from enum import IntEnum

HEADER = struct.Struct(">BI")  # kind (unsigned byte), id (unsigned 32-bit)


class ImageKind(IntEnum):
    LIVE = 0
    STILL = 1


class ProtocolError(ValueError):
    pass


def pack_image(kind: ImageKind, image_id: int, jpeg: bytes) -> bytes:
    """Used by tests and Python clients; the browser does the same in app.js."""
    return HEADER.pack(kind, image_id) + jpeg


def pack_frame(frame_id: int, jpeg: bytes) -> bytes:
    return pack_image(ImageKind.LIVE, frame_id, jpeg)


def unpack_image(data: bytes) -> tuple[ImageKind, int, bytes]:
    if len(data) <= HEADER.size:
        raise ProtocolError("Image message too short")
    kind, image_id = HEADER.unpack_from(data)
    try:
        kind = ImageKind(kind)
    except ValueError as exc:
        raise ProtocolError(f"Unknown image kind {kind}") from exc
    return kind, image_id, data[HEADER.size:]


def status(text: str, state: str = "info") -> dict:
    return {"type": "status", "text": text, "state": state}
