"""Messages exchanged over the /ws/live WebSocket.

Phone -> server
  * Binary message = a camera frame: 4-byte big-endian frame number + JPEG bytes.
    (Binary instead of base64-in-JSON: ~33% smaller and no encode/decode cost.)
  * Text message (JSON):
      {"type": "question", "id": 3, "text": "is there a chair"}   - a voice question
      {"type": "ping"}

Server -> phone (always JSON text)
  * {"type": "status", "text": ..., "state": "ready" | "error" | "info"}
  * {"type": "alert", "text": ..., "level": "urgent" | "warning", "label": ..., "vibrate": [...], "frame": n}
  * {"type": "answer", "id": 3, "question": ..., "intent": ..., "text": ..., "server_ms": ...}
  * {"type": "frame_result", "frame": n, "server_ms": ..., "objects": k, "obstacles": k}
  * {"type": "pong"}
"""

import struct

FRAME_HEADER = struct.Struct(">I")  # unsigned 32-bit frame number


class ProtocolError(ValueError):
    pass


def pack_frame(frame_id: int, jpeg: bytes) -> bytes:
    """Used by tests and Python clients; the browser does the same in app.js."""
    return FRAME_HEADER.pack(frame_id) + jpeg


def unpack_frame(data: bytes) -> tuple[int, bytes]:
    if len(data) <= FRAME_HEADER.size:
        raise ProtocolError("Frame message too short")
    (frame_id,) = FRAME_HEADER.unpack_from(data)
    return frame_id, data[FRAME_HEADER.size:]


def status(text: str, state: str = "info") -> dict:
    return {"type": "status", "text": text, "state": state}
