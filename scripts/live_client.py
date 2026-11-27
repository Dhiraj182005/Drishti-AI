"""Simulate a phone in live mode: stream a video file to /ws/live and print alerts + latency.

Usage (server must be running):
    python -m scripts.live_client tests/videos/walk1.mp4
    python -m scripts.live_client tests/videos/walk1.mp4 --fps 4 --url ws://127.0.0.1:8000/ws/live

Like the real phone client, it keeps at most one frame "in flight" and sends in real time,
so the latency numbers are realistic for your machine.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import websockets

from app.live.protocol import pack_frame


async def run(video: Path, url: str, fps: float, width: int) -> int:
    cap = cv2.VideoCapture(str(video))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(int(round(video_fps / fps)), 1)

    round_trips, server_times = [], []
    alerts = 0
    start = time.perf_counter()

    async with websockets.connect(url, max_size=None) as ws:
        print("server:", json.loads(await ws.recv())["text"])
        index = frame_id = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step == 0:
                h, w = frame.shape[:2]
                scale = min(1.0, width / max(h, w))
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])

                sent_at = time.perf_counter()
                await ws.send(pack_frame(frame_id, jpeg.tobytes()))
                while True:  # wait for this frame's result (alerts may arrive first)
                    msg = json.loads(await ws.recv())
                    if msg["type"] == "alert":
                        alerts += 1
                        t = index / video_fps
                        print(f"[{t:6.1f}s] {msg['level'].upper():7} {msg['text']}")
                    elif msg["type"] == "status":
                        print(f"          STATUS  {msg['text']}")
                    elif msg["type"] == "frame_result" and msg["frame"] == frame_id:
                        round_trips.append((time.perf_counter() - sent_at) * 1000)
                        server_times.append(msg["server_ms"])
                        break
                frame_id += 1

                # Real-time pacing: don't send faster than the video plays.
                target = start + index / video_fps
                await asyncio.sleep(max(0.0, target - time.perf_counter()))
            index += 1

    cap.release()
    if round_trips:
        p95 = sorted(round_trips)[max(int(len(round_trips) * 0.95) - 1, 0)]
        print(
            f"\n{len(round_trips)} frames | {alerts} alerts | round trip mean "
            f"{statistics.mean(round_trips):.0f} ms, p95 {p95:.0f} ms | "
            f"server mean {statistics.mean(server_times):.0f} ms"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/live")
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()
    if not args.video.exists():
        print(f"Video not found: {args.video}")
        return 1
    return asyncio.run(run(args.video, args.url, args.fps, args.width))


if __name__ == "__main__":
    sys.exit(main())
