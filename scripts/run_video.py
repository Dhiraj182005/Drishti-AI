"""Test bench: run object detection on a recorded walking video and print what the app would say.

Usage (from the project root, with the venv active):
    python -m scripts.run_video tests/videos/walk1.mp4
    python -m scripts.run_video tests/videos/walk1.mp4 --fps 3 --save output.mp4

--fps   how many frames per second to analyse (the live app will send ~2-5)
--save  also write an annotated video with boxes + the spoken sentence
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2

from app.config import get_settings
from app.core.image_utils import check_quality, resize_max_side
from app.core.response_builder import describe_objects
from app.core.spatial import locate
from app.skills.detection import ObjectDetector


def draw(frame, detections, sentence):
    h, w = frame.shape[:2]
    for d in detections:
        p1, p2 = (int(d.x1 * w), int(d.y1 * h)), (int(d.x2 * w), int(d.y2 * h))
        cv2.rectangle(frame, p1, p2, (0, 200, 255), 2)
        cv2.putText(frame, d.label, (p1[0], max(p1[1] - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    # Zone guide lines (5 zones)
    for i in range(1, 5):
        x = int(w * i / 5)
        cv2.line(frame, (x, 0), (x, h), (80, 80, 80), 1)
    cv2.rectangle(frame, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, sentence[:90], (5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--fps", type=float, default=2.0, help="frames per second to analyse")
    parser.add_argument("--save", type=Path, help="write an annotated video here")
    args = parser.parse_args()

    if not args.video.exists():
        print(f"Video not found: {args.video}")
        return 1

    settings = get_settings()
    detector = ObjectDetector(settings.yolo_model, settings.detection_confidence)

    cap = cv2.VideoCapture(str(args.video))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(int(round(video_fps / args.fps)), 1)

    writer = None
    latencies = []
    last_sentence = None
    index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            frame = resize_max_side(frame, settings.image_max_side)
            start = time.perf_counter()
            detections = detector.detect(frame)
            latencies.append((time.perf_counter() - start) * 1000)

            quality = check_quality(frame)
            sentence = describe_objects([locate(d) for d in detections])
            if not detections and quality.warnings:
                sentence = quality.warnings[0]

            # Print only when the sentence changes (roughly what the user would hear).
            if sentence != last_sentence:
                print(f"[{index / video_fps:6.1f}s] {sentence}")
                last_sentence = sentence

            if args.save:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                writer.write(draw(frame, detections, sentence))
        index += 1

    cap.release()
    if writer:
        writer.release()
        print(f"\nAnnotated video saved to {args.save}")

    if latencies:
        print(
            f"\nFrames analysed: {len(latencies)} | detection latency: "
            f"mean {statistics.mean(latencies):.0f} ms, "
            f"p95 {sorted(latencies)[int(len(latencies) * 0.95) - 1]:.0f} ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
