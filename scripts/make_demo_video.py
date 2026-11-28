"""Make a short demo video for the app's demo mode (open http://127.0.0.1:8000/?demo).

It "walks" toward a street scene (a bus and people) and then pans across a group of people, using
the sample photos that ship with Ultralytics. Better: record your own walk with your phone and save
it as web/demo/demo.webm (or pass --input to convert it).

Usage:
    python -m scripts.make_demo_video                 # generated from sample photos
    python -m scripts.make_demo_video --input my_walk.mp4
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path("web/demo/demo.webm")
W, H, FPS = 540, 720, 20


def fit(img, w=W, h=H):
    """Scale and centre-crop to the output size."""
    scale = max(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)))
    y, x = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return img[y:y + h, x:x + w]


def from_samples(writer):
    from ultralytics.utils import ASSETS

    street = cv2.imread(str(ASSETS / "bus.jpg"))
    people = cv2.imread(str(ASSETS / "zidane.jpg"))
    wall = np.full((H, W, 3), 95, np.uint8)

    for _ in range(FPS * 2):                       # 2 s: nothing in the way
        writer.write(wall)
    for i in range(FPS * 6):                       # 6 s: walking toward the bus scene
        s = 0.3 + 0.75 * i / (FPS * 6 - 1)
        frame = wall.copy()
        small = cv2.resize(fit(street), (int(W * min(s, 1)), int(H * min(s, 1))))
        if s >= 1:                                  # closer than full frame: crop the centre
            big = cv2.resize(fit(street), (int(W * s), int(H * s)))
            y, x = (big.shape[0] - H) // 2, (big.shape[1] - W) // 2
            frame = big[y:y + H, x:x + W]
        else:
            y, x = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
            frame[y:y + small.shape[0], x:x + small.shape[1]] = small
        writer.write(frame)
    tall = cv2.resize(people, (int(people.shape[1] * H / people.shape[0]), H))
    for i in range(FPS * 6):                       # 6 s: turning across a group of people
        x = int(i * (tall.shape[1] - W) / (FPS * 6 - 1))
        writer.write(tall[:, x:x + W])


def from_video(writer, path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(fit(frame))
    cap.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="your own video to convert")
    args = parser.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    # VP8/WebM: plays in every browser (OpenCV's default MP4 codec does not play in Chrome).
    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"VP80"), FPS, (W, H))
    if not writer.isOpened():
        print("Could not open a VP8 video writer.")
        return 1
    from_video(writer, args.input) if args.input else from_samples(writer)
    writer.release()
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB). Open http://127.0.0.1:8000/?demo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
