"""Train and evaluate the Indian currency note classifier.

Model: YOLO11n-cls (Ultralytics), fine-tuned from ImageNet weights. Small (~3 MB) and fast on CPU.

Choices worth explaining:
- fliplr=0 / flipud=0: banknotes are never seen mirrored in real life, and mirrored text/patterns
  would teach the model something false. (The raw dataset contains flipped copies; we use one
  copy per original and leave flips off.)
- The TEST split is never used for training or model selection: val picks the best epoch,
  test gives the final number. Splits are by original photo (see prepare_dataset.py).
- Confidence threshold: a wrong denomination is worse than "I'm not sure", so the report shows
  accuracy vs. how often the model answers at different thresholds, and the app uses one.

Usage:
    python -m ml.currency.train                 # train (CPU: roughly 20-40 min) + evaluate
    python -m ml.currency.train --epochs 3      # quick trial
    python -m ml.currency.train --evaluate-only # re-run the test evaluation
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

DATA = Path("ml/datasets/currency")
RUNS = Path("runs/currency")
FINAL_MODEL = Path("models/currency_cls.pt")
REPORT = Path("ml/currency/RESULTS.md")
LABELS = ["10", "20", "50", "100", "200", "500", "2000"]
THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]


def train(epochs: int, imgsz: int, batch: int) -> Path:
    from ultralytics import YOLO

    model = YOLO("models/yolo11n-cls.pt")
    model.train(
        data=str(DATA.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=4,
        patience=5,              # stop early if val accuracy stops improving
        fliplr=0.0,              # no mirror images (see docstring)
        flipud=0.0,
        hsv_v=0.5,               # strong brightness changes: dim rooms, shops, sunlight
        erasing=0.3,             # partly covered notes (fingers holding them)
        project=str(RUNS.resolve()),
        name="train",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    best = RUNS / "train" / "weights" / "best.pt"
    FINAL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, FINAL_MODEL)
    print(f"Best model copied to {FINAL_MODEL}")
    return FINAL_MODEL


def evaluate(model_path: Path) -> str:
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    names = model.names  # index -> label
    y_true, y_pred, confs, times = [], [], [], []
    for label in LABELS:
        for image in sorted((DATA / "test" / label).glob("*.jpg")):
            start = time.perf_counter()
            probs = model.predict(str(image), verbose=False, device="cpu")[0].probs
            times.append((time.perf_counter() - start) * 1000)
            y_true.append(label)
            y_pred.append(names[int(probs.top1)])
            confs.append(float(probs.top1conf))
    y_true, y_pred, confs = np.array(y_true), np.array(y_pred), np.array(confs)
    correct = y_true == y_pred

    lines = ["# Currency model results", ""]
    lines += [f"Test set: {len(y_true)} images (original photos never seen in training).", ""]
    lines += [f"**Top-1 accuracy: {correct.mean():.1%}**  ·  median CPU time per image: "
              f"{np.median(times):.0f} ms", ""]

    lines += ["## Per note", "", "```", classification_report(y_true, y_pred, labels=LABELS, digits=3), "```", ""]

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    lines += ["## Confusion matrix (rows = true note, columns = predicted)", "", "| true \\ pred | "
              + " | ".join(f"₹{l}" for l in LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    lines += [f"| ₹{l} | " + " | ".join(str(v) for v in row) + " |" for l, row in zip(LABELS, cm)]
    lines += [""]

    lines += ["## Confidence threshold", "",
              "Below the threshold the app says \"I'm not sure\" instead of naming a note.", "",
              "| Threshold | Answers given | Accuracy of given answers |", "|---|---|---|"]
    for t in THRESHOLDS:
        answered = confs >= t
        acc = correct[answered].mean() if answered.any() else float("nan")
        lines.append(f"| {t:.1f} | {answered.mean():.1%} | {acc:.1%} |")
    lines += ["", "Dataset: Veeramsetty, Singal & Badal (2020), *Indian Currency Dataset*, Mendeley Data, "
              "https://doi.org/10.17632/48ympv8jjf.1 (CC BY 4.0)."]

    report = "\n".join(lines)
    REPORT.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved to {REPORT}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    if not (DATA / "train").is_dir():
        print(f"No dataset at {DATA}. Run: python -m ml.currency.prepare_dataset")
        return 1
    model_path = FINAL_MODEL if args.evaluate_only else train(args.epochs, args.imgsz, args.batch)
    evaluate(model_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
