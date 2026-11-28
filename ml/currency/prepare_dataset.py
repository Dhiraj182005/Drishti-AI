"""Download and prepare the Indian currency dataset for training.

Source: "Indian Currency Dataset" by Veeramsetty, Singal & Badal (2020), CC BY 4.0,
        https://doi.org/10.17632/48ympv8jjf.1 (Hugging Face mirror: CaptainNemo18/IndianCurrencyDataset)

Why this script is careful:
- The dataset's ~10,400 files are augmented copies (rotated, zoomed, flipped...) of 4,086 original
  photos. Splitting copies randomly would put near-identical images in both train and test and
  inflate the accuracy (data leakage). So the split is done BY ORIGINAL PHOTO: every copy of a
  photo lands in the same split.
- Only one copy per original is used (3.8 GB instead of 10.7 GB). Training adds its own,
  more realistic augmentation.
- Each image is shrunk to 512 px as soon as it's downloaded and the full-size file is deleted,
  so the disk only ever holds ~200 MB.

Output (Ultralytics classification layout):
    ml/datasets/currency/{train,val,test}/{10,20,50,100,200,500,2000}/*.jpg
    ml/datasets/currency/manifest.csv     (file, label, original photo, split)

Usage:
    python -m ml.currency.prepare_dataset                  # everything (resumable)
    python -m ml.currency.prepare_dataset --per-class 50   # small trial run
"""

import argparse
import csv
import hashlib
import shutil
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps

REPO = "CaptainNemo18/IndianCurrencyDataset"
OUT = Path("ml/datasets/currency")
MAX_SIDE = 512
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def stable_fraction(text: str) -> float:
    """Deterministic pseudo-random number in [0, 1) from a string (same split on every run)."""
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) / 0x100000000


def plan(per_class: int | None) -> list[dict]:
    from huggingface_hub import HfApi

    files = [f.path for f in HfApi().list_repo_tree(REPO, repo_type="dataset", recursive=True)
             if f.path.lower().endswith(".jpg")]
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for path in files:
        folder, name = path.split("/", 1)
        label = folder.split(".")[1]                     # "Rs.100" -> "100"
        original = name.split(".jpg_")[0]                # all copies of a photo share this prefix
        groups[(label, original)].append(path)

    rows, per_label = [], defaultdict(int)
    for (label, original), paths in sorted(groups.items()):
        if per_class and per_label[label] >= per_class:
            continue
        per_label[label] += 1
        chosen = min(paths, key=stable_fraction)         # one deterministic copy per original
        r = stable_fraction(original)
        split = "train" if r < SPLITS["train"] else "val" if r < SPLITS["train"] + SPLITS["val"] else "test"
        rows.append({"remote": chosen, "label": label, "original": original, "split": split,
                     "file": f"{split}/{label}/{label}_{hashlib.sha1(chosen.encode()).hexdigest()[:12]}.jpg"})
    return rows


def fetch(row: dict, tmp: Path) -> str:
    from huggingface_hub import hf_hub_download

    target = OUT / row["file"]
    if target.exists():
        return "skipped"
    local = Path(hf_hub_download(REPO, row["remote"], repo_type="dataset", local_dir=tmp))
    try:
        with Image.open(local) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            target.parent.mkdir(parents=True, exist_ok=True)
            img.save(target, quality=90)
    finally:
        local.unlink(missing_ok=True)                    # never keep the full-size original
    return "done"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, help="limit originals per note (trial runs)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    rows = plan(args.per_class)
    counts = defaultdict(lambda: defaultdict(int))
    for row in rows:
        counts[row["split"]][row["label"]] += 1
    print(f"{len(rows)} images (one per original photo), split by original:")
    for split in SPLITS:
        print(f"  {split:5}: " + ", ".join(f"Rs {k}: {v}" for k, v in sorted(counts[split].items(), key=lambda kv: int(kv[0]))))

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="currency_dl_"))
    failed = 0
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(fetch, row, tmp): row for row in rows}
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    future.result()
                except Exception as exc:  # network hiccup or a broken file: report and continue
                    failed += 1
                    print(f"  failed: {futures[future]['remote']} ({exc})")
                if i % 200 == 0 or i == len(rows):
                    print(f"  {i}/{len(rows)} images ready", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "label", "original", "split", "remote"])
        writer.writeheader()
        writer.writerows(r for r in rows if (OUT / r["file"]).exists())
    print(f"Done: {OUT} ({failed} failed). Re-run to retry any failures.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
