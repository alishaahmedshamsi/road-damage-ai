"""Split a downloaded YOLO dataset into the three sets the MLOps loop needs.

    holdout : fixed test set, never changes, every model version is scored on it
    v1      : training data for the first Production model
    v2      : held back as "new incoming data" to trigger drift and retraining

Pass --v2-keyword (for example "rain" or "fog") to send every image whose file
name contains that word into v2. This makes the drift demo realistic: v1 is
mostly clear weather, v2 brings conditions the model has not seen.
Without a keyword, v2 is a random share of the data.

Usage:
    python -m src.split_data --source data/raw --out data --seed 42 \
        --holdout 0.1 --v2 0.2 --v2-keyword rain
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_pairs(source: Path) -> list[tuple[Path, Path | None]]:
    """Return (image, label) pairs. Label may be None for images with no damage."""
    images_root = source / "images"
    labels_root = source / "labels"
    pairs = []
    for img in sorted(p for p in images_root.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
        rel = img.relative_to(images_root).with_suffix(".txt")
        lbl = labels_root / rel
        pairs.append((img, lbl if lbl.exists() else None))
    return pairs


def copy_pair(img: Path, lbl: Path | None, dest: Path, split: str = "train") -> None:
    (dest / "images" / split).mkdir(parents=True, exist_ok=True)
    (dest / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, dest / "images" / split / img.name)
    if lbl is not None:
        shutil.copy2(lbl, dest / "labels" / split / (img.stem + ".txt"))
    else:
        (dest / "labels" / split / (img.stem + ".txt")).touch()


def split(source: Path, out: Path, seed: int, holdout: float, v2: float,
          v2_keyword: str | None) -> dict[str, int]:
    pairs = find_pairs(source)
    if not pairs:
        raise FileNotFoundError(f"no images found under {source / 'images'}")

    rng = random.Random(seed)
    rng.shuffle(pairs)

    n_holdout = int(len(pairs) * holdout)
    holdout_set = pairs[:n_holdout]
    rest = pairs[n_holdout:]

    if v2_keyword:
        kw = v2_keyword.lower()
        v2_set = [p for p in rest if kw in p[0].name.lower()]
        v1_set = [p for p in rest if kw not in p[0].name.lower()]
    else:
        n_v2 = int(len(rest) * v2)
        v2_set, v1_set = rest[:n_v2], rest[n_v2:]

    # v1 gets its own small validation split for training-time checks.
    n_val = max(1, int(len(v1_set) * 0.15))
    v1_val, v1_train = v1_set[:n_val], v1_set[n_val:]

    for img, lbl in holdout_set:
        copy_pair(img, lbl, out / "holdout", "test")
    for img, lbl in v1_train:
        copy_pair(img, lbl, out / "v1", "train")
    for img, lbl in v1_val:
        copy_pair(img, lbl, out / "v1", "val")
    for img, lbl in v2_set:
        copy_pair(img, lbl, out / "v2", "train")

    return {"holdout": len(holdout_set), "v1_train": len(v1_train),
            "v1_val": len(v1_val), "v2": len(v2_set)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create holdout, v1 and v2 sets")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--v2", type=float, default=0.2)
    parser.add_argument("--v2-keyword", default=None)
    args = parser.parse_args()
    counts = split(Path(args.source), Path(args.out), args.seed, args.holdout,
                   args.v2, args.v2_keyword)
    for name, n in counts.items():
        print(f"{name}: {n} images")


if __name__ == "__main__":
    main()
