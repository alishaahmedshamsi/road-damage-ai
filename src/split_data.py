"""Split a downloaded YOLO dataset into the three sets the MLOps loop needs.

    holdout : fixed test set, never changes, every model version is scored on it
    v1      : training data for the first Production model
    v2      : held back as "new incoming data" to trigger drift and retraining

How images reach v2 (pick one):
  --v2-regex   images whose file name matches a regular expression go to v2.
               Our dataset is named Japan_* and India_*. We train v1 on Japan
               roads and hold India roads back as v2: a real deployment shift,
               since South Asian roads look very different from Japanese ones.
  --v2-keyword simple "file name contains this word" version of the above.
  (neither)    v2 is a random share of the data (--v2 fraction).

--v1-max limits how many images v1 gets, so training stays fast on a free GPU.
The holdout set is drawn from both sources, so every model is judged on clear
and bad-weather roads alike.

Each output set gets a YOLO data.yaml so it can be trained on directly.

Usage:
    python -m src.split_data --source /kaggle/input/.../RDD_Combined --out data \
        --seed 42 --holdout 0.08 --v2-regex "^India_" --v1-max 4000 --v2-max 1500
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_CLASSES = ["longitudinal crack", "transverse crack", "alligator crack", "pothole"]

Pair = tuple[Path, "Path | None"]


def find_pairs(source: Path) -> list[Pair]:
    """Return (image, label) pairs. Label may be None for images with no damage.

    The source dataset repeats some file names across its train/ and val/ folders.
    We keep the first copy of each name only: otherwise copies overwrite each other
    and the same photo could land in both training and holdout (data leakage).
    """
    images_root = source / "images"
    labels_root = source / "labels"
    pairs = []
    seen: set[str] = set()
    for img in sorted(p for p in images_root.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
        if img.name in seen:
            continue
        seen.add(img.name)
        rel = img.relative_to(images_root).with_suffix(".txt")
        lbl = labels_root / rel
        pairs.append((img, lbl if lbl.exists() else None))
    return pairs


def copy_pair(img: Path, lbl: Path | None, dest: Path, split: str) -> None:
    (dest / "images" / split).mkdir(parents=True, exist_ok=True)
    (dest / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, dest / "images" / split / img.name)
    target = dest / "labels" / split / (img.stem + ".txt")
    if lbl is not None:
        shutil.copy2(lbl, target)
    else:
        target.touch()


def write_data_yaml(dest: Path, splits: dict[str, str], classes: list[str]) -> None:
    lines = [f"path: {dest.resolve()}"]
    lines += [f"{key}: images/{value}" for key, value in splits.items()]
    lines.append(f"nc: {len(classes)}")
    lines.append("names: [" + ", ".join(f"'{c}'" for c in classes) + "]")
    (dest / "data.yaml").write_text("\n".join(lines) + "\n")


def is_v2(name: str, regex: str | None, keyword: str | None) -> bool:
    if regex:
        return re.search(regex, name) is not None
    if keyword:
        return keyword.lower() in name.lower()
    return False


def split(source: Path, out: Path, seed: int = 42, holdout: float = 0.08, v2: float = 0.2,
          v2_regex: str | None = None, v2_keyword: str | None = None,
          v1_max: int | None = None, classes: list[str] | None = None,
          v2_max: int | None = None) -> dict[str, int]:
    classes = classes or DEFAULT_CLASSES
    pairs = find_pairs(source)
    if not pairs:
        raise FileNotFoundError(f"no images found under {source / 'images'}")

    rng = random.Random(seed)
    rng.shuffle(pairs)

    if v2_regex or v2_keyword:
        group_v2 = [p for p in pairs if is_v2(p[0].name, v2_regex, v2_keyword)]
        group_v1 = [p for p in pairs if not is_v2(p[0].name, v2_regex, v2_keyword)]
    else:
        n_v2 = int(len(pairs) * v2)
        group_v2, group_v1 = pairs[:n_v2], pairs[n_v2:]

    # Holdout takes the same share from each group, so it covers both conditions.
    n_h1 = int(len(group_v1) * holdout)
    n_h2 = int(len(group_v2) * holdout)
    holdout_set = group_v1[:n_h1] + group_v2[:n_h2]
    v1_set = group_v1[n_h1:]
    v2_set = group_v2[n_h2:]

    if v1_max is not None:
        v1_set = v1_set[:v1_max]
    if v2_max is not None:
        v2_set = v2_set[:v2_max]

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

    write_data_yaml(out / "v1", {"train": "train", "val": "val"}, classes)
    write_data_yaml(out / "holdout", {"train": "test", "val": "test", "test": "test"}, classes)
    if v2_set:
        write_data_yaml(out / "v2", {"train": "train", "val": "train"}, classes)

    counts = {"holdout": len(holdout_set), "v1_train": len(v1_train),
              "v1_val": len(v1_val), "v2": len(v2_set)}
    (out / "split_summary.json").write_text(json.dumps(
        {"seed": seed, "holdout_share": holdout, "v2_regex": v2_regex,
         "v2_keyword": v2_keyword, "v1_max": v1_max, "v2_max": v2_max, "classes": classes,
         "counts": counts},
        indent=2))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Create holdout, v1 and v2 sets")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout", type=float, default=0.08)
    parser.add_argument("--v2", type=float, default=0.2)
    parser.add_argument("--v2-regex", default=None)
    parser.add_argument("--v2-keyword", default=None)
    parser.add_argument("--v1-max", type=int, default=None)
    parser.add_argument("--v2-max", type=int, default=None)
    args = parser.parse_args()
    counts = split(Path(args.source), Path(args.out), args.seed, args.holdout, args.v2,
                   args.v2_regex, args.v2_keyword, args.v1_max, v2_max=args.v2_max)
    for name, n in counts.items():
        print(f"{name}: {n} images")


if __name__ == "__main__":
    main()
