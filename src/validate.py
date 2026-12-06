"""Data validation for a YOLO-format dataset.

Expected layout (the usual Kaggle / Roboflow YOLO export):

    <dataset>/
        images/<split>/*.jpg|png
        labels/<split>/*.txt     one line per box: class x_center y_center width height

Checks:
  - every image opens and is not corrupt
  - every label line has 5 values, a valid class id and coordinates inside 0..1
  - every label file has a matching image
  - class counts (so we can spot imbalance)

Exit code 1 when the share of bad files is above the allowed limit, so the
pipeline (CI or retraining) stops on bad data.

Usage:
    python -m src.validate --data data/v1 --num-classes 4 --report reports/validation_v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def check_image(path: Path) -> str | None:
    try:
        with Image.open(path) as img:
            img.verify()
        return None
    except (UnidentifiedImageError, OSError) as exc:
        return f"corrupt image: {exc}"


def check_label(path: Path, num_classes: int) -> tuple[list[str], Counter]:
    errors: list[str] = []
    classes: Counter = Counter()
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line {i}: expected 5 values, got {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = (float(p) for p in parts[1:])
        except ValueError:
            errors.append(f"line {i}: non-numeric value")
            continue
        if not 0 <= cls < num_classes:
            errors.append(f"line {i}: class id {cls} outside 0..{num_classes - 1}")
        if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
            errors.append(f"line {i}: coordinates must be between 0 and 1")
        if w <= 0 or h <= 0:
            errors.append(f"line {i}: box width and height must be above 0")
        classes[cls] += 1
    return errors, classes


def validate_dataset(data_dir: Path, num_classes: int) -> dict:
    data_dir = Path(data_dir)
    images_root = data_dir / "images"
    labels_root = data_dir / "labels"
    if not images_root.is_dir() or not labels_root.is_dir():
        raise FileNotFoundError(f"{data_dir} must contain images/ and labels/ folders")

    problems: dict[str, list[str]] = {}
    class_counts: Counter = Counter()
    n_images = 0
    n_labels = 0

    images = [p for p in images_root.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    image_stems = {p.relative_to(images_root).with_suffix("") for p in images}

    for img in images:
        n_images += 1
        err = check_image(img)
        if err:
            problems.setdefault(str(img), []).append(err)

    for lbl in labels_root.rglob("*.txt"):
        n_labels += 1
        if lbl.relative_to(labels_root).with_suffix("") not in image_stems:
            problems.setdefault(str(lbl), []).append("label has no matching image")
        errs, counts = check_label(lbl, num_classes)
        class_counts.update(counts)
        if errs:
            problems.setdefault(str(lbl), []).extend(errs)

    total = n_images + n_labels
    bad_share = len(problems) / total if total else 1.0
    return {
        "data_dir": str(data_dir),
        "num_images": n_images,
        "num_label_files": n_labels,
        "num_bad_files": len(problems),
        "bad_share": round(bad_share, 4),
        "class_counts": {str(k): v for k, v in sorted(class_counts.items())},
        "problems": problems,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a YOLO dataset")
    parser.add_argument("--data", required=True, help="dataset folder with images/ and labels/")
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--max-bad-share", type=float, default=0.02,
                        help="fail if more than this share of files is bad (default 2%%)")
    parser.add_argument("--report", default=None, help="optional path for a JSON report")
    args = parser.parse_args(argv)

    report = validate_dataset(Path(args.data), args.num_classes)
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))

    print(f"images: {report['num_images']}  labels: {report['num_label_files']}  "
          f"bad files: {report['num_bad_files']} ({report['bad_share']:.1%})")
    print(f"class counts: {report['class_counts']}")

    if report["num_images"] == 0:
        print("FAIL: no images found")
        return 1
    if report["bad_share"] > args.max_bad_share:
        print(f"FAIL: bad share above limit of {args.max_bad_share:.0%}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
