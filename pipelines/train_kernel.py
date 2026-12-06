# Training job that runs on a Kaggle GPU.
#
# GitHub Actions fills in CONFIG, pushes this script as a Kaggle kernel with the
# private dataset "road-damage-data" attached, waits for it, then downloads
# /kaggle/working/output (weights + metrics.json) and registers the result in MLflow.
#
# mode "initial": train on v1 (Japan roads).
# mode "retrain": train on v1 + v2 (Japan + India roads) after drift was detected.
# Every model is scored on the same fixed holdout set, split into Japan and India.

CONFIG = {}  # __CONFIG__

import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3,<9"], check=True)
from ultralytics import YOLO

CONFIG = {"mode": "initial", "models": ["yolov8n", "yolov8s"], "epochs": 25, "imgsz": 640,
          "batch": 16, "git_sha": "local", **CONFIG}
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
DATA = Path("/tmp/data")
OUT = WORK / "output"
CLASSES = ["longitudinal crack", "transverse crack", "alligator crack", "pothole"]
print("config:", CONFIG)


def locate(name: str) -> Path:
    for p in INPUT.rglob(f"{name}.zip"):
        return p
    for p in INPUT.rglob(name):
        if p.is_dir() and (p / "data.yaml").exists():
            return p
    raise FileNotFoundError(f"{name} not found under {INPUT}")


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


data_files = {}


def materialize(name: str) -> Path:
    src = locate(name)
    dest = DATA / name
    if not dest.exists():
        if src.suffix == ".zip":
            data_files[f"{name}.zip"] = md5(src)
            with zipfile.ZipFile(src) as z:
                z.extractall(DATA)
        else:
            shutil.copytree(src, dest)
    return dest


def images(folder: Path) -> list[str]:
    return sorted(str(p) for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def write_yaml(name: str, train: list[str], val: list[str]) -> Path:
    (DATA / f"{name}_train.txt").write_text("\n".join(train) + "\n")
    (DATA / f"{name}_val.txt").write_text("\n".join(val) + "\n")
    path = DATA / f"{name}.yaml"
    path.write_text(f"path: {DATA}\ntrain: {DATA}/{name}_train.txt\nval: {DATA}/{name}_val.txt\n"
                    f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    return path


# --- data ---
v1 = materialize("v1")
holdout = materialize("holdout")
train_imgs = images(v1 / "images" / "train")
val_imgs = images(v1 / "images" / "val")
if CONFIG["mode"] == "retrain":
    v2 = materialize("v2")
    v2_imgs = images(v2 / "images" / "train")
    random.Random(0).shuffle(v2_imgs)
    n_val = int(len(v2_imgs) * 0.15)
    val_imgs += v2_imgs[:n_val]
    train_imgs += v2_imgs[n_val:]

train_yaml = write_yaml("train", train_imgs, val_imgs)
ho_all = images(holdout / "images" / "test")
ho_japan = [p for p in ho_all if Path(p).name.startswith("Japan_")]
ho_india = [p for p in ho_all if Path(p).name.startswith("India_")]
holdout_yamls = {"all": write_yaml("holdout_all", ho_all, ho_all),
                 "japan": write_yaml("holdout_japan", ho_japan, ho_japan),
                 "india": write_yaml("holdout_india", ho_india, ho_india)}
print(f"train {len(train_imgs)}, val {len(val_imgs)}, holdout {len(ho_all)} "
      f"(japan {len(ho_japan)}, india {len(ho_india)})")


def mean_confidence(model: YOLO, paths: list[str]) -> float:
    """Average over images of the mean box confidence (0 when nothing is found).
    The live app computes the same number, so it can be compared for drift."""
    scores = []
    for i in range(0, len(paths), 32):
        for r in model.predict(paths[i:i + 32], conf=0.25, verbose=False):
            c = r.boxes.conf.tolist() if r.boxes is not None else []
            scores.append(sum(c) / len(c) if c else 0.0)
    return round(sum(scores) / max(len(scores), 1), 4)


# --- train and evaluate each candidate ---
OUT.mkdir(parents=True, exist_ok=True)
results = {}
for name in CONFIG["models"]:
    start = time.time()
    model = YOLO(f"{name}.pt")
    model.train(data=str(train_yaml), epochs=CONFIG["epochs"], imgsz=CONFIG["imgsz"],
                batch=CONFIG["batch"], project=str(WORK / "runs"), name=name, exist_ok=True,
                patience=8, seed=42, plots=False, verbose=False)
    train_minutes = round((time.time() - start) / 60, 1)
    best = WORK / "runs" / name / "weights" / "best.pt"
    trained = YOLO(str(best))

    scores = {}
    for subset, yaml in holdout_yamls.items():
        r = trained.val(data=str(yaml), split="val", imgsz=CONFIG["imgsz"], batch=16,
                        plots=False, verbose=False)
        scores[subset] = {"map50": round(float(r.box.map50), 4), "map50_95": round(float(r.box.map), 4),
                          "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4)}

    sample = ho_all[:40]
    cpu_model = YOLO(str(best))
    cpu_model.predict(sample[:2], device="cpu", verbose=False)
    t0 = time.time()
    cpu_model.predict(sample, device="cpu", verbose=False)
    cpu_ms = round((time.time() - t0) / len(sample) * 1000, 1)

    (OUT / name).mkdir(exist_ok=True)
    shutil.copy2(best, OUT / name / "best.pt")
    results[name] = {
        "holdout": scores,
        "cpu_latency_ms": cpu_ms,
        "baseline_confidence_japan": mean_confidence(trained, ho_japan[:300]),
        "confidence_india": mean_confidence(trained, ho_india[:300]),
        "train_minutes": train_minutes,
        "size_mb": round(best.stat().st_size / 1e6, 1),
    }
    print(name, json.dumps(results[name], indent=2))

summary = {"config": CONFIG, "data_files_md5": data_files,
           "counts": {"train": len(train_imgs), "val": len(val_imgs), "holdout": len(ho_all)},
           "models": results}
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
shutil.rmtree(WORK / "runs", ignore_errors=True)
print(json.dumps(summary, indent=2))
