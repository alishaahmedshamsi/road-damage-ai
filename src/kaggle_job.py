"""Run the training job on a Kaggle GPU from GitHub Actions.

    python -m src.kaggle_job build --mode initial --epochs 25 --out build/kernel
    kaggle kernels push -p build/kernel
    python -m src.kaggle_job wait --timeout-min 150
    kaggle kernels output <owner>/road-damage-train -p build/output

Needs the KAGGLE_API_TOKEN environment variable (kaggle CLI >= 1.8).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OWNER = os.getenv("KAGGLE_OWNER", "alishashamsi")
KERNEL_SLUG = "road-damage-train"
DATASET = f"{OWNER}/road-damage-data"
TEMPLATE = Path(__file__).resolve().parent.parent / "pipelines" / "train_kernel.py"


def kernel_id() -> str:
    return f"{OWNER}/{KERNEL_SLUG}"


def build(mode: str, epochs: int, models: list[str], out: Path, git_sha: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    config = {"mode": mode, "epochs": epochs, "models": models, "git_sha": git_sha}
    code = TEMPLATE.read_text().replace("CONFIG = {}  # __CONFIG__", f"CONFIG = {json.dumps(config)}", 1)
    if f"CONFIG = {json.dumps(config)}" not in code:
        raise RuntimeError("config placeholder not found in train_kernel.py")
    (out / "train.py").write_text(code)
    meta = {
        "id": kernel_id(),
        "title": KERNEL_SLUG,
        "code_file": "train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [DATASET],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    # Only pin an accelerator when asked: pushes with an explicit machine shape can sit in
    # Kaggle's queue for hours, while enable_gpu alone starts quickly and still gets T4 x2.
    if os.getenv("KAGGLE_MACHINE"):
        meta["machine_shape"] = os.environ["KAGGLE_MACHINE"]
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return out


def status() -> str:
    res = subprocess.run(["kaggle", "kernels", "status", kernel_id()], capture_output=True, text=True, check=False)
    return (res.stdout + res.stderr).strip()


def wait(timeout_min: int, poll_s: int = 60) -> int:
    deadline = time.time() + timeout_min * 60
    while time.time() < deadline:
        s = status()
        print(time.strftime("%H:%M:%S"), s, flush=True)
        low = s.lower()
        if "complete" in low:
            return 0
        if "error" in low or "cancel" in low:
            return 1
        time.sleep(poll_s)
    print("timed out waiting for the Kaggle job")
    return 1


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--mode", choices=["initial", "retrain"], default="initial")
    b.add_argument("--epochs", type=int, default=25)
    b.add_argument("--models", default="yolov8n,yolov8s")
    b.add_argument("--out", default="build/kernel")
    b.add_argument("--git-sha", default=os.getenv("GITHUB_SHA", "local"))
    w = sub.add_parser("wait")
    w.add_argument("--timeout-min", type=int, default=150)
    sub.add_parser("id")
    args = p.parse_args()

    if args.cmd == "build":
        out = build(args.mode, args.epochs, args.models.split(","), Path(args.out), args.git_sha)
        print(f"kernel written to {out}")
    elif args.cmd == "wait":
        sys.exit(wait(args.timeout_min))
    else:
        print(kernel_id())


if __name__ == "__main__":
    main()
