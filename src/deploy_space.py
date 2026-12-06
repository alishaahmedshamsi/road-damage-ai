"""Deploy the app to a Hugging Face Space (Docker).

    python -m src.deploy_space --space <hf-user>/road-damage-ai

Copies app/ plus the shared modules (severity, monitor) into a build folder,
uploads it, and sets the Space secrets the app needs. Needs HF_TOKEN; the app
folder must already contain model/best.pt and model/model_info.json
(see: python -m src.registry fetch-champion --out app/model).
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "app", out, ignore=shutil.ignore_patterns("__pycache__"))
    for module in ("severity.py", "monitor.py"):
        shutil.copy2(ROOT / "src" / module, out / module)
    for needed in ("model/best.pt", "model/model_info.json"):
        if not (out / needed).exists():
            raise SystemExit(f"missing {needed}: run `python -m src.registry fetch-champion` first")
    return out


def deploy(space: str, folder: Path, message: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    secrets = {"GH_DISPATCH_TOKEN": os.getenv("GH_DISPATCH_TOKEN"),
               "GITHUB_REPO": os.getenv("GITHUB_REPOSITORY", "alishaahmedshamsi/road-damage-ai")}
    for key, value in secrets.items():
        if value:
            api.add_space_secret(space, key, value)
    api.upload_folder(repo_id=space, repo_type="space", folder_path=str(folder), commit_message=message)
    return f"https://huggingface.co/spaces/{space}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--space", help="Hugging Face Space (only for the old HF deploy)")
    p.add_argument("--build", default="build/space")
    p.add_argument("--message", default="Deploy champion model")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    folder = build(Path(args.build))
    if args.dry_run:
        print(f"built {folder}: {sorted(x.name for x in folder.iterdir())}")
        return
    print("deployed:", deploy(args.space, folder, args.message))


if __name__ == "__main__":
    main()
