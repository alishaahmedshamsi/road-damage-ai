"""Send road photos to the live app (used for the demo and for testing).

    python -m src.send_traffic --source india --count 30 --images build
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import requests

KARACHI_ROADS = {  # rough points on real Karachi roads, so the repair map looks realistic
    "main": [(24.8615, 67.0099), (24.8738, 67.0321), (24.8925, 67.0750), (24.9180, 67.0971)],
    "highway": [(24.8930, 67.1520), (24.9265, 67.1810)],
    "street": [(24.8270, 67.0330), (24.8050, 67.0640), (24.9420, 67.0400), (24.8600, 67.0620)],
}


def app_url() -> str:
    if os.getenv("APP_URL"):
        return os.environ["APP_URL"].rstrip("/")
    space = os.environ["HF_SPACE"]
    return "https://" + space.replace("/", "-").lower() + ".hf.space"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["india", "japan"], default="india")
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--images", default="build")
    args = p.parse_args()

    prefix = "India_" if args.source == "india" else "Japan_"
    photos = sorted(x for x in Path(args.images).rglob(f"{prefix}*") if x.suffix.lower() in {".jpg", ".png"})
    random.Random(1).shuffle(photos)
    url = app_url()
    print(f"sending {min(args.count, len(photos))} {args.source} photos to {url}")
    for i, photo in enumerate(photos[: args.count], 1):
        road = random.choice(list(KARACHI_ROADS))
        lat, lon = random.choice(KARACHI_ROADS[road])
        lat += random.uniform(-0.004, 0.004)
        lon += random.uniform(-0.004, 0.004)
        with open(photo, "rb") as fh:
            r = requests.post(f"{url}/predict", files={"file": (photo.name, fh, "image/jpeg")},
                              data={"lat": lat, "lon": lon, "road_type": road}, timeout=120)
        r.raise_for_status()
        body = r.json()
        drift = body["drift"]
        print(f"{i:3d} {photo.name}: {body['priority_level']:9s} conf {body['mean_confidence']:.2f} "
              f"drift={drift['drift']} dispatched={drift.get('dispatched')}")
        if drift.get("dispatched"):
            print("Drift detected by the app: retraining workflow requested.")
    print(requests.get(f"{url}/monitoring", timeout=30).json())


if __name__ == "__main__":
    main()
