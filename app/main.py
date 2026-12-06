"""Road Damage Intelligence: live app.

One process, one port (Hugging Face Spaces):
  FastAPI   /predict  /health  /monitoring  /docs
  Gradio    /         dashboard: Detect, Repair map, Monitoring, Model

Every prediction is logged. When recent confidence drops below 80% of the
model's baseline, the app asks GitHub to start the retraining workflow
(repository_dispatch "drift-detected"). That closes the MLOps loop.
"""

from __future__ import annotations

import io
import json
import os
import random
import threading
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image
from ultralytics import YOLO

from monitor import Store, drift_status, summary
from severity import Detection, assess

HERE = Path(__file__).parent
MODEL_DIR = HERE / "model"
INFO = json.loads((MODEL_DIR / "model_info.json").read_text())
MODEL = YOLO(str(MODEL_DIR / "best.pt"))
STORE = Store(os.getenv("DB_PATH", "/tmp/predictions.db"))
BASELINE = float(INFO["baseline_confidence"])
DRIFT_RATIO = float(os.getenv("DRIFT_RATIO", "0.8"))
DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", "20"))
GH_REPO = os.getenv("GITHUB_REPO", "alishaahmedshamsi/road-damage-ai")
GH_TOKEN = os.getenv("GH_DISPATCH_TOKEN")
COOLDOWN_S = int(os.getenv("DRIFT_COOLDOWN_S", "3600"))
KARACHI = (24.8607, 67.0011)
_state = {"last_dispatch": 0.0, "dispatches": []}


def image_stats(rgb: np.ndarray) -> tuple[float, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return round(float(gray.mean()), 1), round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)


def maybe_dispatch_retrain() -> dict:
    status = drift_status(STORE.rows(DRIFT_WINDOW * 3), BASELINE, DRIFT_RATIO, DRIFT_WINDOW)
    status["dispatched"] = False
    if not status["drift"]:
        return status
    if time.time() - _state["last_dispatch"] < COOLDOWN_S:
        status["note"] = "retraining already requested recently"
        return status
    if not GH_TOKEN:
        status["note"] = "GH_DISPATCH_TOKEN not set, cannot start retraining"
        return status
    _state["last_dispatch"] = time.time()

    def _send():
        r = requests.post(f"https://api.github.com/repos/{GH_REPO}/dispatches", timeout=15,
                          headers={"Authorization": f"Bearer {GH_TOKEN}",
                                   "Accept": "application/vnd.github+json"},
                          json={"event_type": "drift-detected",
                                "client_payload": {"reason": status["reason"],
                                                   "model_version": INFO["version"]}})
        _state["dispatches"].append({"ts": time.time(), "http_status": r.status_code,
                                     "reason": status["reason"]})

    threading.Thread(target=_send, daemon=True).start()
    status["dispatched"] = True
    return status


def predict_image(img: Image.Image, lat: float | None, lon: float | None, road_type: str):
    rgb = np.array(img.convert("RGB"))
    if lat is None or lon is None:
        lat = KARACHI[0] + random.uniform(-0.08, 0.08)
        lon = KARACHI[1] + random.uniform(-0.08, 0.08)
    brightness, blur = image_stats(rgb)
    t0 = time.time()
    try:
        r = MODEL.predict(rgb, conf=0.25, verbose=False, device="cpu")[0]
    except Exception as exc:  # logged so the error rate shows on the dashboard
        STORE.log(model_version=str(INFO["version"]), lat=lat, lon=lon, road_type=road_type,
                  latency_ms=(time.time() - t0) * 1000, brightness=brightness, blur=blur,
                  error=str(exc)[:200], num_detections=0, mean_conf=0.0)
        raise
    latency = round((time.time() - t0) * 1000, 1)
    dets = [Detection(MODEL.names[int(c)], float(cf), float(b[2]), float(b[3]))
            for c, cf, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xywhn)]
    result = assess(dets, road_type)
    mean_conf = round(sum(d.confidence for d in dets) / len(dets), 4) if dets else 0.0
    STORE.log(model_version=str(INFO["version"]), lat=lat, lon=lon, road_type=road_type,
              num_detections=len(dets), mean_conf=mean_conf, severity_score=result["severity_score"],
              severity_level=result["severity_level"], priority_score=result["priority_score"],
              priority_level=result["priority_level"], latency_ms=latency, brightness=brightness,
              blur=blur, error=None)
    drift = maybe_dispatch_retrain()
    payload = {**result, "detections": [{"class": d.class_name, "confidence": round(d.confidence, 3)}
                                         for d in dets],
               "mean_confidence": mean_conf, "latency_ms": latency, "lat": lat, "lon": lon,
               "model_version": INFO["version"], "drift": drift}
    annotated = Image.fromarray(r.plot()[:, :, ::-1])
    return annotated, payload


# ---------------- API ----------------
api = FastAPI(title="Road Damage Intelligence API", version=str(INFO["version"]))


@api.get("/health")
def health():
    return {"status": "ok", "model_version": INFO["version"], "architecture": INFO.get("architecture")}


@api.post("/predict")
async def predict(file: UploadFile = File(...), lat: float | None = Form(None),  # noqa: B008
                  lon: float | None = Form(None), road_type: str = Form("street")):
    img = Image.open(io.BytesIO(await file.read()))
    _, payload = predict_image(img, lat, lon, road_type)
    return payload


@api.get("/monitoring")
def monitoring():
    rows = STORE.rows()
    return {"model": {"version": INFO["version"], "baseline_confidence": BASELINE},
            "summary": summary(rows),
            "drift": drift_status(STORE.rows(DRIFT_WINDOW * 3), BASELINE, DRIFT_RATIO, DRIFT_WINDOW),
            "retrain_requests": _state["dispatches"]}


# ---------------- Dashboard ----------------
COLORS = {"Urgent": "darkred", "High": "red", "Medium": "orange", "Low": "green", "No action": "gray"}


def ui_detect(img, lat, lon, road_type):
    if img is None:
        return None, "Upload a road photo first."
    annotated, p = predict_image(img, lat or None, lon or None, road_type)
    found = ", ".join(f"{d['class']} ({d['confidence']:.2f})" for d in p["detections"]) or "no damage found"
    text = (f"### Priority: **{p['priority_level']}** (score {p['priority_score']})\n"
            f"Severity: **{p['severity_level']}** ({p['severity_score']}/10) · Road: {p['road_type']}\n\n"
            f"Detections: {found}\n\n"
            f"Confidence {p['mean_confidence']:.2f} · {p['latency_ms']} ms · model v{p['model_version']}")
    if p["drift"].get("dispatched"):
        text += "\n\n⚠️ **Drift detected. Retraining has been started automatically.**"
    return annotated, text


def ui_map():
    import folium

    rows = [r for r in STORE.rows() if not r["error"]]
    fmap = folium.Map(location=KARACHI, zoom_start=11)
    for r in rows:
        folium.CircleMarker([r["lat"], r["lon"]], radius=6 + (r["priority_score"] or 0),
                            color=COLORS.get(r["priority_level"], "gray"), fill=True, fill_opacity=0.7,
                            popup=f"{r['priority_level']} · severity {r['severity_score']}").add_to(fmap)
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("priority_score", ascending=False)[
            ["priority_level", "priority_score", "severity_level", "num_detections", "road_type", "lat", "lon"]]
    return fmap._repr_html_(), table


def ui_monitoring():
    rows = STORE.rows()
    s = summary(rows)
    d = drift_status(STORE.rows(DRIFT_WINDOW * 3), BASELINE, DRIFT_RATIO, DRIFT_WINDOW)
    flag = "🔴 DRIFT" if d["drift"] else "🟢 OK"
    text = (f"### Drift status: {flag}\n{d['reason']}\n\n"
            f"Predictions: {s.get('predictions', 0)} · Errors: {s.get('errors', 0)} · "
            f"Latency p50/p95: {s.get('latency_p50_ms')}/{s.get('latency_p95_ms')} ms · "
            f"High-priority locations: {s.get('high_priority_locations', 0)}\n\n"
            f"Retraining requests sent: {len(_state['dispatches'])}")
    df = pd.DataFrame(reversed(rows))
    if df.empty:
        df = pd.DataFrame({"n": [], "confidence": [], "baseline": []})
    else:
        df = pd.DataFrame({"n": range(1, len(df) + 1), "confidence": df["mean_conf"].fillna(0),
                           "baseline": BASELINE})
    return text, df, df


def model_card():
    h = INFO["holdout"]
    return (f"### Production model: version {INFO['version']} ({INFO.get('architecture')})\n"
            f"Trained in mode `{INFO.get('mode')}` · git `{str(INFO.get('git_sha'))[:7]}`\n\n"
            "| Holdout set | mAP50 | mAP50-95 | Precision | Recall |\n|---|---|---|---|---|\n"
            + "\n".join(f"| {k} | {v['map50']} | {v['map50_95']} | {v['precision']} | {v['recall']} |"
                        for k, v in h.items())
            + f"\n\nCPU latency: {INFO['cpu_latency_ms']} ms/image · Baseline confidence: {BASELINE}\n\n"
            + "Data versions (DVC md5): " + ", ".join(f"{k} `{v[:10]}`" for k, v in INFO.get("data", {}).items()))


with gr.Blocks(title="Road Damage Intelligence") as demo:
    gr.Markdown("# 🛣️ Road Damage Intelligence\nDetect road damage, score severity, prioritise repairs "
                "in Karachi. Level 2 MLOps: drift triggers automatic retraining.")
    with gr.Tab("Detect"):
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Road photo")
                with gr.Row():
                    lat = gr.Number(label="Latitude (optional)")
                    lon = gr.Number(label="Longitude (optional)")
                road = gr.Dropdown(["street", "main", "highway"], value="street", label="Road type")
                btn = gr.Button("Analyse", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Detections")
                out_md = gr.Markdown()
        btn.click(ui_detect, [inp, lat, lon, road], [out_img, out_md])
    with gr.Tab("Repair map"):
        map_btn = gr.Button("Refresh map")
        map_html = gr.HTML()
        map_table = gr.Dataframe(label="Repair queue (highest priority first)")
        map_btn.click(ui_map, None, [map_html, map_table])
    with gr.Tab("Monitoring"):
        mon_btn = gr.Button("Refresh")
        mon_md = gr.Markdown()
        conf_plot = gr.LinePlot(x="n", y="confidence", title="Mean confidence per prediction")
        base_plot = gr.LinePlot(x="n", y="baseline", title="Baseline (holdout) confidence")
        mon_btn.click(ui_monitoring, None, [mon_md, conf_plot, base_plot])
    with gr.Tab("Model"):
        gr.Markdown(model_card())

app = gr.mount_gradio_app(api, demo, path="/")
