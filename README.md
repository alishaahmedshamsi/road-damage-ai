# Road Damage Intelligence

Production-ready road damage detection for Karachi roads, built with Level 2 MLOps.
DevOps course project (Fall 2026), demo on 12 December 2026.

**Live app:** https://road-damage-ai.orangecoast-7f56a641.centralindia.azurecontainerapps.io

## Problem

Road repairs are prioritised by complaints, not data. This system detects road damage
(potholes and cracks) in photos, scores how severe it is, and ranks locations by repair
priority on a map.

## How it works

```
Kaggle data -> validate -> version (Kaggle Datasets + DVC hash) -> train on Kaggle GPU (YOLO)
  -> track and register (MLflow) -> test (pytest) -> CI/CD (GitHub Actions + Docker)
  -> serve (FastAPI + Streamlit map) -> monitor (confidence, latency, drift)
  -> drift detected -> retrain automatically -> compare with Production
  -> promote and redeploy, or reject
```

### Three automated loops

| Loop | Trigger | What happens |
|---|---|---|
| CI | Every push or pull request | Lint, unit tests, API tests, Docker build |
| CT (continuous training) | Drift alert, new data, or manual | Validate and version data, train on Kaggle, evaluate on the fixed holdout set, promote or reject |
| CD | A model is promoted | Build image, push to ghcr.io, roll out on Azure Container Apps by digest, smoke test |

## Data

Source: MWPD + RDD2022 India/Japan dataset (Kaggle, MIT licence), 15,164 YOLO-labelled
road images, four classes: longitudinal crack, transverse crack, alligator crack, pothole.

| Set | Purpose |
|---|---|
| `holdout` | Fixed test set, 1,186 images (8% of Japan and of India images). Never changes. Every model version is scored on it. |
| `v1` | 4,000 Japan road images. Trains the first Production model. |
| `v2` | 1,500 India road images, plus our own Karachi photos later. Arrives as "new data": South Asian roads differ from Japanese ones, so confidence drops, drift is detected and retraining starts. |

Versioned as a private Kaggle dataset (`road-damage-data`). The DVC hash of each set is
committed under `data/` so every model can be traced to the exact data it saw.

## Severity and priority

See `src/severity.py`.

- Base weight per damage type: pothole 3, alligator crack 2, longitudinal or transverse crack 1
- Size factor from the share of the image the damage covers: small 1, medium 1.5, large 2
- Severity = sum of weight x size x confidence, capped at 10 (Low, Medium, High)
- Priority = severity x road weight (highway 2, main road 1.5, street 1)

## Level 2 MLOps: how the loops run

```
                ┌──────────── Loop A: CI (every push) ────────────┐
 code push ──►  │ lint → unit tests (data, severity, gate, drift) │
                └─────────────────────────────────────────────────┘

 drift signal (app)  ─┐
 manual run           ┼─► Train, gate and deploy  (.github/workflows/train.yml)
                      │     1. unit tests
                      │     2. build Kaggle job → push → Kaggle GPU trains YOLOv8n / YOLOv8s
                      │     3. download weights + metrics (holdout: all / Japan / India)
                      │     4. log runs to MLflow (Databricks), register model version
                      │     5. GATE: better holdout mAP50 than champion AND fast on CPU?
                      │          yes → alias "champion" → Deploy   no → rejected, old model stays
                      ▼
                 Deploy champion (.github/workflows/deploy.yml)
                      fetch champion → build Docker app → ghcr.io → Azure Container Apps → smoke test /health

 Live app (Azure Container Apps, Central India): /predict, dashboard, monitoring
      every prediction logged → recent confidence < 80% of baseline → repository_dispatch
      "drift-detected" → Train, gate and deploy (mode retrain: Japan + India roads)
```

## Tech stack

| Need | Tool |
|---|---|
| Code, CI/CD, orchestration | GitHub, GitHub Actions |
| Data versioning | Kaggle Datasets (`road-damage-data`, zipped sets) + DVC md5 fingerprints in `data/` |
| GPU training | Kaggle notebooks, pushed and polled by GitHub Actions (Kaggle API) |
| Experiment tracking + model registry | MLflow on Databricks Free Edition (Unity Catalog, alias `champion`) |
| Model | Ultralytics YOLOv8n vs YOLOv8s |
| Serving | FastAPI + Gradio dashboard in one Docker container on Azure Container Apps (image on GitHub Container Registry) |
| Monitoring | Prediction log (SQLite): confidence, latency, errors, brightness, blur, priority |

## Project structure

```
src/
  split_data.py     create holdout, v1 (Japan) and v2 (India) sets, no duplicates
  validate.py       data quality checks, fails the pipeline on bad data
  severity.py       severity and repair priority scoring
  kaggle_job.py     build / wait for the Kaggle GPU training job
  registry.py       MLflow logging, model registry, gate, fetch champion
  gate.py           promotion rule
  monitor.py        prediction log, drift check, monitoring summary
  deploy_space.py   package app + champion model into a Docker build folder
  send_traffic.py   send real road photos to the live app (demo)
pipelines/
  prepare_data_kaggle.ipynb   data pipeline notebook (Kaggle)
  train_kernel.py             training job template (Kaggle GPU)
app/                FastAPI + dashboard, Dockerfile
tests/              unit tests run by CI and before every training run
.github/workflows/  ci.yml, train.yml, deploy.yml, simulate-traffic.yml
```

## Run locally

```bash
pip install -r requirements-dev.txt
pytest -v
```

## Demo script

1. Actions → **Train, gate and deploy** → mode `initial`: first model trained on Japan roads, promoted, deployed.
2. Open the app, upload a road photo: boxes, severity, priority, pin on the Karachi map.
3. Actions → **Simulate traffic** → `japan`: confidence stays near baseline (Monitoring tab: OK).
4. Actions → **Simulate traffic** → `india`: confidence drops → app detects drift → retraining starts by itself.
5. Watch **Train, gate and deploy** run on its own: retrain on Japan + India, gate compares with the champion,
   new version promoted and redeployed. Model tab shows the new version.

## Team

| Member | Ownership |
|---|---|
| Alisha Ahmed Shamsi | Integration, severity logic, demo |
| Hania Syed | Data pipeline, validation, DVC |
| Anas Raza | Training, MLflow, model registry |
| Hassam Ahmed | FastAPI, Streamlit, Docker, CI/CD |
| Hadi | Monitoring, drift detection, retraining loop |
