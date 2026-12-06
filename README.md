# Road Damage Intelligence

Production-ready road damage detection for Karachi roads, built with Level 2 MLOps.
DevOps course project (Fall 2026), demo on 12 December 2026.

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
| CD | A model is promoted | Build image, deploy to Hugging Face Spaces, smoke test |

## Data

Source: MWPD + RDD2022 India/Japan dataset (Kaggle, MIT licence), 15,164 YOLO-labelled
road images, four classes: longitudinal crack, transverse crack, alligator crack, pothole.

| Set | Purpose |
|---|---|
| `holdout` | Fixed test set (8% of Japan and of India images). Never changes. Every model version is scored on it. |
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

## Tech stack

| Need | Tool |
|---|---|
| Code and automation | GitHub, GitHub Actions |
| Data versioning | Kaggle Datasets (versioned store, next to the GPU) + DVC hashes committed in Git |
| Experiment tracking and model registry | MLflow on Databricks Free Edition |
| GPU training | Kaggle notebooks, triggered through the Kaggle API |
| Model | Ultralytics YOLO (v8n vs v8s) |
| Serving | FastAPI, Streamlit, Docker, Hugging Face Spaces |

## Project structure

```
src/
  split_data.py   create holdout, v1 and v2 sets
  validate.py     data quality checks, fails the pipeline on bad data
  severity.py     severity and repair priority scoring
tests/            unit tests run by CI
.github/workflows/
  ci.yml          lint and test on every push
```

## Run locally

```bash
pip install -r requirements-dev.txt
pytest -v

# after downloading the dataset into data/raw
python -m src.split_data --source data/raw --out data --seed 42
python -m src.validate --data data/v1 --num-classes 4 --report reports/validation_v1.json
```

## Team

| Member | Ownership |
|---|---|
| Alisha Ahmed Shamsi | Integration, severity logic, demo |
| TBD | Data pipeline, validation, DVC |
| TBD | Training, MLflow, model registry |
| TBD | FastAPI, Streamlit, Docker, CI/CD |
| TBD | Monitoring, drift detection, retraining loop |
