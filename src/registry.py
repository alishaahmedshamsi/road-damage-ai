"""Experiment tracking, model registry and promotion, on Databricks MLflow.

    python -m src.registry register --output build/output --mode initial
        logs every trained model as an MLflow run, registers the best one as a new
        version of the model, runs the gate against the current champion, and moves
        the "champion" alias if the gate says promote. Writes build/decision.json.

    python -m src.registry fetch-champion --out app/model
        downloads the champion weights + metadata for the app image.

Needs DATABRICKS_HOST and DATABRICKS_TOKEN.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from src.gate import decide, pick_candidate

EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "/Shared/road-damage-ai")
MODEL_NAME = os.getenv("MODEL_NAME", "workspace.default.road_damage_detector")
ALIAS = "champion"
ROOT = Path(__file__).resolve().parent.parent


def _mlflow():
    import mlflow

    if os.getenv("MLFLOW_LOCAL_URI"):  # local testing without Databricks
        mlflow.set_tracking_uri(os.environ["MLFLOW_LOCAL_URI"])
        mlflow.set_registry_uri(os.environ["MLFLOW_LOCAL_URI"])
        return mlflow
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    return mlflow


def data_fingerprints() -> dict[str, str]:
    """DVC md5 of each data set, from the .dvc files committed in data/."""
    out = {}
    for f in sorted((ROOT / "data").glob("*.dvc")):
        for line in f.read_text().splitlines():
            if "md5:" in line:
                out[f.stem] = line.split("md5:")[1].strip()
    return out


def _flatten(prefix: str, d: dict, out: dict) -> dict:
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            _flatten(key + "_", v, out)
        elif isinstance(v, (int, float)):
            out[key] = v
    return out


def champion_info(client) -> tuple[object | None, dict | None]:
    from mlflow.exceptions import MlflowException

    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except MlflowException:  # no champion yet (or the model does not exist yet)
        return None, None
    import mlflow

    metrics_json = mlflow.artifacts.download_artifacts(run_id=mv.run_id,
                                                       artifact_path="metrics/model_metrics.json")
    return mv, json.loads(Path(metrics_json).read_text())


def register(output: Path, mode: str) -> dict:
    mlflow = _mlflow()
    import pandas as pd
    from mlflow.models import infer_signature

    from src.yolo_pyfunc import YoloModel

    client = mlflow.MlflowClient()
    mlflow.set_experiment(EXPERIMENT)
    summary = json.loads((output / "metrics.json").read_text())
    models = summary["models"]
    candidate_name = pick_candidate(models)
    fingerprints = data_fingerprints()
    git_sha = summary["config"].get("git_sha", "local")
    signature = infer_signature(pd.DataFrame({"image_b64": ["..."]}),
                                pd.DataFrame({"detections": ["[]"]}))

    candidate_version = None
    run_ids = {}
    for name, m in models.items():
        with mlflow.start_run(run_name=f"{mode}-{name}-{git_sha[:7]}") as run:
            run_ids[name] = run.info.run_id
            mlflow.log_params({"mode": mode, "architecture": name, "epochs": summary["config"]["epochs"],
                               "train_images": summary["counts"]["train"],
                               "val_images": summary["counts"]["val"], "git_sha": git_sha,
                               **{f"data_{k}_md5": v for k, v in fingerprints.items()}})
            mlflow.log_metrics(_flatten("", m, {}))
            mlflow.set_tags({"candidate": str(name == candidate_name), "mode": mode})
            metrics_file = output / name / "model_metrics.json"
            metrics_file.write_text(json.dumps({**m, "architecture": name, "mode": mode,
                                                "data": fingerprints, "git_sha": git_sha}, indent=2))
            mlflow.log_artifact(str(metrics_file), "metrics")
            mlflow.log_artifact(str(output / name / "best.pt"), "weights")
            if name == candidate_name:
                info = mlflow.pyfunc.log_model(
                    artifact_path="model", python_model=YoloModel(),
                    artifacts={"weights": str(output / name / "best.pt")},
                    code_paths=[str(ROOT / "src" / "yolo_pyfunc.py")],
                    signature=signature, pip_requirements=["ultralytics>=8.3,<9", "pandas", "pillow"])
                candidate_version = mlflow.register_model(info.model_uri, MODEL_NAME)

    champ_mv, champ_metrics = champion_info(client)
    decision = decide(models[candidate_name], champ_metrics)
    version = candidate_version.version
    client.set_model_version_tag(MODEL_NAME, version, "gate_decision",
                                 "promoted" if decision.promote else "rejected")
    client.set_model_version_tag(MODEL_NAME, version, "gate_reason", decision.reason)
    if decision.promote:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version)

    result = {
        "promote": decision.promote,
        "reason": decision.reason,
        "candidate": {"architecture": candidate_name, "version": version, **models[candidate_name]},
        "champion_before": None if champ_mv is None else {"version": champ_mv.version, **champ_metrics},
        "all_models": {k: {"holdout_map50": v["holdout"]["all"]["map50"],
                           "india_map50": v["holdout"]["india"]["map50"],
                           "cpu_latency_ms": v["cpu_latency_ms"]} for k, v in models.items()},
        "mode": mode,
        "data": fingerprints,
    }
    return result


def fetch_champion(out: Path) -> dict:
    mlflow = _mlflow()
    client = mlflow.MlflowClient()
    mv, metrics = champion_info(client)
    if mv is None:
        raise SystemExit("no champion model registered yet")
    out.mkdir(parents=True, exist_ok=True)
    weights = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="weights/best.pt")
    shutil.copy2(weights, out / "best.pt")
    info = {"version": int(mv.version), "model_name": MODEL_NAME, "run_id": mv.run_id,
            "architecture": metrics.get("architecture"), "mode": metrics.get("mode"),
            "holdout": metrics["holdout"], "cpu_latency_ms": metrics["cpu_latency_ms"],
            "baseline_confidence": metrics["baseline_confidence_japan"],
            "data": metrics.get("data", {}), "git_sha": metrics.get("git_sha")}
    (out / "model_info.json").write_text(json.dumps(info, indent=2))
    return info


def markdown_summary(r: dict) -> str:
    icon = "✅ PROMOTED" if r["promote"] else "❌ REJECTED"
    lines = [f"## Model gate: {icon}", "", f"**Reason:** {r['reason']}", "",
             (f"Mode: `{r['mode']}` · Candidate: `{r['candidate']['architecture']}` "
              f"registered as version **{r['candidate']['version']}**"), "",
             "| Model | Holdout mAP50 | India mAP50 | CPU ms/image |", "|---|---|---|---|"]
    for k, v in r["all_models"].items():
        lines.append(f"| {k} | {v['holdout_map50']:.3f} | {v['india_map50']:.3f} | {v['cpu_latency_ms']} |")
    if r["champion_before"]:
        c = r["champion_before"]
        lines += ["", (f"Previous champion: version {c['version']}, holdout mAP50 "
                       f"{c['holdout']['all']['map50']:.3f}, India mAP50 {c['holdout']['india']['map50']:.3f}")]
    lines += ["", "Data fingerprints (DVC md5): " + ", ".join(f"{k} `{v[:10]}`" for k, v in r["data"].items())]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("--output", default="build/output")
    r.add_argument("--mode", default="initial")
    r.add_argument("--decision", default="build/decision.json")
    f = sub.add_parser("fetch-champion")
    f.add_argument("--out", default="app/model")
    args = p.parse_args()

    if args.cmd == "register":
        result = register(Path(args.output), args.mode)
        Path(args.decision).parent.mkdir(parents=True, exist_ok=True)
        Path(args.decision).write_text(json.dumps(result, indent=2))
        md = markdown_summary(result)
        print(md)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
                fh.write(md + "\n")
        if os.getenv("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
                fh.write(f"promote={'true' if result['promote'] else 'false'}\n")
    else:
        print(json.dumps(fetch_champion(Path(args.out)), indent=2))
    sys.exit(0)


if __name__ == "__main__":
    main()
