import ast
import json

from src.kaggle_job import build


def test_build_writes_runnable_kernel_with_config(tmp_path):
    out = build("retrain", 7, ["yolov8n"], tmp_path / "k", "abc1234")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] and meta["enable_internet"] and meta["is_private"]
    assert meta["dataset_sources"] == ["alishashamsi/road-damage-data"]
    code = (out / "train.py").read_text()
    ast.parse(code)  # valid Python
    assert '"mode": "retrain"' in code and '"epochs": 7' in code and "__CONFIG__" not in code
