"""Prediction log and drift check, used by the live app.

Every prediction is stored (time, location, confidence, latency, image stats,
severity). Drift = the average confidence of recent predictions falls well below
the confidence the model had on its own holdout data (the baseline saved at
training time). Lower confidence means the model is seeing roads it was not
trained on.
"""

from __future__ import annotations

import sqlite3
import statistics
import time
from pathlib import Path

COLUMNS = ["ts", "model_version", "lat", "lon", "road_type", "num_detections", "mean_conf",
           "severity_score", "severity_level", "priority_score", "priority_level", "latency_ms",
           "brightness", "blur", "error"]


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS predictions (ts REAL, model_version TEXT, lat REAL, lon REAL, "
            "road_type TEXT, num_detections INTEGER, mean_conf REAL, severity_score REAL, "
            "severity_level TEXT, priority_score REAL, priority_level TEXT, latency_ms REAL, "
            "brightness REAL, blur REAL, error TEXT)")
        self.conn.commit()

    def log(self, **row) -> None:
        row.setdefault("ts", time.time())
        values = [row.get(c) for c in COLUMNS]
        self.conn.execute(f"INSERT INTO predictions VALUES ({','.join('?' * len(COLUMNS))})", values)
        self.conn.commit()

    def rows(self, limit: int | None = None) -> list[dict]:
        sql = "SELECT * FROM predictions ORDER BY ts DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        cur = self.conn.execute(sql)
        return [dict(zip(COLUMNS, r)) for r in cur.fetchall()]


def drift_status(rows: list[dict], baseline_conf: float, ratio: float = 0.8,
                 min_samples: int = 20) -> dict:
    """Drift when recent mean confidence < ratio x baseline, over at least min_samples."""
    ok = [r for r in rows if not r.get("error")]
    if len(ok) < min_samples:
        return {"drift": False, "reason": f"need {min_samples} predictions, have {len(ok)}",
                "samples": len(ok), "recent_conf": None, "baseline_conf": baseline_conf}
    recent = statistics.mean(r["mean_conf"] or 0.0 for r in ok[:min_samples])
    threshold = baseline_conf * ratio
    drift = recent < threshold
    reason = (f"recent confidence {recent:.3f} {'<' if drift else '>='} threshold {threshold:.3f} "
              f"({ratio:.0%} of baseline {baseline_conf:.3f})")
    return {"drift": drift, "reason": reason, "samples": len(ok), "recent_conf": round(recent, 4),
            "baseline_conf": baseline_conf, "threshold": round(threshold, 4)}


def summary(rows: list[dict]) -> dict:
    if not rows:
        return {"predictions": 0}
    lat = sorted(r["latency_ms"] for r in rows if r["latency_ms"] is not None)
    errors = sum(1 for r in rows if r.get("error"))
    pct = (lambda q: lat[min(len(lat) - 1, int(q * len(lat)))]) if lat else (lambda q: None)
    return {
        "predictions": len(rows),
        "errors": errors,
        "error_rate": round(errors / len(rows), 4),
        "latency_p50_ms": pct(0.5),
        "latency_p95_ms": pct(0.95),
        "mean_confidence": round(statistics.mean(r["mean_conf"] or 0.0 for r in rows), 4),
        "high_priority_locations": sum(1 for r in rows if r["priority_level"] in ("Urgent", "High")),
    }
