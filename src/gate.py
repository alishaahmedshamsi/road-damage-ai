"""The promotion gate: decides whether a newly trained model replaces Production.

Rule (kept simple so it can be explained in one sentence):
  promote the candidate only if it scores higher mAP50 on the fixed holdout set
  than the current champion AND it is fast enough on a CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_CPU_LATENCY_MS = 600.0   # the app runs on a free CPU
MIN_MAP50_GAIN = 0.0         # any real improvement counts


@dataclass
class Decision:
    promote: bool
    reason: str


def pick_candidate(models: dict[str, dict], max_latency_ms: float = MAX_CPU_LATENCY_MS) -> str:
    """Among models trained in one run, pick the best holdout mAP50 that is fast enough.
    If none is fast enough, pick the fastest so the gate can still reject it explicitly."""
    fast = {k: v for k, v in models.items() if v["cpu_latency_ms"] <= max_latency_ms}
    if not fast:
        return min(models, key=lambda k: models[k]["cpu_latency_ms"])
    return max(fast, key=lambda k: (fast[k]["holdout"]["all"]["map50"], -fast[k]["cpu_latency_ms"]))


def decide(candidate: dict, champion: dict | None,
           max_latency_ms: float = MAX_CPU_LATENCY_MS, min_gain: float = MIN_MAP50_GAIN) -> Decision:
    cand_map = candidate["holdout"]["all"]["map50"]
    if candidate["cpu_latency_ms"] > max_latency_ms:
        return Decision(False, f"too slow: {candidate['cpu_latency_ms']} ms > {max_latency_ms} ms")
    if champion is None:
        return Decision(True, f"no champion yet, candidate holdout mAP50 {cand_map:.3f}")
    champ_map = champion["holdout"]["all"]["map50"]
    if cand_map <= champ_map + min_gain:
        return Decision(False, f"not better: holdout mAP50 {cand_map:.3f} vs champion {champ_map:.3f}")
    return Decision(True, f"better: holdout mAP50 {cand_map:.3f} vs champion {champ_map:.3f}")
