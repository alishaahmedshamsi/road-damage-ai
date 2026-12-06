from src.gate import decide, pick_candidate


def m(map50, ms=100.0, india=0.1):
    return {"holdout": {"all": {"map50": map50}, "india": {"map50": india}}, "cpu_latency_ms": ms}


def test_first_model_is_promoted():
    d = decide(m(0.4), None)
    assert d.promote and "no champion" in d.reason


def test_better_model_is_promoted():
    assert decide(m(0.5), m(0.4)).promote


def test_worse_or_equal_model_is_rejected():
    assert not decide(m(0.39), m(0.4)).promote
    assert not decide(m(0.4), m(0.4)).promote


def test_slow_model_is_rejected_even_if_better():
    d = decide(m(0.9, ms=5000), m(0.4))
    assert not d.promote and "too slow" in d.reason


def test_pick_candidate_prefers_accuracy_within_latency_budget():
    models = {"yolov8n": m(0.40, 80), "yolov8s": m(0.45, 200)}
    assert pick_candidate(models) == "yolov8s"
    assert pick_candidate(models, max_latency_ms=100) == "yolov8n"


def test_pick_candidate_falls_back_to_fastest():
    models = {"a": m(0.4, 900), "b": m(0.5, 800)}
    assert pick_candidate(models, max_latency_ms=100) == "b"
