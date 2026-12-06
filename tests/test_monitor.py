from src.monitor import Store, drift_status, summary


def fill(store, conf, n, **extra):
    for _ in range(n):
        store.log(model_version="1", lat=24.8, lon=67.0, road_type="street", num_detections=1,
                  mean_conf=conf, severity_score=3, severity_level="Medium", priority_score=3,
                  priority_level="Medium", latency_ms=120, brightness=100, blur=50, error=None, **extra)


def test_no_drift_with_too_few_samples():
    s = Store()
    fill(s, 0.1, 5)
    assert drift_status(s.rows(), 0.5, min_samples=20)["drift"] is False


def test_no_drift_when_confidence_is_normal():
    s = Store()
    fill(s, 0.48, 25)
    assert drift_status(s.rows(), 0.5, ratio=0.8, min_samples=20)["drift"] is False


def test_drift_when_confidence_drops():
    s = Store()
    fill(s, 0.5, 20)   # older, normal traffic
    fill(s, 0.2, 20)   # newest, unfamiliar roads
    st = drift_status(s.rows(), 0.5, ratio=0.8, min_samples=20)
    assert st["drift"] is True and st["recent_conf"] == 0.2


def test_errors_are_ignored_for_drift_but_counted():
    s = Store()
    fill(s, 0.5, 20)
    s.log(error="boom", latency_ms=5, mean_conf=0.0, priority_level=None)
    assert summary(s.rows())["errors"] == 1
    assert drift_status(s.rows(), 0.5)["samples"] == 20


def test_summary_counts_high_priority():
    s = Store()
    fill(s, 0.5, 3)
    s.log(mean_conf=0.6, latency_ms=100, priority_level="Urgent", priority_score=12)
    out = summary(s.rows())
    assert out["predictions"] == 4 and out["high_priority_locations"] == 1
