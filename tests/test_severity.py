import pytest

from src.severity import (
    Detection,
    assess,
    priority_level,
    priority_score,
    severity_level,
    severity_score,
    size_factor,
)


def test_size_factor_buckets():
    assert size_factor(0.05, 0.05) == 1.0   # 0.25% of image: small
    assert size_factor(0.2, 0.1) == 1.5     # 2%: medium
    assert size_factor(0.5, 0.5) == 2.0     # 25%: large


def test_no_detections_means_no_action():
    result = assess([], road_type="main")
    assert result["severity_score"] == 0
    assert result["severity_level"] == "None"
    assert result["priority_level"] == "No action"


def test_large_pothole_is_worse_than_small_crack():
    pothole = Detection("pothole", 0.9, 0.5, 0.5)
    crack = Detection("longitudinal crack", 0.9, 0.05, 0.05)
    assert severity_score([pothole]) > severity_score([crack])


def test_severity_is_capped_at_ten():
    many = [Detection("pothole", 1.0, 0.5, 0.5) for _ in range(10)]
    assert severity_score(many) == 10


def test_main_road_gets_higher_priority_than_street():
    assert priority_score(5, "main") > priority_score(5, "street")


def test_unknown_road_type_defaults_to_street():
    assert priority_score(4, "unknown") == priority_score(4, "street")


def test_class_name_is_case_insensitive():
    a = severity_score([Detection("Pothole", 0.8, 0.3, 0.3)])
    b = severity_score([Detection("pothole", 0.8, 0.3, 0.3)])
    assert a == b


@pytest.mark.parametrize("score,level", [(0, "None"), (1, "Low"), (3, "Medium"), (7, "High")])
def test_severity_levels(score, level):
    assert severity_level(score) == level


@pytest.mark.parametrize("score,level", [(0, "No action"), (1, "Low"), (3, "Medium"),
                                         (6, "High"), (12, "Urgent")])
def test_priority_levels(score, level):
    assert priority_level(score) == level


def test_invalid_confidence_rejected():
    with pytest.raises(ValueError):
        Detection("pothole", 1.5, 0.1, 0.1)
