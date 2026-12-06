"""Severity and repair-priority scoring for road damage detections.

The model returns boxes. This module turns them into a business decision:
how bad is the damage in this image, and how soon should it be repaired.

Rules (kept simple on purpose so the team can explain them in the viva):
  1. Each damage type has a base weight (a pothole is worse than a hairline crack).
  2. Bigger damage counts more (size factor from the share of the image the box covers).
  3. Severity of an image = sum of (weight x size factor x confidence) over its detections, capped at 10.
  4. Priority = severity x road importance (a main road is fixed before a side street).
"""

from __future__ import annotations

from dataclasses import dataclass

# Base weight per damage class. Names match the dataset labels (lowercase).
CLASS_WEIGHTS: dict[str, float] = {
    "longitudinal crack": 1.0,
    "transverse crack": 1.0,
    "alligator crack": 2.0,
    "pothole": 3.0,
    "potholes": 3.0,
}
DEFAULT_WEIGHT = 1.0

# How important the road is. Unknown roads are treated as normal streets.
ROAD_WEIGHTS: dict[str, float] = {
    "highway": 2.0,
    "main": 1.5,
    "street": 1.0,
}

# Box area as a share of the whole image (YOLO boxes are normalised 0 to 1).
SMALL_AREA = 0.01   # under 1% of the image
MEDIUM_AREA = 0.05  # 1% to 5% of the image

MAX_SEVERITY = 10.0


@dataclass
class Detection:
    class_name: str
    confidence: float
    width: float   # normalised box width, 0 to 1
    height: float  # normalised box height, 0 to 1

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {self.confidence}")
        if not (0.0 < self.width <= 1.0 and 0.0 < self.height <= 1.0):
            raise ValueError("width and height must be normalised values in (0, 1]")


def size_factor(width: float, height: float) -> float:
    """Return 1.0 for small damage, 1.5 for medium, 2.0 for large."""
    area = width * height
    if area < SMALL_AREA:
        return 1.0
    if area < MEDIUM_AREA:
        return 1.5
    return 2.0


def detection_score(det: Detection) -> float:
    weight = CLASS_WEIGHTS.get(det.class_name.strip().lower(), DEFAULT_WEIGHT)
    return weight * size_factor(det.width, det.height) * det.confidence


def severity_score(detections: list[Detection]) -> float:
    """Severity of one image on a 0 to 10 scale."""
    total = sum(detection_score(d) for d in detections)
    return round(min(total, MAX_SEVERITY), 2)


def severity_level(score: float) -> str:
    if score >= 6:
        return "High"
    if score >= 3:
        return "Medium"
    if score > 0:
        return "Low"
    return "None"


def priority_score(severity: float, road_type: str = "street") -> float:
    weight = ROAD_WEIGHTS.get(road_type.strip().lower(), ROAD_WEIGHTS["street"])
    return round(severity * weight, 2)


def priority_level(score: float) -> str:
    if score >= 9:
        return "Urgent"
    if score >= 5:
        return "High"
    if score >= 2:
        return "Medium"
    if score > 0:
        return "Low"
    return "No action"


def assess(detections: list[Detection], road_type: str = "street") -> dict:
    """One call for the API: everything the dashboard needs for an image."""
    sev = severity_score(detections)
    pri = priority_score(sev, road_type)
    return {
        "num_detections": len(detections),
        "severity_score": sev,
        "severity_level": severity_level(sev),
        "road_type": road_type,
        "priority_score": pri,
        "priority_level": priority_level(pri),
    }
