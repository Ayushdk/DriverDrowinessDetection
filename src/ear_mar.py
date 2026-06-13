from __future__ import annotations

from math import hypot
from typing import Sequence

Point = tuple[float, float] | tuple[float, float, float]

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
OUTER_MOUTH = [61, 291, 39, 181, 0, 17, 269, 405]


def _xy(point: Point) -> tuple[float, float]:
    return float(point[0]), float(point[1])


def _dist(a: Point, b: Point) -> float:
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return hypot(ax - bx, ay - by)


def compute_ear(landmarks: Sequence[Point], eye_indices: Sequence[int]) -> float:
    """Compute Eye Aspect Ratio using the standard 6-point formula."""
    if len(eye_indices) != 6:
        raise ValueError("eye_indices must contain exactly 6 landmark indices")
    p1, p2, p3, p4, p5, p6 = (landmarks[i] for i in eye_indices)
    horizontal = _dist(p1, p4)
    if horizontal == 0:
        return 0.0
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * horizontal)


def compute_mar(landmarks: Sequence[Point], mouth_indices: Sequence[int]) -> float:
    """Compute Mouth Aspect Ratio as vertical mouth opening over horizontal width."""
    if len(mouth_indices) < 8:
        raise ValueError("mouth_indices must contain at least 8 landmark indices")
    left, right, upper_l, lower_l, upper_c, lower_c, upper_r, lower_r = (
        landmarks[i] for i in mouth_indices[:8]
    )
    horizontal = _dist(left, right)
    if horizontal == 0:
        return 0.0
    vertical = (_dist(upper_l, lower_l) + _dist(upper_c, lower_c) + _dist(upper_r, lower_r)) / 3.0
    return vertical / horizontal
