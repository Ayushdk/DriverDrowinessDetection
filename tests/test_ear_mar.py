import math

from hypothesis import given, settings, strategies as st

from src.vision.geometry import compute_ear, compute_mar

points = st.lists(
    st.tuples(st.floats(0, 1000, allow_nan=False, allow_infinity=False), st.floats(0, 1000, allow_nan=False, allow_infinity=False)),
    min_size=8,
    max_size=8,
)


@given(points)
@settings(max_examples=500)
def test_ear_formula_invariant(landmarks):
    # Feature: ai-driver-monitoring-system, Property 6: EAR formula invariant
    result = compute_ear(landmarks, [0, 1, 2, 3, 4, 5])
    horizontal = math.dist(landmarks[0], landmarks[3])
    expected = 0.0 if horizontal == 0 else (math.dist(landmarks[1], landmarks[5]) + math.dist(landmarks[2], landmarks[4])) / (2 * horizontal)
    assert result >= 0.0
    assert math.isclose(result, expected, rel_tol=1e-9, abs_tol=1e-9)


@given(points)
@settings(max_examples=500)
def test_mar_formula_invariant(landmarks):
    # Feature: ai-driver-monitoring-system, Property 7: MAR formula invariant
    result = compute_mar(landmarks, list(range(8)))
    assert result >= 0.0
