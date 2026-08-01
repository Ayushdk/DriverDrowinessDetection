from hypothesis import given, settings, strategies as st

from src.fatigue.fatigue_predictor import FatiguePredictor


@given(st.lists(st.floats(0, 1, allow_nan=False, allow_infinity=False), min_size=4, max_size=60))
@settings(max_examples=500)
def test_prediction_clamping(scores):
    # Feature: ai-driver-monitoring-system, Property 8: Fatigue predictor output clamping
    predictor = FatiguePredictor()
    for i, score in enumerate(scores):
        predictor.update(i * 10.0, score)
    prediction = predictor.predict()
    assert prediction is not None
    assert 0.0 <= prediction.predicted_score <= 1.0


def test_prediction_unavailable_before_30_seconds():
    predictor = FatiguePredictor()
    predictor.update(0.0, 0.1)
    predictor.update(10.0, 0.2)
    assert predictor.predict() is None
