from hypothesis import given, settings, strategies as st

from src.fatigue.safety_score import SafetyScore


@given(st.lists(st.sampled_from(list(SafetyScore.PENALTIES.keys()) + ["unknown"]), min_size=0, max_size=200))
@settings(max_examples=500)
def test_safety_score_monotonic(events):
    # Feature: ai-driver-monitoring-system, Property 4: Safety score is monotonically non-increasing
    score = SafetyScore()
    previous = score.score
    for event in events:
        score.apply_penalty(event)
        assert score.score <= previous
        assert score.score >= 0
        previous = score.score
