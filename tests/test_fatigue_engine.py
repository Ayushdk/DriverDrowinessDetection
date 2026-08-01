import time

from hypothesis import given, settings, strategies as st

from src.fatigue.behavior_memory import Baseline, WindowStats
from src.fatigue.fatigue_engine import FatigueEngine, classify_risk


@given(
    cnn=st.floats(0, 1),
    closure=st.floats(0, 30),
    yawn=st.floats(0, 6),
    head=st.floats(0, 30),
    distraction=st.floats(0, 30),
)
@settings(max_examples=500)
def test_fatigue_confidence_in_range(cnn, closure, yawn, head, distraction):
    # Feature: ai-driver-monitoring-system, Property 1: Fatigue confidence is always in range
    engine = FatigueEngine()
    immediate = WindowStats(eye_closure_duration_sec=closure, current_eye_closure_duration_sec=closure)
    short = WindowStats(avg_cnn_sleepy_prob=cnn, yawn_rate_per_5min=yawn, head_down_duration_sec=head, distraction_duration_sec=distraction)
    long = WindowStats()
    result = engine.compute(immediate, short, long, Baseline(ear=0.18, mar=0.3, blink_rate=12, calibration_complete=True), 0)
    assert 0.0 <= result.fatigue_confidence <= 1.0


@given(score=st.floats(0, 1))
@settings(max_examples=500)
def test_risk_level_consistency(score):
    # Feature: ai-driver-monitoring-system, Property 2: Risk level is always consistent with fatigue score
    level, _ = classify_risk(score)
    if score <= 0.30:
        assert level == "Safe"
    elif score <= 0.60:
        assert level == "Warning"
    elif score <= 0.80:
        assert level == "High Risk"
    else:
        assert level == "Critical"


def test_weights_sum_to_one():
    # Feature: ai-driver-monitoring-system, Property 3: Fatigue formula weights sum to 1.0
    assert sum(FatigueEngine.WEIGHTS.values()) == 1.0


def test_recovery_monotonic():
    # Feature: ai-driver-monitoring-system, Property 9: Recovery logic is monotonically decreasing
    engine = FatigueEngine(recovery_period_sec=0.0, recovery_decay_per_sec=1.0)
    engine._symptom_free_since = time.time() - 1
    previous = 0.8
    scores = []
    for _ in range(5):
        result = engine.compute(WindowStats(), WindowStats(), WindowStats(), None, previous)
        scores.append(result.fatigue_confidence)
        previous = result.fatigue_confidence
        time.sleep(0.001)
    assert all(a >= b for a, b in zip(scores, scores[1:]))


def test_three_second_eye_closure_triggers_warning_or_higher():
    result = FatigueEngine().compute(
        WindowStats(current_eye_closure_duration_sec=3.0),
        WindowStats(),
        WindowStats(),
        None,
        0.0,
    )
    assert result.fatigue_confidence >= 0.75
    assert result.risk_level in {"High Risk", "Critical"}
    assert result.override_reason == "eye_closure>=3s"


def test_five_second_eye_closure_triggers_critical():
    result = FatigueEngine().compute(
        WindowStats(current_eye_closure_duration_sec=5.0),
        WindowStats(),
        WindowStats(),
        None,
        0.0,
    )
    assert result.fatigue_confidence >= 0.90
    assert result.risk_level == "Critical"
    assert result.override_reason == "eye_closure>=5s"


def test_eight_second_eye_closure_forces_max_fatigue():
    result = FatigueEngine().compute(
        WindowStats(current_eye_closure_duration_sec=8.0),
        WindowStats(),
        WindowStats(avg_cnn_sleepy_prob=0.0),
        None,
        0.0,
    )
    assert result.fatigue_confidence == 1.0
    assert result.risk_level == "Critical"
    assert result.override_reason == "eye_closure>=8s"
