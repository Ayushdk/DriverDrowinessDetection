from src.fatigue.behavior_memory import WindowStats
from src.fatigue.fatigue_engine import FatigueEngine
from src.services.alert_manager import AlertManager


def test_alert_manager_warning_visual():
    manager = AlertManager("missing.wav", min_interval_sec=0)
    result = FatigueEngine().compute(
        WindowStats(current_eye_closure_duration_sec=3.0),
        WindowStats(avg_cnn_sleepy_prob=1, eye_closure_duration_sec=30),
        WindowStats(),
        None,
        0,
    )
    events = manager.evaluate(result, None)
    assert any(event.alert_type == "visual" and event.severity == "High Risk" for event in events)


def test_eight_second_eye_closure_triggers_alarm_regardless_of_long_history():
    manager = AlertManager("missing.wav", min_interval_sec=0)
    result = FatigueEngine().compute(
        WindowStats(current_eye_closure_duration_sec=8.0),
        WindowStats(),
        WindowStats(avg_cnn_sleepy_prob=0.0, eye_closure_duration_sec=0.0),
        None,
        0.0,
    )
    events = manager.evaluate(result, None)
    assert result.risk_level == "Critical"
    assert any(event.alert_type in {"audio", "voice"} and event.severity == "Critical" for event in events)
