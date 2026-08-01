from types import SimpleNamespace

from hypothesis import given, settings, strategies as st

from src.fatigue.behavior_memory import BehaviorMemory


def signal(timestamp, closed=False, yawn=False, distracted=False):
    return SimpleNamespace(
        timestamp=timestamp,
        ear=0.1 if closed else 0.3,
        mar=0.8 if yawn else 0.3,
        pitch=0.0,
        yaw=0.0,
        roll=0.0,
        cnn_sleepy_prob=0.0,
        cnn_awake_prob=1.0,
        cnn_model_confidence=0.5,
        model_loaded=False,
        eye_crop_shape=None,
        current_eye_closure_duration_sec=0.0,
        is_eye_closed=closed,
        is_yawning=yawn,
        is_distracted=distracted,
        is_head_down=False,
        annotated_frame=None,
    )


@given(st.lists(st.floats(0, 1000, allow_nan=False, allow_infinity=False), min_size=1, max_size=100).map(sorted))
@settings(max_examples=500)
def test_window_eviction(timestamps):
    # Feature: ai-driver-monitoring-system, Property 5: Behavioral memory window eviction
    memory = BehaviorMemory()
    for ts in timestamps:
        memory.update(signal(ts))
    latest = timestamps[-1]
    for name, seconds in memory.WINDOWS.items():
        assert all(item.timestamp >= latest - seconds for item in memory.buffers[name])


@given(st.lists(st.tuples(st.booleans(), st.booleans(), st.booleans()), min_size=1, max_size=100))
@settings(max_examples=500)
def test_session_totals_non_decreasing(flags):
    # Feature: ai-driver-monitoring-system, Property 11: Session totals are non-decreasing
    memory = BehaviorMemory()
    previous = memory.get_session_totals()
    for index, (closed, yawn, distracted) in enumerate(flags):
        memory.update(signal(float(index), closed, yawn, distracted))
        current = memory.get_session_totals()
        assert current.total_blinks >= previous.total_blinks
        assert current.total_yawns >= previous.total_yawns
        assert current.total_eye_closures >= previous.total_eye_closures
        assert current.total_distractions >= previous.total_distractions
        previous = current
