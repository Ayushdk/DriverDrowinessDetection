import csv
import sqlite3
import threading

from hypothesis import HealthCheck, given, settings, strategies as st

from src.services.data_logger import DataLogger, LogEvent, SessionSummary


@given(
    fatigue=st.floats(0, 1, allow_nan=False, allow_infinity=False),
    safety=st.integers(0, 100),
    ear=st.floats(0, 1, allow_nan=False, allow_infinity=False),
    mar=st.floats(0, 1, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=500, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_csv_round_trip(tmp_path, fatigue, safety, ear, mar):
    # Feature: ai-driver-monitoring-system, Property 10: Data logger CSV round-trip
    logger = DataLogger(str(tmp_path / "events.csv"), str(tmp_path / "sessions.db"))
    event = LogEvent(1.0, "session", "visual", "Warning", fatigue, safety, ear, mar, 1.0, 2.0, 3.0, 0.4)
    logger.log_event(event)
    logger.close()
    with (tmp_path / "events.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = rows[-1]
    assert row["session_id"] == event.session_id
    assert row["event_type"] == event.event_type
    assert abs(float(row["fatigue_score"]) - fatigue) < 1e-9
    assert int(row["safety_score"]) == safety
    assert abs(float(row["ear"]) - ear) < 1e-9
    assert abs(float(row["mar"]) - mar) < 1e-9


def test_sqlite_session_write_can_run_from_different_thread(tmp_path):
    logger = DataLogger(str(tmp_path / "events.csv"), str(tmp_path / "sessions.db"))
    summary = SessionSummary(
        session_id="threaded-session",
        start_time=1.0,
        end_time=11.0,
        duration_seconds=10.0,
        max_fatigue_score=0.7,
        min_safety_score=84,
        total_alerts=2,
        total_yawns=1,
        total_blinks=5,
        total_distractions=3,
        final_risk_level="High Risk",
    )
    errors = []

    def worker():
        try:
            logger.end_session(summary)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    logger.close()

    assert errors == []
    with sqlite3.connect(tmp_path / "sessions.db") as conn:
        row = conn.execute(
            "SELECT session_id, min_safety_score, final_risk_level FROM sessions WHERE session_id = ?",
            (summary.session_id,),
        ).fetchone()
    assert row == ("threaded-session", 84, "High Risk")
