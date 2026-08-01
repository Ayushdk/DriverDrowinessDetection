from __future__ import annotations

import time
from pathlib import Path
import logging

import cv2
import pandas as pd
import streamlit as st

from src.alert_system import AlertManager
from src.data_logger import DataLogger, LogEvent, SessionSummary
from src.driver_memory import BehaviorMemory
from src.eye_classifier import EyeClassifier
from src.face_analyzer import FaceAnalyzer, FrameSignal
from src.fatigue_engine import FatigueEngine, FatigueResult
from src.fatigue_predictor import FatiguePredictor
from src.report_generator import ReportGenerator
from src.safety_score import SafetyScore


st.set_page_config(page_title="AI Driver Monitoring System", layout="wide")
logging.basicConfig(level=logging.INFO, format="[DMS] %(message)s")
LOGGER = logging.getLogger(__name__)


def init_state() -> None:
    defaults = {
        "is_running": False,
        "cap": None,
        "session_id": "",
        "session_start": 0.0,
        "face_analyzer": None,
        "behavior_memory": None,
        "fatigue_engine": None,
        "fatigue_predictor": None,
        "safety_score": None,
        "alert_manager": None,
        "data_logger": None,
        "current_signal": None,
        "current_result": None,
        "prediction": None,
        "event_log": [],
        "log_events": [],
        "fatigue_history": [],
        "critical_screenshots": [],
        "max_fatigue": 0.0,
        "min_safety": 100,
        "final_report": "",
        "model_status": {
            "path": "models/mobilenetv2_eye.keras",
            "exists": False,
            "loaded": False,
            "input_shape": None,
            "error": "Not checked",
        },
        "frame_count": 0,
        "session_frame_times": [],
        "frame_latencies": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def start_session() -> None:
    if st.session_state.is_running:
        return
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Webcam could not be opened.")
        return
    model_path = Path("models/mobilenetv2_eye.keras")
    model_status = {
        "path": str(model_path),
        "exists": model_path.exists(),
        "loaded": False,
        "input_shape": None,
        "error": "",
    }
    LOGGER.info("Model path: %s", model_path)
    LOGGER.info("Model exists: %s", model_status["exists"])
    classifier = None
    if model_path.exists():
        try:
            classifier = EyeClassifier(model_path)
            model_status["loaded"] = classifier.loaded
            model_status["input_shape"] = classifier.input_shape
            LOGGER.info("Model loaded status: %s", classifier.loaded)
            LOGGER.info("Model input shape: %s", classifier.input_shape)
        except Exception as exc:
            model_status["error"] = str(exc)
            LOGGER.exception("Model load failed")
    else:
        model_status["error"] = "models/mobilenetv2_eye.keras is missing; CNN fallback values are being displayed."
        LOGGER.warning(model_status["error"])
    logger = DataLogger("logs/events.csv", "logs/sessions.db")
    session_id = logger.start_session()
    st.session_state.update(
        {
            "is_running": True,
            "cap": cap,
            "session_id": session_id,
            "session_start": logger.start_time,
            "face_analyzer": FaceAnalyzer(classifier, {}),
            "behavior_memory": BehaviorMemory(),
            "fatigue_engine": FatigueEngine(),
            "fatigue_predictor": FatiguePredictor(),
            "safety_score": SafetyScore(),
            "alert_manager": AlertManager("assets/alert.wav"),
            "data_logger": logger,
            "event_log": [],
            "log_events": [],
            "fatigue_history": [],
            "critical_screenshots": [],
            "max_fatigue": 0.0,
            "min_safety": 100,
            "final_report": "",
            "model_status": model_status,
        }
    )


def stop_session() -> None:
    if not st.session_state.is_running:
        return
    cap = st.session_state.cap
    if cap is not None:
        cap.release()
    logger: DataLogger = st.session_state.data_logger
    totals = st.session_state.behavior_memory.get_session_totals()
    now = time.time()
    result = st.session_state.current_result
    summary = SessionSummary(
        session_id=st.session_state.session_id,
        start_time=st.session_state.session_start,
        end_time=now,
        duration_seconds=now - st.session_state.session_start,
        max_fatigue_score=st.session_state.max_fatigue,
        min_safety_score=st.session_state.min_safety,
        total_alerts=totals.total_alerts,
        total_yawns=totals.total_yawns,
        total_blinks=totals.total_blinks,
        total_distractions=totals.total_distractions,
        final_risk_level=result.risk_level if result else "Safe",
    )
    logger.end_session(summary)
    logger.close()
    report = ReportGenerator("reports").generate(
        summary,
        st.session_state.fatigue_history,
        st.session_state.log_events,
        st.session_state.critical_screenshots,
    )
    st.session_state.is_running = False
    st.session_state.final_report = report


def process_frame() -> None:
    cap = st.session_state.cap
    ok, frame = cap.read()
    if not ok:
        st.warning("Could not read from webcam.")
        return
    frame_start_time = time.perf_counter()
    st.session_state.session_frame_times.append(frame_start_time)
    signal = st.session_state.face_analyzer.analyze_frame(frame)
    if signal is None:
        st.session_state.current_signal = None
        return
    memory: BehaviorMemory = st.session_state.behavior_memory
    memory.update(signal)
    stats_immediate = memory.get_window_stats("immediate")
    stats_short = memory.get_window_stats("short")
    stats_long = memory.get_window_stats("long")
    previous = st.session_state.current_result.fatigue_confidence if st.session_state.current_result else 0.0
    result = st.session_state.fatigue_engine.compute(
        stats_immediate,
        stats_short,
        stats_long,
        memory.get_baseline(),
        previous,
    )
    predictor: FatiguePredictor = st.session_state.fatigue_predictor
    predictor.update(signal.timestamp, result.fatigue_confidence)
    prediction = predictor.predict()
    alerts = st.session_state.alert_manager.evaluate(
        result, prediction, signal.annotated_frame, st.session_state.session_id
    )
    if alerts:
        memory.increment_alerts(len(alerts))
    apply_frame_penalties(signal, result)
    for alert in alerts:
        if alert.screenshot_path:
            st.session_state.critical_screenshots.append(alert.screenshot_path)
        log_event(alert.alert_type, alert.severity, alert.message, signal, result, alert.screenshot_path)
    st.session_state.current_signal = signal
    st.session_state.current_result = result
    st.session_state.prediction = prediction
    st.session_state.fatigue_history.append((signal.timestamp, result.fatigue_confidence))
    st.session_state.max_fatigue = max(st.session_state.max_fatigue, result.fatigue_confidence)
    st.session_state.min_safety = min(st.session_state.min_safety, st.session_state.safety_score.score)
    frame_end_time = time.perf_counter()
    frame_latency = (frame_end_time - frame_start_time) * 1000.0
    st.session_state.frame_latencies.append(frame_latency)
    st.session_state.frame_count += 1
    if len(st.session_state.frame_latencies) > 1000:
        st.session_state.frame_latencies.pop(0)


def apply_frame_penalties(signal: FrameSignal, result: FatigueResult) -> None:
    score: SafetyScore = st.session_state.safety_score
    if signal.is_yawning:
        score.apply_penalty("yawn")
    if signal.is_distracted:
        score.apply_penalty("distraction_prolonged")
    if signal.is_head_down:
        score.apply_penalty("head_down_prolonged")
    if result.risk_level == "Warning":
        score.apply_penalty("alert_warning")
    elif result.risk_level == "High Risk":
        score.apply_penalty("alert_high_risk")
    elif result.risk_level == "Critical":
        score.apply_penalty("alert_critical")


def log_event(
    event_type: str,
    severity: str,
    message: str,
    signal: FrameSignal,
    result: FatigueResult,
    screenshot_path: str = "",
) -> None:
    event = LogEvent(
        timestamp=signal.timestamp,
        session_id=st.session_state.session_id,
        event_type=event_type,
        severity=severity,
        fatigue_score=result.fatigue_confidence,
        safety_score=st.session_state.safety_score.score,
        ear=signal.ear,
        mar=signal.mar,
        pitch=signal.pitch,
        yaw=signal.yaw,
        roll=signal.roll,
        cnn_probability=signal.cnn_sleepy_prob,
        screenshot_path=screenshot_path,
    )
    st.session_state.data_logger.log_event(event)
    st.session_state.log_events.append(event)
    st.session_state.event_log.append(
        {
            "Time": time.strftime("%H:%M:%S", time.localtime(signal.timestamp)),
            "Event": message,
            "Severity": severity,
            "Fatigue Score": round(result.fatigue_confidence, 3),
        }
    )


def get_performance_metrics() -> dict:
    """Compute FPS, latency, and session count."""
    fps = 0.0
    avg_latency = 0.0
    if len(st.session_state.session_frame_times) > 1:
        elapsed = st.session_state.session_frame_times[-1] - st.session_state.session_frame_times[0]
        if elapsed > 0:
            fps = st.session_state.frame_count / elapsed
    if st.session_state.frame_latencies:
        avg_latency = sum(st.session_state.frame_latencies) / len(st.session_state.frame_latencies)
    session_count = 0
    try:
        import sqlite3
        conn = sqlite3.connect("logs/sessions.db")
        cursor = conn.execute("SELECT COUNT(*) FROM sessions")
        session_count = cursor.fetchone()[0]
        conn.close()
    except Exception:
        pass
    return {"fps": fps, "latency_ms": avg_latency, "session_count": session_count}


def risk_badge(result: FatigueResult | None) -> None:
    level = result.risk_level if result else "Safe"
    color = {"Safe": "#16a34a", "Warning": "#ca8a04", "High Risk": "#ea580c", "Critical": "#dc2626"}[level]
    st.markdown(
        f"<div style='background:{color};color:white;padding:12px 14px;border-radius:6px;font-weight:700;text-align:center'>{level}</div>",
        unsafe_allow_html=True,
    )


init_state()
st.sidebar.title("Session")
if st.sidebar.button("Start Session", disabled=st.session_state.is_running):
    start_session()
if st.sidebar.button("Stop Session", disabled=not st.session_state.is_running):
    stop_session()
if st.session_state.final_report:
    st.sidebar.success(f"Report saved: {st.session_state.final_report}")

st.title("AI Driver Monitoring System")
if st.session_state.is_running:
    process_frame()

signal: FrameSignal | None = st.session_state.current_signal
result: FatigueResult | None = st.session_state.current_result
prediction = st.session_state.prediction

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Live Camera")
    if signal and signal.annotated_frame is not None:
        frame = signal.annotated_frame.copy()
        label = result.risk_level if result else "Safe"
        cv2.putText(frame, label, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
    else:
        st.info("Start a session to show the live feed.")
    if st.session_state.behavior_memory and st.session_state.behavior_memory.is_calibrating():
        st.warning("Calibrating...")

with right:
    st.subheader("Live Metrics")
    risk_badge(result)
    perf = get_performance_metrics()
    cols = st.columns(3)
    cols[0].metric("FPS", f"{perf['fps']:.1f}" if st.session_state.is_running else "-")
    cols[1].metric("Latency (ms)", f"{perf['latency_ms']:.1f}" if st.session_state.is_running else "-")
    cols[2].metric("Sessions Logged", perf["session_count"])
    cols = st.columns(3)
    cols[0].metric("EAR", f"{signal.ear:.3f}" if signal else "-")
    cols[1].metric("MAR", f"{signal.mar:.3f}" if signal else "-")
    cols[2].metric("Fatigue", f"{result.fatigue_confidence * 100:.1f}%" if result else "-")
    cols = st.columns(3)
    cols[0].metric("Pitch", f"{signal.pitch:.1f}" if signal else "-")
    cols[1].metric("Yaw", f"{signal.yaw:.1f}" if signal else "-")
    cols[2].metric("Roll", f"{signal.roll:.1f}" if signal else "-")
    cols = st.columns(3)
    cols[0].metric("CNN Sleepy", f"{signal.cnn_sleepy_prob * 100:.1f}%" if signal else "-")
    cols[1].metric("CNN Conf.", f"{signal.cnn_model_confidence * 100:.1f}%" if signal else "-")
    cols[2].metric("Safety", st.session_state.safety_score.score if st.session_state.safety_score else 100)
    cols = st.columns(3)
    cols[0].metric("CNN Awake", f"{signal.cnn_awake_prob * 100:.1f}%" if signal else "-")
    cols[1].metric("Model Loaded", "Yes" if st.session_state.model_status.get("loaded") else "No")
    cols[2].metric("Eye Closure", f"{signal.current_eye_closure_duration_sec:.1f}s" if signal else "0.0s")
    cols = st.columns(3)
    cols[0].metric("Closure Threshold", "3s / 5s / 8s")
    cols[1].metric("Immediate Risk", result.immediate_risk_level if result else "Safe")
    cols[2].metric("5 Min Prediction", f"{prediction.predicted_score * 100:.1f}%" if prediction else "-")
    trend = "Unavailable"
    if prediction:
        trend = "Worsening" if prediction.slope > 0 else "Improving" if prediction.slope < 0 else "Flat"
    st.metric("Long-Term Fatigue Trend", trend)
    if not st.session_state.model_status.get("loaded"):
        st.warning(st.session_state.model_status.get("error", "Model is not loaded."))

totals = st.session_state.behavior_memory.get_session_totals() if st.session_state.behavior_memory else None
st.subheader("Behavior Statistics")
stats = st.columns(5)
stats[0].metric("Blinks", totals.total_blinks if totals else 0)
stats[1].metric("Yawns", totals.total_yawns if totals else 0)
stats[2].metric("Eye Closures", totals.total_eye_closures if totals else 0)
stats[3].metric("Distractions", totals.total_distractions if totals else 0)
stats[4].metric("Alerts", totals.total_alerts if totals else 0)

st.subheader("Trend Graphs")
if st.session_state.fatigue_history:
    chart_data = pd.DataFrame(st.session_state.fatigue_history, columns=["timestamp", "fatigue"])
    chart_data["minutes"] = (chart_data["timestamp"] - chart_data["timestamp"].iloc[0]) / 60.0
    st.line_chart(chart_data.set_index("minutes")["fatigue"])
else:
    st.info("Trend data appears after the first analyzed frame.")

st.subheader("System Architecture")
arch_cols = st.columns(3)
arch_cols[0].info("🎬 **Frame Capture**: Async via OpenCV VideoCapture")
arch_cols[1].info("⚡ **Inference**: Sequential TensorFlow MobileNetV2 + MediaPipe")
arch_cols[2].info("🔔 **Alerts**: Multi-threaded voice (pyttsx3 daemon thread)")

st.subheader("Event Timeline")
st.dataframe(pd.DataFrame(st.session_state.event_log), use_container_width=True, height=240)

if st.session_state.is_running:
    time.sleep(0.05)
    st.rerun()
