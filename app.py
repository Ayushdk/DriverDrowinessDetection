from __future__ import annotations

import time
from pathlib import Path
import logging

import cv2
import pandas as pd
import streamlit as st

from src.core.realtime_pipeline import RealtimePipeline, SharedState
from src.fatigue.behavior_memory import BehaviorMemory
from src.fatigue.fatigue_engine import FatigueEngine, FatigueResult
from src.fatigue.fatigue_predictor import FatiguePredictor
from src.fatigue.safety_score import SafetyScore
from src.models.eye_classifier import EyeClassifier
from src.services.alert_manager import AlertManager
from src.services.data_logger import DataLogger, SessionSummary
from src.services.report_generator import ReportGenerator
from src.vision.face_analyzer import FaceAnalyzer, FrameSignal


MODEL_PATH = Path("models/mobilenetv2_eye.keras")
EVENTS_CSV_PATH = "logs/events.csv"
SESSIONS_DB_PATH = "logs/sessions.db"
REPORTS_DIR = "reports"
ALERT_WAV_PATH = "assets/alert.wav"
DEFAULT_CNN_INTERVAL = 5
MAX_RENDER_LATENCY_SAMPLES = 300
STREAMLIT_RERUN_DELAY_SEC = 0.05

st.set_page_config(page_title="AI Driver Monitoring System", layout="wide")
logging.basicConfig(level=logging.INFO, format="[DMS] %(message)s")
LOGGER = logging.getLogger(__name__)


def init_state() -> None:
    """Initialize Streamlit session values used by the dashboard and runtime pipeline."""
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
        "shared_state": None,
        "pipeline": None,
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
            "path": str(MODEL_PATH),
            "exists": False,
            "loaded": False,
            "input_shape": None,
            "error": "Not checked",
        },
        "render_latencies": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def start_session() -> None:
    """Open the webcam, initialize runtime components, and start worker threads."""
    if st.session_state.is_running:
        return
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Webcam could not be opened.")
        return
    model_status = {
        "path": str(MODEL_PATH),
        "exists": MODEL_PATH.exists(),
        "loaded": False,
        "input_shape": None,
        "error": "",
    }
    LOGGER.info("Model path: %s", MODEL_PATH)
    LOGGER.info("Model exists: %s", model_status["exists"])
    classifier = None
    if MODEL_PATH.exists():
        try:
            classifier = EyeClassifier(MODEL_PATH)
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
    logger = DataLogger(EVENTS_CSV_PATH, SESSIONS_DB_PATH)
    session_id = logger.start_session()
    st.session_state.update(
        {
            "is_running": True,
            "cap": cap,
            "session_id": session_id,
            "session_start": logger.start_time,
            "face_analyzer": FaceAnalyzer(
                classifier,
                {"cnn_interval": int(st.session_state.get("cnn_interval", DEFAULT_CNN_INTERVAL))},
            ),
            "behavior_memory": BehaviorMemory(),
            "fatigue_engine": FatigueEngine(),
            "fatigue_predictor": FatiguePredictor(),
            "safety_score": SafetyScore(),
            "alert_manager": AlertManager(ALERT_WAV_PATH),
            "data_logger": logger,
            "shared_state": SharedState(),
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
    pipeline = RealtimePipeline(
        cap=cap,
        session_id=session_id,
        face_analyzer=st.session_state.face_analyzer,
        behavior_memory=st.session_state.behavior_memory,
        fatigue_engine=st.session_state.fatigue_engine,
        fatigue_predictor=st.session_state.fatigue_predictor,
        safety_score=st.session_state.safety_score,
        alert_manager=st.session_state.alert_manager,
        data_logger=logger,
        shared_state=st.session_state.shared_state,
    )
    st.session_state.pipeline = pipeline
    pipeline.start()


def stop_session() -> None:
    """Stop worker threads, persist session metadata, and generate the PDF report."""
    if not st.session_state.is_running:
        return
    pipeline: RealtimePipeline | None = st.session_state.pipeline
    if pipeline is not None:
        pipeline.stop()
    cap = st.session_state.cap
    if cap is not None:
        cap.release()
    logger: DataLogger = st.session_state.data_logger
    snapshot = st.session_state.shared_state.snapshot() if st.session_state.shared_state else None
    totals = snapshot.totals if snapshot else st.session_state.behavior_memory.get_session_totals()
    now = time.time()
    result = snapshot.result if snapshot else st.session_state.current_result
    summary = SessionSummary(
        session_id=st.session_state.session_id,
        start_time=st.session_state.session_start,
        end_time=now,
        duration_seconds=now - st.session_state.session_start,
        max_fatigue_score=snapshot.max_fatigue if snapshot else st.session_state.max_fatigue,
        min_safety_score=snapshot.min_safety if snapshot else st.session_state.min_safety,
        total_alerts=totals.total_alerts,
        total_yawns=totals.total_yawns,
        total_blinks=totals.total_blinks,
        total_distractions=totals.total_distractions,
        final_risk_level=result.risk_level if result else "Safe",
    )
    logger.end_session(summary)
    logger.close()
    report = ReportGenerator(REPORTS_DIR).generate(
        summary,
        snapshot.fatigue_history if snapshot else st.session_state.fatigue_history,
        snapshot.log_events if snapshot else st.session_state.log_events,
        snapshot.critical_screenshots if snapshot else st.session_state.critical_screenshots,
    )
    st.session_state.is_running = False
    st.session_state.pipeline = None
    st.session_state.final_report = report


def get_performance_metrics() -> dict:
    """Read runtime performance metrics from the shared pipeline snapshot."""
    fps = 0.0
    avg_latency = 0.0
    timings = {}
    performance_stats = {}
    current_fps = 0.0
    average_fps = 0.0
    if st.session_state.shared_state:
        snapshot = st.session_state.shared_state.snapshot()
        fps = snapshot.inference_fps
        current_fps = snapshot.current_fps
        average_fps = snapshot.average_fps
        timings = snapshot.avg_timings_ms
        performance_stats = snapshot.performance_stats
        avg_latency = timings.get("total_inference_loop", 0.0)
    session_count = 0
    try:
        import sqlite3
        conn = sqlite3.connect("logs/sessions.db")
        cursor = conn.execute("SELECT COUNT(*) FROM sessions")
        session_count = cursor.fetchone()[0]
        conn.close()
    except Exception:
        pass
    return {
        "fps": fps,
        "current_fps": current_fps,
        "average_fps": average_fps,
        "latency_ms": avg_latency,
        "session_count": session_count,
        "timings": timings,
        "performance_stats": performance_stats,
    }


def risk_badge(result: FatigueResult | None) -> None:
    level = result.risk_level if result else "Safe"
    color = {"Safe": "#16a34a", "Warning": "#ca8a04", "High Risk": "#ea580c", "Critical": "#dc2626"}[level]
    st.markdown(
        f"<div style='background:{color};color:white;padding:12px 14px;border-radius:6px;font-weight:700;text-align:center'>{level}</div>",
        unsafe_allow_html=True,
    )


init_state()
render_start_time = time.perf_counter()
st.sidebar.title("Session")
st.sidebar.number_input(
    "CNN interval",
    min_value=1,
    max_value=30,
    value=int(st.session_state.get("cnn_interval", DEFAULT_CNN_INTERVAL)),
    key="cnn_interval",
    disabled=st.session_state.is_running,
)
if st.sidebar.button("Start Session", disabled=st.session_state.is_running):
    start_session()
if st.sidebar.button("Stop Session", disabled=not st.session_state.is_running):
    stop_session()
if st.session_state.final_report:
    st.sidebar.success(f"Report saved: {st.session_state.final_report}")

st.title("AI Driver Monitoring System")
if st.session_state.is_running:
    snapshot = st.session_state.shared_state.snapshot()
    if snapshot.error:
        st.warning(snapshot.error)
else:
    snapshot = None

signal: FrameSignal | None = snapshot.signal if snapshot else st.session_state.current_signal
result: FatigueResult | None = snapshot.result if snapshot else st.session_state.current_result
prediction = snapshot.prediction if snapshot else st.session_state.prediction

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
    if (snapshot and snapshot.calibrating) or (
        not snapshot and st.session_state.behavior_memory and st.session_state.behavior_memory.is_calibrating()
    ):
        st.warning("Calibrating...")

with right:
    st.subheader("Live Metrics")
    risk_badge(result)
    perf = get_performance_metrics()
    cols = st.columns(3)
    cols[0].metric("FPS", f"{perf['fps']:.1f}" if st.session_state.is_running else "-")
    cols[1].metric("Current FPS", f"{perf['current_fps']:.1f}" if st.session_state.is_running else "-")
    cols[2].metric("Sessions Logged", perf["session_count"])
    cols = st.columns(3)
    cols[0].metric("Average FPS", f"{perf['average_fps']:.1f}" if st.session_state.is_running else "-")
    cols[1].metric("Latency (ms)", f"{perf['latency_ms']:.1f}" if st.session_state.is_running else "-")
    cols[2].metric(
        "E2E Latency (ms)",
        f"{perf['timings'].get('end_to_end_latency', 0.0):.1f}" if st.session_state.is_running else "-",
    )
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
    cols[2].metric(
        "Safety",
        snapshot.safety_score if snapshot else st.session_state.safety_score.score if st.session_state.safety_score else 100,
    )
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
    timing_rows = [
        {
            "Stage": name.replace("_", " ").title(),
            "Avg": round(values.get("avg", 0.0), 2),
            "Min": round(values.get("min", 0.0), 2),
            "Max": round(values.get("max", 0.0), 2),
        }
        for name, values in sorted(perf.get("performance_stats", {}).items())
        if name != "current_fps"
    ]
    if timing_rows:
        st.dataframe(pd.DataFrame(timing_rows), use_container_width=True, height=210)

totals = snapshot.totals if snapshot else st.session_state.behavior_memory.get_session_totals() if st.session_state.behavior_memory else None
st.subheader("Behavior Statistics")
stats = st.columns(5)
stats[0].metric("Blinks", totals.total_blinks if totals else 0)
stats[1].metric("Yawns", totals.total_yawns if totals else 0)
stats[2].metric("Eye Closures", totals.total_eye_closures if totals else 0)
stats[3].metric("Distractions", totals.total_distractions if totals else 0)
stats[4].metric("Alerts", totals.total_alerts if totals else 0)

st.subheader("Trend Graphs")
fatigue_history = snapshot.fatigue_history if snapshot else st.session_state.fatigue_history
if fatigue_history:
    chart_data = pd.DataFrame(fatigue_history, columns=["timestamp", "fatigue"])
    chart_data["minutes"] = (chart_data["timestamp"] - chart_data["timestamp"].iloc[0]) / 60.0
    st.line_chart(chart_data.set_index("minutes")["fatigue"])
else:
    st.info("Trend data appears after the first analyzed frame.")

st.subheader("System Architecture")
arch_cols = st.columns(3)
arch_cols[0].info("🎬 **Frame Capture**: Producer thread with latest-frame queue")
arch_cols[1].info("⚡ **Inference**: Dedicated MediaPipe + scheduled MobileNetV2 worker")
arch_cols[2].info("🔔 **Alerts**: Background audio/voice with buffered logging")

st.subheader("Event Timeline")
event_log = snapshot.event_log if snapshot else st.session_state.event_log
st.dataframe(pd.DataFrame(event_log), use_container_width=True, height=240)

if st.session_state.is_running:
    render_latency = (time.perf_counter() - render_start_time) * 1000.0
    st.session_state.render_latencies.append(render_latency)
    if len(st.session_state.render_latencies) > MAX_RENDER_LATENCY_SAMPLES:
        st.session_state.render_latencies.pop(0)
    if st.session_state.shared_state:
        current = st.session_state.shared_state.snapshot().avg_timings_ms
        current_stats = st.session_state.shared_state.snapshot().performance_stats
        render_avg = sum(st.session_state.render_latencies) / len(st.session_state.render_latencies)
        render_stats = {
            "avg": render_avg,
            "min": min(st.session_state.render_latencies),
            "max": max(st.session_state.render_latencies),
        }
        st.session_state.shared_state.update(
            avg_timings_ms={**current, "streamlit_rendering": render_avg},
            performance_stats={**current_stats, "streamlit_rendering": render_stats},
        )
    time.sleep(STREAMLIT_RERUN_DELAY_SEC)
    st.rerun()
