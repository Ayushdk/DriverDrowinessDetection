from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2

from src.fatigue.behavior_memory import BehaviorMemory, SessionTotals
from src.fatigue.fatigue_engine import FatigueEngine, FatigueResult
from src.fatigue.fatigue_predictor import FatiguePredictor, PredictionResult
from src.fatigue.safety_score import SafetyScore
from src.services.alert_manager import AlertEvent, AlertManager
from src.services.data_logger import DataLogger, LogEvent
from src.vision.face_analyzer import FaceAnalyzer, FrameSignal


DEFAULT_QUEUE_SIZE = 2
PROFILE_SAMPLE_LIMIT = 200
SAFE_CNN_INTERVAL = 5
ELEVATED_RISK_CNN_INTERVAL = 2
CRITICAL_CNN_INTERVAL = 1
CAMERA_ERROR_BACKOFF_SEC = 0.05
FRAME_QUEUE_TIMEOUT_SEC = 0.1


@dataclass
class PipelineSnapshot:
    """Immutable-style copy of the latest runtime state consumed by Streamlit."""

    signal: FrameSignal | None = None
    result: FatigueResult | None = None
    prediction: PredictionResult | None = None
    event_log: list[dict[str, Any]] = field(default_factory=list)
    log_events: list[LogEvent] = field(default_factory=list)
    fatigue_history: list[tuple[float, float]] = field(default_factory=list)
    critical_screenshots: list[str] = field(default_factory=list)
    max_fatigue: float = 0.0
    min_safety: int = 100
    safety_score: int = 100
    totals: SessionTotals = field(default_factory=SessionTotals)
    calibrating: bool = True
    frame_count: int = 0
    capture_fps: float = 0.0
    inference_fps: float = 0.0
    current_fps: float = 0.0
    average_fps: float = 0.0
    avg_timings_ms: dict[str, float] = field(default_factory=dict)
    performance_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    error: str = ""


class ProfilingStats:
    """Rolling min/avg/max profiler for live pipeline stages."""

    def __init__(self, max_samples: int = PROFILE_SAMPLE_LIMIT):
        self.max_samples = max_samples
        self._samples: dict[str, list[float]] = {}

    def add(self, name: str, value_ms: float) -> None:
        samples = self._samples.setdefault(name, [])
        samples.append(float(value_ms))
        if len(samples) > self.max_samples:
            samples.pop(0)

    def extend(self, timings: dict[str, float] | None) -> None:
        for name, value in (timings or {}).items():
            self.add(name, value)

    def averages(self) -> dict[str, float]:
        return {
            name: sum(samples) / len(samples)
            for name, samples in self._samples.items()
            if samples
        }

    def summary(self) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {}
        for name, samples in self._samples.items():
            if not samples:
                continue
            stats[name] = {
                "avg": sum(samples) / len(samples),
                "min": min(samples),
                "max": max(samples),
            }
        return stats


class SharedState:
    """Thread-safe handoff object between worker threads and Streamlit."""

    def __init__(self):
        self._lock = threading.Lock()
        self._snapshot = PipelineSnapshot()

    def update(self, **changes: Any) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self._snapshot, key, value)

    def snapshot(self) -> PipelineSnapshot:
        with self._lock:
            current = self._snapshot
            return PipelineSnapshot(
                signal=current.signal,
                result=current.result,
                prediction=current.prediction,
                event_log=list(current.event_log),
                log_events=list(current.log_events),
                fatigue_history=list(current.fatigue_history),
                critical_screenshots=list(current.critical_screenshots),
                max_fatigue=current.max_fatigue,
                min_safety=current.min_safety,
                safety_score=current.safety_score,
                totals=current.totals,
                calibrating=current.calibrating,
                frame_count=current.frame_count,
                capture_fps=current.capture_fps,
                inference_fps=current.inference_fps,
                current_fps=current.current_fps,
                average_fps=current.average_fps,
                avg_timings_ms=dict(current.avg_timings_ms),
                performance_stats={
                    name: dict(values)
                    for name, values in current.performance_stats.items()
                },
                error=current.error,
            )


class RealtimePipeline:
    """Producer-consumer runtime for camera capture, inference, scoring, and alerts."""

    def __init__(
        self,
        cap: cv2.VideoCapture,
        session_id: str,
        face_analyzer: FaceAnalyzer,
        behavior_memory: BehaviorMemory,
        fatigue_engine: FatigueEngine,
        fatigue_predictor: FatiguePredictor,
        safety_score: SafetyScore,
        alert_manager: AlertManager,
        data_logger: DataLogger,
        shared_state: SharedState,
        queue_size: int = DEFAULT_QUEUE_SIZE,
    ):
        self.cap = cap
        self.session_id = session_id
        self.face_analyzer = face_analyzer
        self.behavior_memory = behavior_memory
        self.fatigue_engine = fatigue_engine
        self.fatigue_predictor = fatigue_predictor
        self.safety_score = safety_score
        self.alert_manager = alert_manager
        self.data_logger = data_logger
        self.shared_state = shared_state
        self.frame_queue: queue.Queue[tuple[Any, float]] = queue.Queue(maxsize=queue_size)
        self.stop_event = threading.Event()
        self.capture_thread = threading.Thread(target=self._capture_loop, name="dms-camera", daemon=True)
        self.inference_thread = threading.Thread(target=self._inference_loop, name="dms-inference", daemon=True)
        self.profiler = ProfilingStats()
        self._capture_count = 0
        self._inference_count = 0
        self._capture_started_at = 0.0
        self._inference_started_at = 0.0
        self._last_inference_at: float | None = None
        self._current_result: FatigueResult | None = None
        self._event_log: list[dict[str, Any]] = []
        self._log_events: list[LogEvent] = []
        self._fatigue_history: list[tuple[float, float]] = []
        self._critical_screenshots: list[str] = []
        self._max_fatigue = 0.0
        self._min_safety = 100

    def start(self) -> None:
        """Start camera producer and inference consumer threads."""
        now = time.perf_counter()
        self._capture_started_at = now
        self._inference_started_at = now
        self.capture_thread.start()
        self.inference_thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal workers to stop and flush any buffered log events."""
        self.stop_event.set()
        self.capture_thread.join(timeout=timeout)
        self.inference_thread.join(timeout=timeout)
        self.data_logger.flush()

    def _capture_loop(self) -> None:
        while not self.stop_event.is_set():
            stage_start = time.perf_counter()
            ok, frame = self.cap.read()
            capture_ms = (time.perf_counter() - stage_start) * 1000.0
            self.profiler.add("camera_capture", capture_ms)
            if not ok:
                self.shared_state.update(error="Could not read from webcam.")
                time.sleep(CAMERA_ERROR_BACKOFF_SEC)
                continue
            self._capture_count += 1
            self._put_latest(frame, time.perf_counter())
            self._publish_performance()

    def _put_latest(self, frame: Any, captured_at: float) -> None:
        while True:
            try:
                self.frame_queue.put_nowait((frame, captured_at))
                return
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    return

    def _inference_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                frame, captured_at = self.frame_queue.get(timeout=FRAME_QUEUE_TIMEOUT_SEC)
            except queue.Empty:
                continue
            loop_start = time.perf_counter()
            self.profiler.add("queue_wait", (loop_start - captured_at) * 1000.0)
            self._apply_adaptive_cnn_schedule()
            signal = self.face_analyzer.analyze_frame(frame)
            if signal is None:
                self.shared_state.update(signal=None)
                continue
            self.behavior_memory.update(signal)
            stats_immediate = self.behavior_memory.get_window_stats("immediate")
            stats_short = self.behavior_memory.get_window_stats("short")
            stats_long = self.behavior_memory.get_window_stats("long")
            previous = self._current_result.fatigue_confidence if self._current_result else 0.0
            stage_start = time.perf_counter()
            result = self.fatigue_engine.compute(
                stats_immediate,
                stats_short,
                stats_long,
                self.behavior_memory.get_baseline(),
                previous,
            )
            self.profiler.add("fatigue_engine", (time.perf_counter() - stage_start) * 1000.0)
            self._current_result = result
            self.fatigue_predictor.update(signal.timestamp, result.fatigue_confidence)
            prediction = self.fatigue_predictor.predict()
            alerts = self.alert_manager.evaluate(
                result,
                prediction,
                signal.annotated_frame,
                self.session_id,
                signal.current_eye_closure_duration_sec,
            )
            if alerts:
                self.behavior_memory.increment_alerts(len(alerts))
            self._apply_frame_penalties(signal, result)
            if not alerts:
                self.profiler.add("logging", 0.0)
            for alert in alerts:
                stage_start = time.perf_counter()
                self._record_alert(alert, signal, result)
                self.profiler.add("logging", (time.perf_counter() - stage_start) * 1000.0)
            self._fatigue_history.append((signal.timestamp, result.fatigue_confidence))
            self._max_fatigue = max(self._max_fatigue, result.fatigue_confidence)
            self._min_safety = min(self._min_safety, self.safety_score.score)
            self._inference_count += 1
            self._record_fps(loop_start)
            self.profiler.extend(signal.processing_times_ms)
            self.profiler.add("total_inference_loop", (time.perf_counter() - loop_start) * 1000.0)
            self.profiler.add("end_to_end_latency", (time.perf_counter() - captured_at) * 1000.0)
            self._publish(signal, result, prediction)

    def _apply_adaptive_cnn_schedule(self) -> None:
        level = self._current_result.risk_level if self._current_result else "Safe"
        interval = SAFE_CNN_INTERVAL
        if level in {"Warning", "High Risk"}:
            interval = ELEVATED_RISK_CNN_INTERVAL
        elif level == "Critical":
            interval = CRITICAL_CNN_INTERVAL
        if hasattr(self.face_analyzer, "set_cnn_interval"):
            self.face_analyzer.set_cnn_interval(interval)

    def _record_fps(self, timestamp: float) -> None:
        if self._last_inference_at is not None:
            elapsed = timestamp - self._last_inference_at
            if elapsed > 0:
                self.profiler.add("current_fps", 1.0 / elapsed)
        self._last_inference_at = timestamp

    def _apply_frame_penalties(self, signal: FrameSignal, result: FatigueResult) -> None:
        if signal.is_yawning:
            self.safety_score.apply_penalty("yawn")
        if signal.is_distracted:
            self.safety_score.apply_penalty("distraction_prolonged")
        if signal.is_head_down:
            self.safety_score.apply_penalty("head_down_prolonged")
        if result.risk_level == "Warning":
            self.safety_score.apply_penalty("alert_warning")
        elif result.risk_level == "High Risk":
            self.safety_score.apply_penalty("alert_high_risk")
        elif result.risk_level == "Critical":
            self.safety_score.apply_penalty("alert_critical")

    def _record_alert(self, alert: AlertEvent, signal: FrameSignal, result: FatigueResult) -> None:
        if alert.screenshot_path:
            self._critical_screenshots.append(alert.screenshot_path)
        event = LogEvent(
            timestamp=signal.timestamp,
            session_id=self.session_id,
            event_type=alert.alert_type,
            severity=alert.severity,
            fatigue_score=result.fatigue_confidence,
            safety_score=self.safety_score.score,
            ear=signal.ear,
            mar=signal.mar,
            pitch=signal.pitch,
            yaw=signal.yaw,
            roll=signal.roll,
            cnn_probability=signal.cnn_sleepy_prob,
            screenshot_path=alert.screenshot_path,
        )
        self.data_logger.log_event(event)
        self._log_events.append(event)
        self._event_log.append(
            {
                "Time": time.strftime("%H:%M:%S", time.localtime(signal.timestamp)),
                "Event": alert.message,
                "Severity": alert.severity,
                "Fatigue Score": round(result.fatigue_confidence, 3),
            }
        )

    def _publish(self, signal: FrameSignal, result: FatigueResult, prediction: PredictionResult | None) -> None:
        self._publish_performance()
        self.shared_state.update(
            signal=signal,
            result=result,
            prediction=prediction,
            event_log=list(self._event_log),
            log_events=list(self._log_events),
            fatigue_history=list(self._fatigue_history),
            critical_screenshots=list(self._critical_screenshots),
            max_fatigue=self._max_fatigue,
            min_safety=self._min_safety,
            safety_score=self.safety_score.score,
            totals=self.behavior_memory.get_session_totals(),
            calibrating=self.behavior_memory.is_calibrating(),
            frame_count=self._inference_count,
            error="",
        )

    def _publish_performance(self) -> None:
        now = time.perf_counter()
        capture_elapsed = max(0.001, now - self._capture_started_at)
        inference_elapsed = max(0.001, now - self._inference_started_at)
        self.shared_state.update(
            capture_fps=self._capture_count / capture_elapsed,
            inference_fps=self._inference_count / inference_elapsed,
            current_fps=self.profiler.averages().get("current_fps", 0.0),
            average_fps=self._inference_count / inference_elapsed,
            avg_timings_ms=self.profiler.averages(),
            performance_stats=self.profiler.summary(),
        )
