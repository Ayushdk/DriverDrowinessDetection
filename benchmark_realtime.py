from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from src.core.realtime_pipeline import RealtimePipeline, SharedState
from src.fatigue.behavior_memory import BehaviorMemory
from src.fatigue.fatigue_engine import FatigueEngine, FatigueResult
from src.fatigue.fatigue_predictor import FatiguePredictor
from src.fatigue.safety_score import SafetyScore
from src.models.eye_classifier import EyeClassifier
from src.services.alert_manager import AlertManager
from src.services.data_logger import DataLogger, LogEvent
from src.vision.face_analyzer import FaceAnalyzer


@dataclass
class MetricWindow:
    values: list[float] = field(default_factory=list)

    def add(self, value: float) -> None:
        self.values.append(float(value))

    def summary(self) -> dict[str, float]:
        if not self.values:
            return {"avg": 0.0, "min": 0.0, "max": 0.0}
        return {
            "avg": sum(self.values) / len(self.values),
            "min": min(self.values),
            "max": max(self.values),
        }


class BenchmarkStats:
    def __init__(self):
        self.metrics: dict[str, MetricWindow] = {}

    def add(self, name: str, value: float) -> None:
        self.metrics.setdefault(name, MetricWindow()).add(value)

    def extend(self, timings: dict[str, float] | None) -> None:
        for name, value in (timings or {}).items():
            self.add(name, value)

    def summary(self) -> dict[str, dict[str, float]]:
        return {name: window.summary() for name, window in sorted(self.metrics.items())}


def process_memory_mb() -> float:
    def powershell_memory_mb() -> float:
        try:
            output = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-Process -Id {os.getpid()}).WorkingSet64",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return float(output.strip()) / (1024.0 * 1024.0)
        except Exception:
            return 0.0

    if os.name != "nt":
        try:
            import resource

            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        except Exception:
            return 0.0
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        psapi = ctypes.WinDLL("psapi.dll")
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return powershell_memory_mb()
        memory_mb = counters.WorkingSetSize / (1024.0 * 1024.0)
        return memory_mb or powershell_memory_mb()
    except Exception:
        return powershell_memory_mb()


def cpu_percent(process_time_delta: float, wall_time_delta: float) -> float:
    if wall_time_delta <= 0:
        return 0.0
    return min(100.0, (process_time_delta / wall_time_delta) * 100.0)


def load_classifier() -> EyeClassifier | None:
    model_path = Path("models/mobilenetv2_eye.keras")
    if not model_path.exists():
        return None
    return EyeClassifier(model_path)


def apply_frame_penalties(score: SafetyScore, signal: Any, result: FatigueResult) -> None:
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


def run_baseline(frame_target: int, camera_index: int) -> dict[str, Any]:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Camera index {camera_index} could not be opened")

    classifier = load_classifier()
    analyzer = FaceAnalyzer(classifier, {"cnn_interval": 1})
    memory = BehaviorMemory()
    engine = FatigueEngine()
    predictor = FatiguePredictor()
    safety = SafetyScore()
    alerts = AlertManager("missing.wav", min_interval_sec=30.0)
    logger = DataLogger("logs/benchmark_baseline_events.csv", "logs/benchmark_baseline_sessions.db")
    session_id = logger.start_session()
    stats = BenchmarkStats()
    processed = 0
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    last_frame_at: float | None = None
    current_result: FatigueResult | None = None

    try:
        while processed < frame_target:
            frame_capture_started = time.perf_counter()
            ok, frame = cap.read()
            capture_done = time.perf_counter()
            if not ok:
                continue
            stats.add("camera_capture", (capture_done - frame_capture_started) * 1000.0)
            signal = analyzer.analyze_frame(frame)
            if signal is None:
                continue
            memory.update(signal)
            immediate = memory.get_window_stats("immediate")
            short = memory.get_window_stats("short")
            long = memory.get_window_stats("long")
            previous = current_result.fatigue_confidence if current_result else 0.0
            fatigue_started = time.perf_counter()
            result = engine.compute(immediate, short, long, memory.get_baseline(), previous)
            stats.add("fatigue_engine", (time.perf_counter() - fatigue_started) * 1000.0)
            current_result = result
            predictor.update(signal.timestamp, result.fatigue_confidence)
            prediction = predictor.predict()
            emitted_alerts = alerts.evaluate(
                result,
                prediction,
                signal.annotated_frame,
                session_id,
                signal.current_eye_closure_duration_sec,
            )
            apply_frame_penalties(safety, signal, result)
            logging_started = time.perf_counter()
            for alert in emitted_alerts:
                logger.log_event(
                    LogEvent(
                        timestamp=signal.timestamp,
                        session_id=session_id,
                        event_type=alert.alert_type,
                        severity=alert.severity,
                        fatigue_score=result.fatigue_confidence,
                        safety_score=safety.score,
                        ear=signal.ear,
                        mar=signal.mar,
                        pitch=signal.pitch,
                        yaw=signal.yaw,
                        roll=signal.roll,
                        cnn_probability=signal.cnn_sleepy_prob,
                        screenshot_path=alert.screenshot_path,
                    )
                )
            stats.add("logging", (time.perf_counter() - logging_started) * 1000.0)
            frame_done = time.perf_counter()
            stats.add("queue_wait", 0.0)
            stats.add("streamlit_rendering", 0.0)
            stats.add("end_to_end_latency", (frame_done - frame_capture_started) * 1000.0)
            stats.extend(signal.processing_times_ms)
            processed += 1
            if last_frame_at is not None and frame_done > last_frame_at:
                stats.add("current_fps", 1000.0 / ((frame_done - last_frame_at) * 1000.0))
            last_frame_at = frame_done
    finally:
        logger.close()
        cap.release()

    wall_elapsed = time.perf_counter() - wall_start
    cpu_elapsed = time.process_time() - cpu_start
    cnn_calls = classifier.inference_count if classifier is not None else 0
    return build_result("before_synchronous", processed, wall_elapsed, cpu_elapsed, stats, cnn_calls)


def run_optimized(frame_target: int, camera_index: int) -> dict[str, Any]:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Camera index {camera_index} could not be opened")

    classifier = load_classifier()
    shared_state = SharedState()
    logger = DataLogger("logs/benchmark_optimized_events.csv", "logs/benchmark_optimized_sessions.db")
    session_id = logger.start_session()
    pipeline = RealtimePipeline(
        cap=cap,
        session_id=session_id,
        face_analyzer=FaceAnalyzer(classifier, {"cnn_interval": 5}),
        behavior_memory=BehaviorMemory(),
        fatigue_engine=FatigueEngine(),
        fatigue_predictor=FatiguePredictor(),
        safety_score=SafetyScore(),
        alert_manager=AlertManager("missing.wav", min_interval_sec=30.0),
        data_logger=logger,
        shared_state=shared_state,
    )
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    pipeline.start()
    try:
        while shared_state.snapshot().frame_count < frame_target:
            time.sleep(0.05)
    finally:
        pipeline.stop()
        cap.release()
        logger.close()
    wall_elapsed = time.perf_counter() - wall_start
    cpu_elapsed = time.process_time() - cpu_start
    snapshot = shared_state.snapshot()
    stats = BenchmarkStats()
    cnn_calls = classifier.inference_count if classifier is not None else 0
    result = build_result("after_threaded", snapshot.frame_count, wall_elapsed, cpu_elapsed, stats, cnn_calls)
    result["metrics"].update(snapshot.performance_stats)
    return result


def build_result(
    mode: str,
    processed: int,
    wall_elapsed: float,
    cpu_elapsed: float,
    stats: BenchmarkStats,
    cnn_calls: int,
) -> dict[str, Any]:
    average_fps = processed / wall_elapsed if wall_elapsed > 0 else 0.0
    metrics = stats.summary()
    metrics["average_fps"] = {"avg": average_fps, "min": average_fps, "max": average_fps}
    metrics["cpu_utilization"] = {
        "avg": cpu_percent(cpu_elapsed, wall_elapsed),
        "min": cpu_percent(cpu_elapsed, wall_elapsed),
        "max": cpu_percent(cpu_elapsed, wall_elapsed),
    }
    memory = process_memory_mb()
    metrics["memory_usage_mb"] = {"avg": memory, "min": memory, "max": memory}
    cnn_calls_per_sec = cnn_calls / wall_elapsed if wall_elapsed > 0 else 0.0
    metrics["cnn_calls_per_sec"] = {
        "avg": cnn_calls_per_sec,
        "min": cnn_calls_per_sec,
        "max": cnn_calls_per_sec,
    }
    return {
        "mode": mode,
        "processed_frames": processed,
        "wall_elapsed_sec": wall_elapsed,
        "cnn_calls": cnn_calls,
        "metrics": metrics,
    }


def comparison_rows(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    keys = [
        "average_fps",
        "end_to_end_latency",
        "mediapipe",
        "cnn_inference",
        "cpu_utilization",
        "queue_wait",
        "memory_usage_mb",
        "cnn_calls_per_sec",
        "camera_capture",
        "feature_extraction",
        "eye_crop",
        "fatigue_engine",
        "logging",
    ]
    rows = []
    for key in keys:
        before_avg = before["metrics"].get(key, {}).get("avg", 0.0)
        after_avg = after["metrics"].get(key, {}).get("avg", 0.0)
        delta = after_avg - before_avg
        rows.append(
            {
                "metric": key,
                "before_avg": round(before_avg, 3),
                "after_avg": round(after_avg, 3),
                "delta": round(delta, 3),
                "before_min": round(before["metrics"].get(key, {}).get("min", 0.0), 3),
                "before_max": round(before["metrics"].get(key, {}).get("max", 0.0), 3),
                "after_min": round(after["metrics"].get(key, {}).get("min", 0.0), 3),
                "after_max": round(after["metrics"].get(key, {}).get("max", 0.0), 3),
            }
        )
    return rows


def dominant_bottleneck(result: dict[str, Any]) -> str:
    candidates = {
        key: values.get("avg", 0.0)
        for key, values in result["metrics"].items()
        if key
        in {
            "camera_capture",
            "mediapipe",
            "feature_extraction",
            "eye_crop",
            "cnn_inference",
            "fatigue_engine",
            "logging",
            "queue_wait",
        }
    }
    return max(candidates, key=candidates.get) if candidates else "unknown"


def write_outputs(before: dict[str, Any], after: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "before": before,
        "after": after,
        "dominant_bottleneck_before": dominant_bottleneck(before),
        "dominant_bottleneck_after": dominant_bottleneck(after),
        "comparison": comparison_rows(before, after),
    }
    (output_dir / "realtime_benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (output_dir / "realtime_benchmark_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "metric",
            "before_avg",
            "after_avg",
            "delta",
            "before_min",
            "before_max",
            "after_min",
            "after_max",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(payload["comparison"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark synchronous vs threaded DMS runtime.")
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    before = run_baseline(args.frames, args.camera)
    time.sleep(2.0)
    after = run_optimized(args.frames, args.camera)
    write_outputs(before, after, args.output_dir)

    print(json.dumps({
        "before_avg_fps": before["metrics"]["average_fps"]["avg"],
        "after_avg_fps": after["metrics"]["average_fps"]["avg"],
        "before_bottleneck": dominant_bottleneck(before),
        "after_bottleneck": dominant_bottleneck(after),
        "json": str(args.output_dir / "realtime_benchmark_results.json"),
        "csv": str(args.output_dir / "realtime_benchmark_comparison.csv"),
    }, indent=2))


if __name__ == "__main__":
    main()
