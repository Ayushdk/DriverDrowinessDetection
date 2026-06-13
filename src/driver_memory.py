from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from statistics import mean
from typing import Any, Deque

FrameSignal = Any


@dataclass
class WindowStats:
    avg_ear: float = 0.0
    avg_mar: float = 0.0
    avg_cnn_sleepy_prob: float = 0.0
    blink_rate_per_min: float = 0.0
    yawn_rate_per_5min: float = 0.0
    eye_closure_duration_sec: float = 0.0
    current_eye_closure_duration_sec: float = 0.0
    distraction_duration_sec: float = 0.0
    head_down_duration_sec: float = 0.0


@dataclass
class SessionTotals:
    total_blinks: int = 0
    total_yawns: int = 0
    total_eye_closures: int = 0
    total_distractions: int = 0
    total_alerts: int = 0


@dataclass
class Baseline:
    ear: float
    mar: float
    blink_rate: float
    calibration_complete: bool


class BehaviorMemory:
    WINDOWS = {
        "immediate": 10.0,
        "short": 30.0,
        "long": 300.0,
        "30s": 30.0,
        "1min": 60.0,
        "5min": 300.0,
    }

    def __init__(self, calibration_seconds: float = 120.0, ear_closed_threshold: float = 0.20):
        self.buffers: dict[str, Deque[FrameSignal]] = {name: deque() for name in self.WINDOWS}
        self.totals = SessionTotals()
        self.calibration_seconds = calibration_seconds
        self.ear_closed_threshold = ear_closed_threshold
        self.session_start: float | None = None
        self._baseline: Baseline | None = None
        self._prev_closed = False
        self._closure_start: float | None = None
        self._last_yawn = False
        self._last_distraction = False
        self._last_head_down = False

    def update(self, signal: FrameSignal) -> None:
        if self.session_start is None:
            self.session_start = signal.timestamp
        for name, seconds in self.WINDOWS.items():
            buf = self.buffers[name]
            buf.append(signal)
            self._evict(buf, signal.timestamp - seconds)
        self._update_counts(signal)
        if self._baseline is None and not self.is_calibrating():
            self._baseline = self._compute_baseline()

    def increment_alerts(self, count: int = 1) -> None:
        self.totals.total_alerts += count

    def get_window_stats(self, window: str) -> WindowStats:
        if window not in self.buffers:
            raise ValueError(f"Unknown window: {window}")
        signals = list(self.buffers[window])
        if not signals:
            return WindowStats()
        duration = self.WINDOWS[window]
        return WindowStats(
            avg_ear=mean(s.ear for s in signals),
            avg_mar=mean(s.mar for s in signals),
            avg_cnn_sleepy_prob=mean(s.cnn_sleepy_prob for s in signals),
            blink_rate_per_min=self._blink_rate(duration),
            yawn_rate_per_5min=self._event_rate(signals, "is_yawning", 300.0),
            eye_closure_duration_sec=self._duration(signals, "is_eye_closed"),
            current_eye_closure_duration_sec=self.current_eye_closure_duration,
            distraction_duration_sec=self._duration(signals, "is_distracted"),
            head_down_duration_sec=self._duration(signals, "is_head_down"),
        )

    def get_session_totals(self) -> SessionTotals:
        return SessionTotals(**self.totals.__dict__)

    def is_calibrating(self) -> bool:
        if self.session_start is None:
            return True
        latest = self.buffers["5min"][-1].timestamp if self.buffers["5min"] else self.session_start
        return latest - self.session_start < self.calibration_seconds

    def get_baseline(self) -> Baseline | None:
        if self._baseline is None and not self.is_calibrating():
            self._baseline = self._compute_baseline()
        return self._baseline

    def get_signal_history(self, signal: str) -> list[tuple[float, float]]:
        if signal not in {"ear", "mar", "cnn"}:
            raise ValueError("signal must be 'ear', 'mar', or 'cnn'")
        attr = "cnn_sleepy_prob" if signal == "cnn" else signal
        return [(s.timestamp, float(getattr(s, attr))) for s in self.buffers["5min"]]

    @property
    def current_eye_closure_duration(self) -> float:
        if not self._prev_closed or self._closure_start is None:
            return 0.0
        latest = self.buffers["long"][-1].timestamp if self.buffers["long"] else self._closure_start
        return max(0.0, latest - self._closure_start)

    def _evict(self, buf: Deque[FrameSignal], cutoff: float) -> None:
        while buf and buf[0].timestamp < cutoff:
            buf.popleft()

    def _update_counts(self, signal: FrameSignal) -> None:
        if signal.is_eye_closed and not self._prev_closed:
            self._closure_start = signal.timestamp
            self.totals.total_eye_closures += 1
        if not signal.is_eye_closed and self._prev_closed and self._closure_start is not None:
            duration = signal.timestamp - self._closure_start
            if 0.15 <= duration <= 0.40:
                self.totals.total_blinks += 1
            self._closure_start = None
        if signal.is_yawning and not self._last_yawn:
            self.totals.total_yawns += 1
        if signal.is_distracted and not self._last_distraction:
            self.totals.total_distractions += 1
        self._prev_closed = signal.is_eye_closed
        self._last_yawn = signal.is_yawning
        self._last_distraction = signal.is_distracted
        self._last_head_down = signal.is_head_down

    def _duration(self, signals: list[FrameSignal], attr: str) -> float:
        if len(signals) < 2:
            return 0.0
        total = 0.0
        for current, nxt in zip(signals, signals[1:]):
            if getattr(current, attr):
                total += max(0.0, nxt.timestamp - current.timestamp)
        return total

    def _event_rate(self, signals: list[FrameSignal], attr: str, per_seconds: float) -> float:
        count = 0
        previous = False
        for signal in signals:
            current = bool(getattr(signal, attr))
            if current and not previous:
                count += 1
            previous = current
        span = max(1.0, signals[-1].timestamp - signals[0].timestamp)
        return count * (per_seconds / span)

    def _blink_rate(self, window_seconds: float) -> float:
        return self.totals.total_blinks * (60.0 / max(window_seconds, 1.0))

    def _compute_baseline(self) -> Baseline:
        signals = list(self.buffers["5min"])
        if not signals:
            return Baseline(ear=0.25, mar=0.30, blink_rate=0.0, calibration_complete=True)
        return Baseline(
            ear=mean(s.ear for s in signals),
            mar=mean(s.mar for s in signals),
            blink_rate=self.totals.total_blinks / max(1.0, (signals[-1].timestamp - signals[0].timestamp) / 60.0),
            calibration_complete=True,
        )
