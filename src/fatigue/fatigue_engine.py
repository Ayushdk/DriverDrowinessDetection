from __future__ import annotations

import time
from dataclasses import dataclass

from .behavior_memory import Baseline, WindowStats


@dataclass
class FatigueResult:
    fatigue_confidence: float
    cnn_score: float
    eye_closure_score: float
    yawn_score: float
    head_pose_score: float
    distraction_score: float
    blink_rate_score: float
    adaptive_multiplier: float
    risk_level: str
    risk_message: str
    immediate_risk_level: str
    override_reason: str = ""


class FatigueEngine:
    WEIGHTS = {
        "cnn": 0.25,
        "eye_closure": 0.25,
        "yawn": 0.15,
        "head_pose": 0.15,
        "distraction": 0.15,
        "blink_rate": 0.05,
    }

    def __init__(self, recovery_period_sec: float = 60.0, recovery_decay_per_sec: float = 0.02):
        self.recovery_period_sec = recovery_period_sec
        self.recovery_decay_per_sec = recovery_decay_per_sec
        self._symptom_free_since: float | None = None
        self._last_compute_time: float | None = None

    def compute(
        self,
        stats_immediate: WindowStats,
        stats_short: WindowStats,
        stats_long: WindowStats,
        baseline: Baseline | None,
        previous_score: float = 0.0,
    ) -> FatigueResult:
        cnn_score = _clamp(stats_short.avg_cnn_sleepy_prob)
        eye_closure_score = _clamp(stats_immediate.eye_closure_duration_sec / 3.0)
        yawn_score = _clamp(stats_short.yawn_rate_per_5min / 6.0)
        head_pose_score = _clamp(stats_short.head_down_duration_sec / 15.0)
        distraction_score = _clamp(stats_short.distraction_duration_sec / 15.0)
        blink_rate_score = (
            _clamp(abs(stats_short.blink_rate_per_min - baseline.blink_rate) / 10.0)
            if baseline
            else 0.0
        )
        adaptive_multiplier = (
            1.0 + max(0.0, (0.20 - baseline.ear) / 0.20) * 0.3 if baseline else 1.0
        )
        raw = (
            self.WEIGHTS["cnn"] * cnn_score
            + self.WEIGHTS["eye_closure"] * eye_closure_score
            + self.WEIGHTS["yawn"] * yawn_score
            + self.WEIGHTS["head_pose"] * head_pose_score
            + self.WEIGHTS["distraction"] * distraction_score
            + self.WEIGHTS["blink_rate"] * blink_rate_score
        ) * adaptive_multiplier
        score = _clamp(raw)
        score, override_reason = self._apply_eye_closure_overrides(
            score, stats_immediate.current_eye_closure_duration_sec
        )
        score = self._apply_recovery(
            score,
            previous_score,
            [cnn_score, eye_closure_score, yawn_score, head_pose_score, distraction_score, blink_rate_score],
            override_active=bool(override_reason),
        )
        risk_level, risk_message = classify_risk(score)
        immediate_risk_level, _ = classify_risk(_clamp(stats_immediate.current_eye_closure_duration_sec / 8.0))
        return FatigueResult(
            fatigue_confidence=score,
            cnn_score=cnn_score,
            eye_closure_score=eye_closure_score,
            yawn_score=yawn_score,
            head_pose_score=head_pose_score,
            distraction_score=distraction_score,
            blink_rate_score=blink_rate_score,
            adaptive_multiplier=adaptive_multiplier,
            risk_level=risk_level,
            risk_message=risk_message,
            immediate_risk_level=immediate_risk_level,
            override_reason=override_reason,
        )

    def _apply_eye_closure_overrides(self, score: float, closure_duration: float) -> tuple[float, str]:
        if closure_duration >= 8.0:
            return 1.0, "eye_closure>=8s"
        if closure_duration >= 5.0:
            return max(score, 0.90), "eye_closure>=5s"
        if closure_duration >= 3.0:
            return max(score, 0.75), "eye_closure>=3s"
        return score, ""

    def _apply_recovery(
        self,
        score: float,
        previous_score: float,
        components: list[float],
        override_active: bool = False,
    ) -> float:
        if override_active:
            self._symptom_free_since = None
            return score
        now = time.time()
        if self._last_compute_time is None:
            self._last_compute_time = now
        dt = max(0.0, now - self._last_compute_time)
        self._last_compute_time = now
        if all(component < 0.05 for component in components):
            if self._symptom_free_since is None:
                self._symptom_free_since = now
            if now - self._symptom_free_since > self.recovery_period_sec:
                return _clamp(max(0.0, previous_score - self.recovery_decay_per_sec * dt))
        else:
            self._symptom_free_since = None
        return score


def classify_risk(score: float) -> tuple[str, str]:
    score = _clamp(score)
    if score <= 0.30:
        return "Safe", ""
    if score <= 0.60:
        return "Warning", "Fatigue Increasing"
    if score <= 0.80:
        return "High Risk", "Take a Break"
    return "Critical", "DROWSINESS DETECTED"


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))
