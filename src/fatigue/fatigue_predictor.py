from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol


@dataclass
class PredictionResult:
    predicted_score: float
    slope: float
    confidence: float
    warn_ahead: bool


class PredictionStrategy(Protocol):
    def fit_predict(self, times: list[float], scores: list[float], horizon: float) -> PredictionResult: ...


class LinearRegressionStrategy:
    def fit_predict(self, times: list[float], scores: list[float], horizon: float) -> PredictionResult:
        base = times[0]
        xs = [t - base for t in times]
        slope, intercept, r_value = _linear_regression(xs, scores)
        predicted = intercept + slope * (xs[-1] + horizon)
        predicted = max(0.0, min(1.0, float(predicted)))
        confidence = float(r_value**2)
        return PredictionResult(predicted, float(slope), confidence, predicted > 0.60)


class FatiguePredictor:
    def __init__(self, strategy: PredictionStrategy | None = None, history_seconds: float = 300.0):
        self.strategy = strategy or LinearRegressionStrategy()
        self.history_seconds = history_seconds
        self.history: deque[tuple[float, float]] = deque()

    def update(self, timestamp: float, score: float) -> None:
        self.history.append((timestamp, max(0.0, min(1.0, float(score)))))
        cutoff = timestamp - self.history_seconds
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def predict(self) -> PredictionResult | None:
        if len(self.history) < 2:
            return None
        span = self.history[-1][0] - self.history[0][0]
        if span < 30.0:
            return None
        times = [item[0] for item in self.history]
        scores = [item[1] for item in self.history]
        return self.strategy.fit_predict(times, scores, 300.0)


def _linear_regression(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    try:
        from scipy.stats import linregress

        result = linregress(xs, ys)
        return float(result.slope), float(result.intercept), float(result.rvalue or 0.0)
    except Exception:
        n = len(xs)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        ss_xx = sum((x - mean_x) ** 2 for x in xs)
        if ss_xx == 0:
            return 0.0, mean_y, 0.0
        ss_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        slope = ss_xy / ss_xx
        intercept = mean_y - slope * mean_x
        ss_yy = sum((y - mean_y) ** 2 for y in ys)
        r = 0.0 if ss_yy == 0 else ss_xy / ((ss_xx * ss_yy) ** 0.5)
        return slope, intercept, r
