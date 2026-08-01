from __future__ import annotations


class SafetyScore:
    PENALTIES = {
        "alert_warning": 3,
        "alert_high_risk": 5,
        "alert_critical": 10,
        "eye_closure_prolonged": 2,
        "yawn": 1,
        "distraction_prolonged": 2,
        "head_down_prolonged": 2,
    }

    def __init__(self):
        self._score = 100

    def apply_penalty(self, event_type: str) -> None:
        self._score = max(0, self._score - int(self.PENALTIES.get(event_type, 0)))

    @property
    def score(self) -> int:
        return max(0, min(100, self._score))
