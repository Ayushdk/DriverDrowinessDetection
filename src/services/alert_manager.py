from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from src.fatigue.fatigue_engine import FatigueResult
from src.fatigue.fatigue_predictor import PredictionResult


@dataclass
class AlertEvent:
    timestamp: float
    alert_type: str
    severity: str
    message: str
    screenshot_path: str = ""


def save_critical_screenshot(
    frame: np.ndarray,
    session_id: str,
    timestamp: float,
    captures_dir: str = "captures",
) -> str:
    Path(captures_dir).mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d_%H-%M-%S")
    path = Path(captures_dir) / f"critical_{session_id}_{stamp}.png"
    import cv2

    cv2.imwrite(str(path), frame)
    return str(path)


class AlertManager:
    def __init__(
        self,
        alert_wav_path: str,
        min_interval_sec: float = 30.0,
        captures_dir: str = "captures",
    ):
        self.alert_wav_path = Path(alert_wav_path)
        self.min_interval_sec = min_interval_sec
        self.captures_dir = captures_dir
        self.last_alert_at: dict[str, float] = {}
        self.previous_risk = "Safe"
        self.alarm_active = False
        self.alarm_start_time = 0.0
        self._eyes_open_since: float | None = None
        self._pygame_ready = False
        self._sound = None
        Path(captures_dir).mkdir(parents=True, exist_ok=True)
        self._init_audio()

    @property
    def alarm_duration(self) -> float:
        if not self.alarm_active or self.alarm_start_time == 0.0:
            return 0.0
        return max(0.0, time.time() - self.alarm_start_time)

    def evaluate(
        self,
        result: FatigueResult,
        prediction: PredictionResult | None,
        frame: np.ndarray | None = None,
        session_id: str = "",
        current_eye_closure_duration_sec: float = 0.0,
    ) -> list[AlertEvent]:

        now = time.time()
        events: list[AlertEvent] = []

        # Critical state:
        # Either fatigue engine says Critical
        # OR eyes closed continuously for >= 8 sec
        is_critical_state = (
            result.risk_level == "Critical"
            or current_eye_closure_duration_sec >= 8.0
        )

        # Fully safe -> clear alarms
        if (
            result.risk_level == "Safe"
            and current_eye_closure_duration_sec < 1.0
        ):
            self.clear()
            return events

        # Visual alerts
        if (
            result.risk_level in {"Warning", "High Risk", "Critical"}
            and self._allowed("visual", now)
        ):
            events.append(
                AlertEvent(
                    now,
                    "visual",
                    result.risk_level,
                    result.risk_message or result.risk_level,
                )
            )

        # Start alarm once
        if is_critical_state and not self.alarm_active:

            self._start_alarm(now)

            screenshot = ""

            if frame is not None and session_id:
                screenshot = save_critical_screenshot(
                    frame,
                    session_id,
                    now,
                    self.captures_dir,
                )

            self._play_audio()

            events.append(
                AlertEvent(
                    now,
                    "audio",
                    "Critical",
                    "DROWSINESS DETECTED",
                    screenshot,
                )
            )

            self._speak("DROWSINESS DETECTED")

            events.append(
                AlertEvent(
                    now,
                    "voice",
                    "Critical",
                    "DROWSINESS DETECTED",
                    screenshot,
                )
            )

        # Alarm persistence
        if self.alarm_active:

            # Alarm continues until eyes reopen

            if current_eye_closure_duration_sec >= 1.0:

                self._eyes_open_since = None

            else:

                if self._eyes_open_since is None:
                    self._eyes_open_since = now

                elif now - self._eyes_open_since >= 1.0:
                    self._stop_alarm()

        # Predictive alerts
        if (
            prediction
            and prediction.warn_ahead
            and self._allowed("predictive", now)
        ):
            events.append(
                AlertEvent(
                    now,
                    "predictive",
                    "Warning",
                    "Fatigue Increasing Ahead",
                )
            )

        self.previous_risk = result.risk_level

        return events

    def clear(self) -> None:
        self.previous_risk = "Safe"

        if self.alarm_active:
            self._stop_alarm()

    def _allowed(self, alert_type: str, now: float) -> bool:
        last = self.last_alert_at.get(alert_type, 0.0)
        if now - last < self.min_interval_sec:
            return False
        self.last_alert_at[alert_type] = now
        return True

    def _start_alarm(self, now: float) -> None:
        if self.alarm_active:
            return
        self.alarm_active = True
        self.alarm_start_time = now
        self._eyes_open_since = None

    def _stop_alarm(self) -> None:
        if not self.alarm_active:
            return

        self.alarm_active = False
        self.alarm_start_time = 0.0
        self._eyes_open_since = None

        if self._pygame_ready and self._sound:
            try:
                self._sound.stop()
            except Exception:
                pass

    def _init_audio(self) -> None:
        if not self.alert_wav_path.exists():
            return
        try:
            import pygame

            pygame.mixer.init()
            self._sound = pygame.mixer.Sound(str(self.alert_wav_path))
            self._pygame_ready = True
        except Exception:
            self._pygame_ready = False

    def _play_audio(self) -> None:
        if self._pygame_ready and self._sound:
            try:
                # loop forever until _stop_alarm()
                self._sound.play(loops=-1)

            except TypeError:
                self._sound.play()

            except Exception:
                return

    def _speak(self, message: str) -> None:
        def worker() -> None:
            try:
                import pyttsx3

                engine = pyttsx3.init()
                engine.setProperty("rate", 150)
                engine.say(message)
                engine.runAndWait()
            except Exception:
                return

        threading.Thread(target=worker, daemon=True).start()
