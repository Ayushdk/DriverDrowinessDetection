from __future__ import annotations

import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import LEFT_EYE, OUTER_MOUTH, RIGHT_EYE, compute_ear, compute_mar
from .head_pose import HeadPoseEstimator


LOGGER = logging.getLogger(__name__)
DEFAULT_CNN_INTERVAL = 5
DEBUG_CROP_FRAME_INTERVAL = 100
EYE_CROP_PADDING_PX = 16


@dataclass
class FrameSignal:
    """Per-frame perception output consumed by memory, scoring, alerts, and UI."""

    timestamp: float
    ear: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    cnn_sleepy_prob: float
    cnn_awake_prob: float
    cnn_model_confidence: float
    model_loaded: bool
    eye_crop_shape: tuple[int, ...] | None
    current_eye_closure_duration_sec: float
    is_eye_closed: bool
    is_yawning: bool
    is_distracted: bool
    is_head_down: bool
    annotated_frame: np.ndarray | None = None
    processing_times_ms: dict[str, float] | None = None


class FaceAnalyzer:
    """Extract facial geometry, head pose, eye crops, and CNN eye-state signals."""

    DEFAULT_CONFIG = {
        "ear_closed_threshold": 0.20,
        "mar_yawn_threshold": 0.60,
        "yaw_distraction_threshold": 30.0,
        "pitch_head_down_threshold": 20.0,
    }

    def __init__(self, eye_classifier: Any | None, config: dict[str, float] | None = None):
        self.eye_classifier = eye_classifier
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}
        self.frame_count = 0
        self.debug_crop_path = Path(self.config.get("debug_eye_crop_path", "logs/debug_eye_crop.jpg"))
        self._closure_started_at: float | None = None
        self.cnn_interval = max(1, int(self.config.get("cnn_interval", DEFAULT_CNN_INTERVAL)))
        self._last_awake_prob = 1.0
        self._last_sleepy_prob = 0.0
        self._last_confidence = 0.5
        self._last_model_loaded = False
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("MediaPipe is required for FaceAnalyzer") from exc
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def set_cnn_interval(self, interval: int) -> None:
        """Update how often the eye classifier runs while reusing the last prediction between calls."""
        self.cnn_interval = max(1, int(interval))

    def analyze_frame(self, frame: np.ndarray) -> FrameSignal | None:
        """Analyze one BGR camera frame and return a structured signal if a face is visible."""
        import cv2

        self.frame_count += 1
        timings: dict[str, float] = {}
        stage_start = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        timings["mediapipe"] = (time.perf_counter() - stage_start) * 1000.0
        if not results.multi_face_landmarks:
            return None
        face = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        stage_start = time.perf_counter()
        landmarks = [(lm.x * w, lm.y * h, lm.z) for lm in face.landmark]
        left_ear = compute_ear(landmarks, LEFT_EYE)
        right_ear = compute_ear(landmarks, RIGHT_EYE)
        ear = (left_ear + right_ear) / 2.0
        mar = compute_mar(landmarks, OUTER_MOUTH)
        pitch, yaw, roll = HeadPoseEstimator(frame.shape).estimate(landmarks)
        timings["feature_extraction"] = (time.perf_counter() - stage_start) * 1000.0
        stage_start = time.perf_counter()
        eye_crop = self._crop_eye_region(frame, landmarks)
        timings["eye_crop"] = (time.perf_counter() - stage_start) * 1000.0
        eye_crop_shape = tuple(eye_crop.shape) if eye_crop is not None and eye_crop.size else None
        if self.frame_count % DEBUG_CROP_FRAME_INTERVAL == 0 and eye_crop_shape:
            self.debug_crop_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.debug_crop_path), eye_crop)
            LOGGER.info("Saved debug eye crop: %s shape=%s", self.debug_crop_path, eye_crop_shape)
        awake_prob, sleepy_prob, confidence = (
            self._last_awake_prob,
            self._last_sleepy_prob,
            self._last_confidence,
        )
        model_loaded = self._last_model_loaded
        timings["cnn_inference"] = 0.0
        if self.eye_classifier is not None:
            model_loaded = bool(getattr(self.eye_classifier, "loaded", True))
            if self.frame_count == 1 or self.frame_count % self.cnn_interval == 0:
                stage_start = time.perf_counter()
                awake_prob, sleepy_prob, confidence = self.eye_classifier.predict(eye_crop)
                timings["cnn_inference"] = (time.perf_counter() - stage_start) * 1000.0
                self._last_awake_prob = awake_prob
                self._last_sleepy_prob = sleepy_prob
                self._last_confidence = confidence
                self._last_model_loaded = model_loaded
        annotated = frame.copy()
        self.mp_drawing.draw_landmarks(
            annotated,
            face,
            self.mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1),
        )
        cv2.putText(annotated, f"EAR {ear:.2f} MAR {mar:.2f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        now = time.time()
        is_eye_closed = ear < self.config["ear_closed_threshold"]
        if is_eye_closed and self._closure_started_at is None:
            self._closure_started_at = now
        if not is_eye_closed:
            self._closure_started_at = None
        current_closure = now - self._closure_started_at if self._closure_started_at is not None else 0.0
        return FrameSignal(
            timestamp=now,
            ear=ear,
            mar=mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            cnn_sleepy_prob=sleepy_prob,
            cnn_awake_prob=awake_prob,
            cnn_model_confidence=confidence,
            model_loaded=model_loaded,
            eye_crop_shape=eye_crop_shape,
            current_eye_closure_duration_sec=current_closure,
            is_eye_closed=is_eye_closed,
            is_yawning=mar > self.config["mar_yawn_threshold"],
            is_distracted=abs(yaw) > self.config["yaw_distraction_threshold"],
            is_head_down=pitch > self.config["pitch_head_down_threshold"],
            annotated_frame=annotated,
            processing_times_ms=timings,
        )

    def _crop_eye_region(self, frame: np.ndarray, landmarks: list[tuple[float, float, float]]) -> np.ndarray:
        points = [landmarks[i] for i in LEFT_EYE + RIGHT_EYE]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        h, w = frame.shape[:2]
        pad = EYE_CROP_PADDING_PX
        x1, x2 = max(0, int(min(xs)) - pad), min(w, int(max(xs)) + pad)
        y1, y2 = max(0, int(min(ys)) - pad), min(h, int(max(ys)) + pad)
        return frame[y1:y2, x1:x2]
