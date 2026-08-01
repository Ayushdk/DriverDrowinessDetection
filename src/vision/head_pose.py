from __future__ import annotations

import math
from typing import Sequence

import numpy as np

Point = tuple[float, float] | tuple[float, float, float]


class HeadPoseEstimator:
    LANDMARK_IDS = [1, 152, 33, 263, 61, 291]
    MODEL_POINTS = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, -63.6, -12.5),
            (-43.3, 32.7, -26.0),
            (43.3, 32.7, -26.0),
            (-28.9, -28.9, -24.1),
            (28.9, -28.9, -24.1),
        ],
        dtype=np.float64,
    )

    def __init__(self, frame_shape: tuple[int, ...]):
        height, width = frame_shape[:2]
        focal_length = float(width)
        self.camera_matrix = np.array(
            [[focal_length, 0, width / 2.0], [0, focal_length, height / 2.0], [0, 0, 1]],
            dtype=np.float64,
        )
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    def estimate(self, landmarks: Sequence[Point]) -> tuple[float, float, float]:
        import cv2

        image_points = np.array(
            [(float(landmarks[i][0]), float(landmarks[i][1])) for i in self.LANDMARK_IDS],
            dtype=np.float64,
        )
        ok, rotation_vector, translation_vector = cv2.solvePnP(
            self.MODEL_POINTS,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return 0.0, 0.0, 0.0
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        projection = np.hstack((rotation_matrix, translation_vector))
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(projection)
        pitch, yaw, roll = (float(angle) for angle in euler.flatten()[:3])
        return _normalize_angle(pitch), _normalize_angle(yaw), _normalize_angle(roll)


def _normalize_angle(angle: float) -> float:
    while angle > 180.0:
        angle -= 360.0
    while angle < -180.0:
        angle += 360.0
    if math.isnan(angle):
        return 0.0
    return angle
