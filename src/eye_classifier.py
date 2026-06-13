from __future__ import annotations

from pathlib import Path
import logging

import numpy as np

LOGGER = logging.getLogger(__name__)


class EyeClassifier:
    def __init__(self, model_path: str | Path):
        self.model = None
        self.model_path = Path(model_path)
        self.loaded = False
        self.load_error = ""
        self.input_shape = None
        self.last_awake_probability = 1.0
        self.last_sleepy_probability = 0.0
        self.last_confidence = 0.5
        self.inference_count = 0
        self.load_model(model_path)

    def load_model(self, model_path: str | Path) -> None:
        path = Path(model_path)
        LOGGER.info("Eye classifier model path: %s", path)
        if not path.exists():
            self.load_error = f"Eye classifier model not found: {path}"
            LOGGER.error(self.load_error)
            raise FileNotFoundError(self.load_error)
        from tensorflow import keras

        try:
            self.model = keras.models.load_model(path)
            self.loaded = True
            self.input_shape = getattr(self.model, "input_shape", None)
            LOGGER.info("Eye classifier loaded: yes")
            LOGGER.info("Eye classifier input shape: %s", self.input_shape)
        except Exception as exc:
            self.loaded = False
            self.load_error = f"Eye classifier load failed: {exc}"
            LOGGER.exception(self.load_error)
            raise

    def predict(self, eye_image: np.ndarray) -> tuple[float, float, float]:
        if self.model is None:
            raise RuntimeError("Eye classifier model is not loaded")
        if eye_image is None or eye_image.size == 0:
            LOGGER.warning("Eye classifier received empty eye crop")
            return 1.0, 0.0, 0.5
        import cv2

        image = cv2.resize(eye_image, (224, 224))
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        LOGGER.debug(
            "Eye classifier preprocessing: original=%s resized=(224, 224) normalized=[0,1] channel_order=RGB",
            eye_image.shape,
        )
        batch = np.expand_dims(image.astype("float32") / 255.0, axis=0)
        raw = self.model.predict(batch, verbose=0)
        sleepy_prob = float(np.asarray(raw).reshape(-1)[0])
        sleepy_prob = max(0.0, min(1.0, sleepy_prob))
        awake_prob = 1.0 - sleepy_prob
        confidence = max(sleepy_prob, awake_prob)
        self.last_awake_probability = awake_prob
        self.last_sleepy_probability = sleepy_prob
        self.last_confidence = confidence
        self.inference_count += 1
        LOGGER.debug(
            "Eye classifier raw prediction: awake=%.4f sleepy=%.4f confidence=%.4f",
            awake_prob,
            sleepy_prob,
            confidence,
        )
        return awake_prob, sleepy_prob, confidence
