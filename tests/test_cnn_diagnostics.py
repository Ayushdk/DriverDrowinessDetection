import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.models.eye_classifier import EyeClassifier
from src.vision.face_analyzer import FaceAnalyzer


def test_missing_model_file_is_detected(tmp_path):
    missing = tmp_path / "missing.keras"
    with pytest.raises(FileNotFoundError) as exc:
        EyeClassifier(missing)
    assert "not found" in str(exc.value)


def test_model_load_failures_are_reported(tmp_path, monkeypatch):
    model_path = tmp_path / "mobilenetv2_eye.keras"
    model_path.write_text("not a real model", encoding="utf-8")

    def failing_load_model(_path):
        raise RuntimeError("load failed for test")

    fake_tensorflow = SimpleNamespace(
        keras=SimpleNamespace(models=SimpleNamespace(load_model=failing_load_model))
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tensorflow)

    with pytest.raises(RuntimeError, match="load failed for test"):
        EyeClassifier(model_path)


def test_eye_crop_extraction_works():
    analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    landmarks = [(0.0, 0.0, 0.0)] * 468
    for index, point in {
        33: (50.0, 40.0, 0.0),
        160: (52.0, 38.0, 0.0),
        158: (58.0, 38.0, 0.0),
        133: (70.0, 40.0, 0.0),
        153: (58.0, 44.0, 0.0),
        144: (52.0, 44.0, 0.0),
        362: (120.0, 40.0, 0.0),
        385: (122.0, 38.0, 0.0),
        387: (128.0, 38.0, 0.0),
        263: (145.0, 40.0, 0.0),
        373: (128.0, 44.0, 0.0),
        380: (122.0, 44.0, 0.0),
    }.items():
        landmarks[index] = point
    crop = analyzer._crop_eye_region(frame, landmarks)
    assert crop.size > 0
    assert crop.shape[0] > 0
    assert crop.shape[1] > 0


def test_raw_predictions_are_non_zero_when_model_present(tmp_path, monkeypatch):
    model_path = tmp_path / "mobilenetv2_eye.keras"
    model_path.write_text("fake", encoding="utf-8")

    class FakeModel:
        input_shape = (None, 224, 224, 3)

        def predict(self, batch, verbose=0):
            assert batch.shape == (1, 224, 224, 3)
            assert 0.0 <= float(batch.min()) <= float(batch.max()) <= 1.0
            return np.array([[0.73]])

    def fake_resize(image, size):
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)

    fake_cv2 = SimpleNamespace(
        COLOR_BGR2RGB=1,
        COLOR_GRAY2RGB=2,
        resize=fake_resize,
        cvtColor=lambda image, _code: image,
    )
    fake_tensorflow = SimpleNamespace(
        keras=SimpleNamespace(models=SimpleNamespace(load_model=lambda _path: FakeModel()))
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tensorflow)

    classifier = EyeClassifier(model_path)
    awake, sleepy, confidence = classifier.predict(np.ones((20, 30, 3), dtype=np.uint8))

    assert awake == pytest.approx(0.27)
    assert sleepy == pytest.approx(0.73)
    assert confidence == pytest.approx(0.73)
    assert classifier.inference_count == 1
