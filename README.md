# AI Driver Monitoring System

Real-time driver monitoring system for fatigue, distraction, and drowsiness detection. The pipeline combines a MobileNetV2 eye classifier with MediaPipe Face Mesh signals, multi-window behavioral memory, weighted fatigue scoring, predictive trend analysis, alerts, structured logs, PDF reports, and a Streamlit dashboard.

## Architecture

```text
Webcam -> FaceAnalyzer -> BehaviorMemory -> FatigueEngine
                              |              |
                              v              v
                    FatiguePredictor   AlertManager
                              |              |
                              v              v
                       SafetyScore -> DataLogger -> ReportGenerator
                              |
                              v
                         Streamlit UI
```

Safety decisions are based on rolling 30-second, 1-minute, and 5-minute behavioral windows, not a single frame.

## Screenshots

![Dashboard screenshot](assets/image1.png)

![Detection view](assets/image2.png)

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Train the eye classifier:

```bash
python src/train_model.py
```

Run the dashboard:

```bash
streamlit run app.py
```

The runtime loads `models/mobilenetv2_eye.keras` if it exists. If it is missing, the dashboard still runs with geometric signals and CNN probability defaults to zero.

## Configuration

Default thresholds live in `src/face_analyzer.py`.

| Setting | Default |
|---|---:|
| EAR closed threshold | 0.20 |
| MAR yawn threshold | 0.60 |
| Yaw distraction threshold | 30 degrees |
| Pitch head-down threshold | 20 degrees |
| Calibration period | 120 seconds |
| Alert repeat interval | 30 seconds |

## File Structure

```text
app.py                    Streamlit dashboard and session lifecycle
src/ear_mar.py            EAR/MAR geometry helpers
src/head_pose.py          OpenCV PnP head-pose estimator
src/eye_classifier.py     Keras MobileNetV2 inference wrapper
src/face_analyzer.py      MediaPipe per-frame analysis pipeline
src/driver_memory.py      Sliding windows, counts, calibration baseline
src/fatigue_engine.py     Weighted fatigue score and risk levels
src/fatigue_predictor.py  5-minute linear-regression forecast
src/safety_score.py       0-100 penalty score
src/alert_system.py       Visual/audio/voice alerts and screenshots
src/data_logger.py        CSV event logs and SQLite session summaries
src/report_generator.py   PDF session reports
src/train_model.py        MobileNetV2 training and evaluation
tests/                    Unit and property tests
```

## Verification

Run:

```bash
pytest tests/ -v
```

Property tests use Hypothesis and include the design property comments required by the implementation plan.
