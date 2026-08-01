# AI Driver Monitoring System

Real-time driver monitoring system for fatigue, distraction, and drowsiness detection. The pipeline combines a MobileNetV2 eye classifier with MediaPipe Face Mesh signals, multi-window behavioral memory, weighted fatigue scoring, predictive trend analysis, alerts, structured logs, PDF reports, and a Streamlit dashboard.

## High-Level System Architecture

```mermaid
flowchart TD

A[Webcam Input]

A --> B[FaceAnalyzer]

B --> C[MediaPipe Face Mesh]

C --> D1[EAR]

C --> D2[MAR]

C --> D3[Head Pose]

C --> D4[Eye Crop]

D4 --> E[MobileNetV2]

E --> F[Sleepy Probability]

D1 --> G[FrameSignal]

D2 --> G

D3 --> G

F --> G

G --> H[BehaviorMemory]

H --> I[Fatigue Engine]

I --> J{Driver Status}

J -->|Safe| K[Continue Monitoring]

J -->|Warning| L[Warning]

J -->|Critical| M[Alarm]

I --> N[Dashboard]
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

## 🚀 Future Improvements

This project is currently designed as a research-oriented prototype focused on real-time driver fatigue detection. Future development will focus on transforming it into a production-ready Edge AI system capable of deployment in real vehicles.

Planned improvements include:

- Refactor the software into a **Producer–Consumer architecture** using multithreading/multiprocessing to decouple camera capture, AI inference, logging, and UI rendering for lower latency and higher throughput.
- Optimize the AI pipeline using **TensorFlow Lite**, **ONNX Runtime**, and **INT8 quantization** for efficient deployment on edge devices such as **Raspberry Pi** and **NVIDIA Jetson**.
- Integrate with **automotive hardware**, including dashboard displays, CAN Bus communication, audio alerts, and haptic feedback for real-world vehicle deployment.
- Incorporate **temporal deep learning models** (LSTM/Transformer) and personalized driver calibration to improve fatigue prediction accuracy and reduce false positives.
- Extend the system with **cloud-based fleet analytics**, enabling long-term driver behavior analysis and safety monitoring across multiple vehicles.

```mermaid
flowchart LR

    Camera["Camera Sensor"]
        --> Capture["Frame Capture Service"]

    Capture
        --> Queue["Frame Queue"]

    Queue
        --> Inference["Inference Engine"]

    Inference
        --> MediaPipe["MediaPipe Face Mesh"]

    Inference
        --> CNN["MobileNetV2 (TensorFlow Lite)"]

    MediaPipe --> Fusion["Frame Fusion"]

    CNN --> Fusion

    Fusion
        --> Memory["Behavior Memory"]

    Memory
        --> Decision["Fatigue Decision Engine"]

    Decision --> Alert["Alert Manager"]

    Decision --> Logger["Logger"]

    Decision --> UI["Dashboard"]

    Alert --> Vehicle["Vehicle CAN Bus"]

    Vehicle --> Display["Dashboard Display"]

    Vehicle --> Audio["Audio / Haptic Alert"]

    Logger --> Cloud["Cloud Analytics"]

    UI --> Driver["Driver Interface"]
```

## Verification

Run:

```bash
pytest tests/ -v
```

Property tests use Hypothesis and include the design property comments required by the implementation plan.
