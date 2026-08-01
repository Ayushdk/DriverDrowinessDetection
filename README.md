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
python src/models/train_model.py
```

Run the dashboard:

```bash
streamlit run app.py
```

The runtime loads `models/mobilenetv2_eye.keras` if it exists. If it is missing, the dashboard still runs with geometric signals and CNN probability defaults to zero.

## Configuration

Default thresholds live in `src/vision/face_analyzer.py`.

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
src/core/                 Producer-consumer runtime orchestration
src/vision/               MediaPipe, EAR/MAR geometry, head-pose estimation
src/fatigue/              Behavior memory, fatigue scoring, prediction, safety score
src/services/             Alerts, buffered logging, PDF reports
src/models/               MobileNetV2 inference wrapper and training script
tests/                    Unit and property tests
```

## 🚀 Future Improvements

This project is currently designed as a research-oriented prototype focused on real-time driver fatigue detection. Future development will focus on transforming it into a production-ready Edge AI system capable of deployment in real vehicles.

Planned improvements include:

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
