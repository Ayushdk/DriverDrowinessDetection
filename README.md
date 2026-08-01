# AI Driver Monitoring System

A real-time AI Driver Monitoring System (DMS) that combines Computer Vision, Deep Learning, and Real-Time Systems Engineering to detect driver fatigue using facial landmarks, eye-state classification, temporal behavior analysis, and adaptive inference scheduling.

## Overview

Driver fatigue is one of the leading causes of road accidents worldwide. This project implements a hybrid AI-based Driver Monitoring System that continuously analyzes a driver's facial behavior using MediaPipe Face Mesh and a MobileNetV2 eye-state classifier.

Unlike traditional end-to-end deep learning models, this system combines geometric facial features such as EAR, MAR, and head pose with CNN-based eye classification. These signals are processed through temporal behavior memory, fatigue scoring, adaptive CNN scheduling, buffered logging, runtime profiling, and a Streamlit dashboard.

## Features

- Real-time driver fatigue detection
- MobileNetV2 eye-state classification using transfer learning
- MediaPipe Face Mesh with 468 facial landmarks
- Eye Aspect Ratio detection
- Mouth Aspect Ratio detection
- 3D head pose estimation using OpenCV `solvePnP`
- Hybrid fatigue detection using CNN and geometric features
- Multi-window temporal behavior memory
- Producer-Consumer runtime architecture
- Adaptive CNN scheduling
- Thread-safe shared state
- Runtime performance profiling
- Buffered CSV and SQLite logging
- PDF report generation
- Interactive Streamlit dashboard

## System Architecture

The application follows a Producer-Consumer architecture where camera capture, AI inference, and dashboard rendering are decoupled. This prevents expensive inference from blocking frame capture or UI rendering.

### Architecture Diagram


```mermaid
flowchart TD

    Webcam["Webcam"]

    Webcam --> Producer["Camera Producer Thread"]

    Producer --> Queue["Bounded Frame Queue"]

    Queue --> Consumer["Inference Consumer Thread"]

    Consumer --> MediaPipe["MediaPipe Face Mesh"]

    MediaPipe --> Geometry["EAR • MAR • Head Pose"]

    Geometry --> EyeCrop["Eye Region Extraction"]

    EyeCrop --> Scheduler["Adaptive CNN Scheduler"]

    Scheduler --> MobileNet["MobileNetV2"]

    MobileNet --> FrameSignal["FrameSignal"]

    FrameSignal --> Memory["Behavior Memory"]

    Memory --> Fatigue["Fatigue Engine"]

    Fatigue --> Alert["Alert Manager"]

    Fatigue --> Logger["Buffered Logger"]

    Fatigue --> Profiler["Runtime Profiler"]

    Alert --> Shared["Thread-Safe Shared State"]
    Logger --> Shared
    Profiler --> Shared

    Shared --> Dashboard["Streamlit Dashboard"]
```

## AI Pipeline

Each webcam frame follows this high-level flow:

```mermaid
flowchart TD

    A["Webcam"]

    A --> B["Camera Producer Thread"]

    B --> C["Bounded Frame Queue"]

    C --> D["Inference Consumer Thread"]

    D --> E["MediaPipe Face Mesh"]

    E --> F["Facial Landmark Detection"]

    F --> G1["EAR Calculation"]
    F --> G2["MAR Calculation"]
    F --> G3["Head Pose Estimation"]
    F --> G4["Eye Region Extraction"]

    G4 --> H["Adaptive MobileNetV2 Scheduler"]

    H --> I["MobileNetV2 Eye Classifier"]

    I --> J["Sleepy Probability"]

    G1 --> K["FrameSignal"]
    G2 --> K
    G3 --> K
    J --> K

    K --> L["BehaviorMemory"]

    L --> M["Fatigue Decision Engine"]

    M --> N{"Driver State"}

    N -->|Safe| O["Continue Monitoring"]
    N -->|Warning| P["Visual / Audio Warning"]
    N -->|Critical| Q["Alarm Triggered"]

    M --> R["Buffered Logger"]

    M --> S["Runtime Profiler"]

    O --> T["Thread-Safe Shared State"]
    P --> T
    Q --> T
    R --> T
    S --> T

    T --> U["Streamlit Dashboard"]
```
## Key Components

| Module | Responsibility |
|---|---|
| `src/core/` | Producer-Consumer runtime pipeline and orchestration |
| `src/vision/` | MediaPipe Face Mesh, EAR, MAR, head pose, and eye extraction |
| `src/models/` | MobileNetV2 inference wrapper and training pipeline |
| `src/fatigue/` | Behavior memory, fatigue scoring, prediction, and safety score |
| `src/services/` | Alerts, buffered logging, and PDF report generation |
| `app.py` | Streamlit dashboard and application lifecycle |
| `benchmark_realtime.py` | Before/after runtime benchmark harness |

## Performance Optimizations

The original prototype used a synchronous pipeline where camera capture, AI inference, logging, and UI rendering executed sequentially. The current implementation improves responsiveness through a real-time Producer-Consumer design.

### Producer-Consumer Architecture

- Camera capture runs in a dedicated producer thread.
- Inference runs in a dedicated consumer thread.
- A bounded queue keeps only recent frames to reduce stale-frame latency.
- Streamlit reads results from shared state and does not perform inference.

### Adaptive CNN Scheduling

MobileNetV2 does not run on every frame in normal conditions.

| Driver State | CNN Frequency |
|---|---|
| Safe | Every 5 frames |
| Warning / High Risk | Every 2 frames |
| Critical | Every frame |

This reduces unnecessary CNN computation while increasing model attention when the driver becomes unsafe.

### Buffered Logging

Runtime events are buffered in memory and flushed periodically. This reduces disk I/O and avoids blocking the inference pipeline on every event.

### Runtime Profiling

The dashboard and benchmark harness measure:

- Camera capture time
- Queue wait time
- MediaPipe inference time
- Feature extraction time
- Eye crop time
- MobileNetV2 inference time
- Fatigue engine time
- Logging time
- End-to-end latency
- Current FPS
- Average FPS
- Memory usage

## Benchmark Results

Measured over 1000 processed frames using the realtime benchmark harness.

| Metric | Before | After |
|---|---:|---:|
| Average FPS | 9.95 | 12.37 |
| Average CNN Inference | 75.33 ms | 38.06 ms |
| Maximum End-to-End Latency | 1535 ms | 155 ms |
| CNN Executions | 1000 | 506 |

### Observations

- CNN inference time was reduced significantly through adaptive scheduling.
- CNN executions dropped by nearly half during the benchmark.
- Worst-case latency improved because capture and inference are decoupled.
- CPU utilization remains a bottleneck, making model optimization the next highest-impact improvement.

## Dataset

The eye-state classifier is trained using the MRL Eye Dataset.

The MobileNetV2 model uses a two-phase transfer learning strategy:

1. Freeze the ImageNet backbone and train the classification head.
2. Fine-tune the upper MobileNetV2 layers using a reduced learning rate.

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

Launch the dashboard:

```bash
streamlit run app.py
```

If `models/mobilenetv2_eye.keras` is unavailable, the application continues to operate using geometric fatigue signals while CNN predictions default safely.

## Repository Structure

```text
DriverDrowsinessDetection/
|
|-- app.py
|-- benchmark_realtime.py
|
|-- src/
|   |-- core/
|   |-- vision/
|   |-- fatigue/
|   |-- services/
|   `-- models/
|
|-- assets/
|-- reports/
|-- tests/
|
|-- README.md
`-- requirements.txt
```

## Screenshots

| Dashboard | Detection View |
|---|---|
| ![Dashboard screenshot](assets/image1.png) | ![Detection view](assets/image2.png) |

## Future Roadmap

- TensorFlow Lite and INT8 quantization for edge deployment
- NVIDIA Jetson and Raspberry Pi deployment
- Automotive CAN Bus integration
- Audio and haptic driver alerts
- PERCLOS-based fatigue estimation
- Personalized driver calibration
- Fleet analytics and cloud monitoring
- LSTM or Transformer-based temporal fatigue modeling

```mermaid
flowchart LR

Camera["Camera Sensor"]
--> Capture["Frame Capture Service"]

Capture --> Queue["Frame Queue"]

Queue --> Inference["Inference Engine"]

Inference --> MediaPipe["MediaPipe Face Mesh"]
Inference --> CNN["TensorFlow Lite MobileNetV2"]

MediaPipe --> Fusion["Frame Fusion"]
CNN --> Fusion

Fusion --> Memory["Behavior Memory"]
Memory --> Decision["Fatigue Decision Engine"]

Decision --> Alert["Alert Manager"]
Decision --> Logger["Logger"]
Decision --> Dashboard["Dashboard"]

Alert --> Vehicle["Vehicle CAN Bus"]
Vehicle --> Display["Dashboard Display"]
Vehicle --> Audio["Audio / Haptic Alerts"]

Logger --> Cloud["Fleet Analytics"]
```

## Testing

Run the complete test suite:

```bash
pytest tests -v
```

The project includes automated tests covering fatigue scoring, geometric feature extraction, behavior memory, alerting, logging, and safety scoring to ensure refactoring does not alter system behavior.

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python |
| Computer Vision | OpenCV, MediaPipe |
| Deep Learning | TensorFlow, MobileNetV2 |
| Frontend | Streamlit |
| Database | SQLite |
| Visualization | Matplotlib |
| Testing | PyTest, Hypothesis |
