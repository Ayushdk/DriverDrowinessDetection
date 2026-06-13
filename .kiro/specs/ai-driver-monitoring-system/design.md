# Design Document: AI Driver Monitoring System

## Overview

The AI Driver Monitoring System (DMS) is a real-time Python application that monitors driver fatigue through a laptop webcam. It combines a fine-tuned MobileNetV2 CNN (eye state classification), geometric computer vision signals (EAR, MAR, head pose via MediaPipe), and a multi-window behavioral memory engine to compute a weighted fatigue confidence score. That score drives a tiered alert system, a penalty-based driver safety score, structured CSV/SQLite logging, per-session PDF reports, and a live Streamlit dashboard.

The architecture is explicitly pipeline-based: raw frames flow through CV extraction → behavioral aggregation → fatigue scoring → alerting/logging/display. No single frame ever triggers a safety decision; all thresholds are applied to windowed aggregates.

---

## Architecture

```
Webcam (OpenCV VideoCapture)
        │
        ▼
Face_Analyzer (face_analyzer.py)
  ├── MediaPipe Face Mesh  → 468 landmarks
  ├── EAR / MAR  (ear_mar.py)
  ├── Head_Pose_Estimator  (head_pose.py)
  └── Eye_Classifier CNN   (eye_classifier.py)
        │
        ▼
Behavior_Memory (driver_memory.py)
  ├── 30s buffer
  ├── 1min buffer
  └── 5min buffer + adaptive baseline
        │
        ▼
Fatigue_Engine (fatigue_engine.py)
  └── weighted formula → fatigue_confidence [0,1]
        │
        ├──→ Fatigue_Predictor (fatigue_predictor.py)  → 5-min forecast
        ├──→ Safety_Score      (safety_score.py)        → 0–100
        ├──→ Alert_Manager     (alert_system.py)        → visual/audio/voice
        ├──→ Data_Logger       (data_logger.py)         → CSV + SQLite
        └──→ Report_Generator  (report_generator.py)   → PDF on session end
                │
                ▼
        Dashboard (app.py — Streamlit)
          ├── Section 1: Live camera feed
          ├── Section 2: Live metrics
          ├── Section 3: Behavior statistics
          ├── Section 4: Trend graphs
          └── Section 5: Event timeline
```

### Design Decisions

- **MobileNetV2 transfer learning** over a custom CNN: ImageNet weights give strong feature extraction for eye images with far less training data and compute.
- **MediaPipe Face Mesh** over dlib/Haar cascades: 468 landmarks at real-time speed; no extra model files; robust to partial occlusion.
- **Sliding-window buffers** over global session averages: prevents early-session data from masking recent fatigue onset.
- **Linear regression for trend prediction** over deep sequence models: interpretable, fast, works with small windows (30s–5min), and produces a meaningful slope coefficient.
- **Streamlit** over Flask/Dash: minimal boilerplate for reactive Python dashboards; `st.empty()` containers support in-place updates without page reload.
- **SQLite + CSV dual logging**: CSV for lightweight streaming writes per event; SQLite for structured session summaries with queryability.
- **ReportLab** for PDF: pure Python, no system dependencies, supports inline Matplotlib chart images.

---

## Components and Interfaces

### 2.1 `src/eye_classifier.py` — Eye_Classifier

Wraps the Keras model for inference.

```python
class EyeClassifier:
    def __init__(self, model_path: str): ...
    def predict(self, eye_image: np.ndarray) -> tuple[float, float]:
        """Returns (sleepy_probability, model_confidence) both in [0, 1].
        sleepy_probability: raw sigmoid output.
        model_confidence: max(prob, 1-prob) — how certain the model is."""
    def load_model(self, model_path: str) -> None: ...
```

- Resizes input to 224×224, normalizes to [0,1], runs model.predict().
- Returns a single float (sleepy probability) and a model confidence value: `confidence = max(sleepy_prob, 1 - sleepy_prob)`.

### 2.2 `src/train_model.py` — Training Script

Standalone script (not imported by runtime).

```
train_model.py
  ├── build_model()         → Keras Model (MobileNetV2 base + custom head)
  ├── get_data_generators() → (train_gen, val_gen, test_gen)
  ├── train()               → trains, saves to models/mobilenetv2_eye.keras
  └── evaluate()            → prints test accuracy/report
```

Architecture:
- Base: `MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))`
- Head: `GlobalAveragePooling2D → Dense(128, relu) → Dropout(0.3) → Dense(1, sigmoid)`
- Phase 1: freeze base, train head (10 epochs, lr=1e-3)
- Phase 2: unfreeze last 20 layers, fine-tune (10 epochs, lr=1e-5)
- Augmentation: `ImageDataGenerator(horizontal_flip=True, brightness_range=[0.8,1.2], zoom_range=0.1)`

### 2.3 `src/ear_mar.py` — EAR/MAR Computation

Pure functions, no state.

```python
def compute_ear(landmarks: list[tuple], eye_indices: list[int]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)"""

def compute_mar(landmarks: list[tuple], mouth_indices: list[int]) -> float:
    """MAR = vertical mouth opening / horizontal mouth width"""
```

MediaPipe landmark indices used:
- Left eye: [362, 385, 387, 263, 373, 380]
- Right eye: [33, 160, 158, 133, 153, 144]
- Mouth: [61, 291, 39, 181, 0, 17, 269, 405] (outer lip)

### 2.4 `src/head_pose.py` — Head_Pose_Estimator

```python
class HeadPoseEstimator:
    def __init__(self, frame_shape: tuple): ...
    def estimate(self, landmarks: list[tuple]) -> tuple[float, float, float]:
        """Returns (pitch_deg, yaw_deg, roll_deg). Uses solvePnP."""
```

3D model points: nose tip, chin, left eye corner, right eye corner, left mouth corner, right mouth corner — standard 6-point PnP model. Camera matrix estimated from frame dimensions (focal length ≈ frame width).

### 2.5 `src/face_analyzer.py` — Face_Analyzer

```python
class FaceAnalyzer:
    def __init__(self, eye_classifier: EyeClassifier, config: dict): ...
    def analyze_frame(self, frame: np.ndarray) -> FrameSignal | None:
        """Returns None if no face detected. Otherwise returns FrameSignal."""

@dataclass
class FrameSignal:
    timestamp: float
    ear: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    cnn_sleepy_prob: float
    is_eye_closed: bool    # EAR < threshold
    is_yawning: bool       # MAR > threshold
    is_distracted: bool    # |yaw| > threshold
    is_head_down: bool     # pitch > threshold
    annotated_frame: np.ndarray
```

Default thresholds (configurable via `config` dict):
- `ear_closed_threshold`: 0.20
- `mar_yawn_threshold`: 0.60
- `yaw_distraction_threshold`: 30.0  (degrees)
- `pitch_head_down_threshold`: 20.0  (degrees)

### 2.6 `src/driver_memory.py` — Behavior_Memory

```python
class BehaviorMemory:
    WINDOWS = {"30s": 30, "1min": 60, "5min": 300}

    def update(self, signal: FrameSignal) -> None: ...

    def get_window_stats(self, window: str) -> WindowStats: ...

    def get_session_totals(self) -> SessionTotals: ...

    def is_calibrating(self) -> bool: ...  # True during first 2 minutes

    def get_baseline(self) -> Baseline | None: ...

@dataclass
class WindowStats:
    avg_ear: float
    avg_mar: float
    avg_cnn_sleepy_prob: float
    blink_rate_per_min: float
    yawn_rate_per_5min: float
    eye_closure_duration_sec: float
    distraction_duration_sec: float
    head_down_duration_sec: float

@dataclass
class SessionTotals:
    total_blinks: int
    total_yawns: int
    total_eye_closures: int
    total_distractions: int
    total_alerts: int

@dataclass
class Baseline:
    ear: float
    mar: float
    blink_rate: float
    calibration_complete: bool
```

Blink detection: EAR transitions from above threshold to below and back up within 150–400ms.

Signal histories (for richer analytics and reports): the memory also maintains rolling deques for `ear_history`, `mar_history`, and `cnn_history` over the 5-minute window, exposed via `get_signal_history(signal: str) -> list[tuple[float, float]]` (list of (timestamp, value) tuples).

### 2.7 `src/fatigue_engine.py` — Fatigue_Engine

```python
class FatigueEngine:
    WEIGHTS = {
        "cnn": 0.25,
        "eye_closure": 0.25,
        "yawn": 0.15,
        "head_pose": 0.15,
        "distraction": 0.15,
        "blink_rate": 0.05,
    }

    def compute(
        self,
        stats_1min: WindowStats,
        stats_5min: WindowStats,
        baseline: Baseline | None,
        previous_score: float,
    ) -> FatigueResult: ...

@dataclass
class FatigueResult:
    fatigue_confidence: float   # [0, 1]
    cnn_score: float
    eye_closure_score: float
    yawn_score: float
    head_pose_score: float
    distraction_score: float
    blink_rate_score: float
    adaptive_multiplier: float
    risk_level: str             # "Safe" | "Warning" | "High Risk" | "Critical"
    risk_message: str
```

Component normalization:
- `cnn_score` = `stats_1min.avg_cnn_sleepy_prob` (already [0,1])
- `eye_closure_score` = min(1.0, closure_duration_sec / 30.0) (30s = max)
- `yawn_score` = min(1.0, yawn_rate_per_5min / 6.0) (6 yawns/5min = max)
- `head_pose_score` = min(1.0, head_down_duration_sec / 30.0)
- `distraction_score` = min(1.0, distraction_duration_sec / 30.0)
- `blink_rate_score` = min(1.0, abs(blink_rate - baseline.blink_rate) / 10.0) if baseline else 0.0
- `adaptive_multiplier` = 1.0 + max(0, (0.20 - baseline.ear) / 0.20) * 0.3 if baseline else 1.0

Recovery logic: if all component scores < 0.05 for > 60 seconds, decay fatigue by 0.02/sec until 0.

### 2.8 `src/fatigue_predictor.py` — Fatigue_Predictor

```python
class FatiguePredictor:
    def update(self, timestamp: float, score: float) -> None: ...

    def predict(self) -> PredictionResult | None:
        """Returns None if < 30s of history available."""

@dataclass
class PredictionResult:
    predicted_score: float    # clamped [0, 1]
    slope: float              # positive = worsening
    confidence: float         # R² of regression
    warn_ahead: bool          # predicted_score > 0.60
```

Uses `scipy.stats.linregress` over the 5-minute score history. Predicts 300 seconds ahead by extrapolating the fitted line.

The predictor is designed with a pluggable strategy pattern so future implementations (LSTM, XGBoost, Prophet) can be substituted without touching the rest of the system:

```python
class FatiguePredictor:
    """Pluggable predictor. Default strategy: linear regression.
    To swap: pass a different strategy object implementing .fit_predict(times, scores, horizon)."""
```

### 2.9 `src/safety_score.py` — Safety_Score

```python
class SafetyScore:
    PENALTIES = {
        "alert_warning": 3,
        "alert_high_risk": 5,
        "alert_critical": 10,
        "eye_closure_prolonged": 2,   # closure > 2s
        "yawn": 1,
        "distraction_prolonged": 2,   # distraction > 3s
        "head_down_prolonged": 2,     # head down > 3s
    }

    def __init__(self): self._score = 100

    def apply_penalty(self, event_type: str) -> None: ...

    @property
    def score(self) -> int: ...   # clamped [0, 100]
```

### 2.10 `src/alert_system.py` — Alert_Manager

```python
class AlertManager:
    def __init__(self, alert_wav_path: str, min_interval_sec: float = 30.0): ...

    def evaluate(self, result: FatigueResult, prediction: PredictionResult | None) -> list[AlertEvent]: ...

    def clear(self) -> None: ...

@dataclass
class AlertEvent:
    timestamp: float
    alert_type: str    # "visual" | "audio" | "voice" | "predictive"
    severity: str      # "Warning" | "High Risk" | "Critical"
    message: str
```

Audio playback: `pygame.mixer` or `simpleaudio` for non-blocking `.wav` playback.
Voice: `pyttsx3` text-to-speech, rate=150, run in a daemon thread.

### 2.11 `src/data_logger.py` — Data_Logger

```python
class DataLogger:
    def __init__(self, csv_path: str, db_path: str): ...

    def start_session(self) -> str:          # returns session_id (UUID4)
    def log_event(self, event: LogEvent) -> None: ...
    def end_session(self, summary: SessionSummary) -> None: ...
    def close(self) -> None: ...

@dataclass
class LogEvent:
    timestamp: float
    session_id: str
    event_type: str
    severity: str
    fatigue_score: float
    safety_score: int
    ear: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    cnn_probability: float

@dataclass
class SessionSummary:
    session_id: str
    start_time: float
    end_time: float
    duration_seconds: float
    max_fatigue_score: float
    min_safety_score: int
    total_alerts: int
    total_yawns: int
    total_blinks: int
    total_distractions: int
    final_risk_level: str
```

CSV writes use Python's `csv.writer` with `flush()` after each row.
SQLite uses `sqlite3` stdlib; session summary written at session end.

### 2.12 `src/report_generator.py` — Report_Generator

```python
class ReportGenerator:
    def __init__(self, reports_dir: str): ...

    def generate(
        self,
        summary: SessionSummary,
        fatigue_history: list[tuple[float, float]],  # [(timestamp, score), ...]
        event_log: list[LogEvent],
        critical_screenshots: list[str],             # list of capture file paths
    ) -> str:  # returns path to PDF
```

Uses ReportLab `SimpleDocTemplate`. Embeds a Matplotlib fatigue trend chart saved to a BytesIO buffer and inserted via `reportlab.platypus.Image`. Includes a table of critical event screenshots with timestamps.

### 2.13 Critical Screenshot Capture (inline in `app.py` / `alert_system.py`)

When Risk_Level transitions to Critical, the pipeline saves the annotated frame:

```python
def save_critical_screenshot(frame: np.ndarray, session_id: str, timestamp: float, captures_dir: str = "captures") -> str:
    """Saves annotated frame as PNG. Creates captures/ dir if needed. Returns file path."""
```

File naming: `captures/critical_{session_id}_{YYYY-MM-DD_HH-MM-SS}.png`

### 2.14 `app.py` — Streamlit Dashboard

```python
# Streamlit app with 5 sections
# Uses st.session_state for all mutable state
# Main loop: st.empty() containers updated via time.sleep(0.05) rerun cycle

Sections:
  1. Live Camera Feed    — st.image(), annotated frame bytes
  2. Live Metrics        — st.metric() columns: EAR, MAR, Pitch, Yaw, Roll, CNN Sleepy%, CNN Confidence%, Fatigue%, Risk
  3. Behavior Statistics — st.dataframe() or metric tiles: Blinks, Yawns, Closures, Distractions, Alerts
  4. Trend Graphs        — st.line_chart() for fatigue score, yawn/min, blink rate, distraction freq
  5. Event Timeline      — st.dataframe() with scrollable event log, auto-appended
```

Session control: sidebar `st.button("Start Session")` / `st.button("Stop Session")`.
Risk level color coding: injected via `st.markdown` with HTML/CSS background color.

---

## Data Models

### Frame-Level Signal
```
FrameSignal {
  timestamp: float          # Unix epoch seconds
  ear: float                # [0, ~0.5]; typical open eye ~0.25–0.35
  mar: float                # [0, ~1.0]; yawn threshold ~0.6
  pitch: float              # degrees; positive = head down
  yaw: float                # degrees; |yaw|>30 = distracted
  roll: float               # degrees; cosmetic
  cnn_sleepy_prob: float    # [0, 1]
  cnn_model_confidence: float  # max(prob, 1-prob) — model certainty [0.5, 1]
  is_eye_closed: bool
  is_yawning: bool
  is_distracted: bool
  is_head_down: bool
  annotated_frame: ndarray  # BGR, 640×480
}
```

### Session Data Flow
```
Frame → FrameSignal → BehaviorMemory → WindowStats
                                     ↘
                               FatigueEngine → FatigueResult
                                              ↘
                                        AlertManager → AlertEvent[]
                                              ↘
                                        SafetyScore
                                              ↘
                                        DataLogger → CSV row + SQLite
                                              ↘
                                        Dashboard update
```

### SQLite Schema
```sql
CREATE TABLE sessions (
    session_id      TEXT PRIMARY KEY,
    start_time      REAL,
    end_time        REAL,
    duration_seconds REAL,
    max_fatigue_score REAL,
    min_safety_score  INTEGER,
    total_alerts    INTEGER,
    total_yawns     INTEGER,
    total_blinks    INTEGER,
    total_distractions INTEGER,
    final_risk_level TEXT
);
```

### CSV Schema
```
timestamp, session_id, event_type, severity, fatigue_score, safety_score,
ear, mar, pitch, yaw, roll, cnn_probability
```

---

## Correctness Properties

A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.

### Property 1: Fatigue confidence is always in range

*For any* combination of valid component scores and adaptive multiplier, the computed fatigue confidence must be in [0.0, 1.0].

**Validates: Requirements 5.1**

---

### Property 2: Risk level is always consistent with fatigue score

*For any* fatigue confidence score, the assigned Risk_Level must exactly match the defined threshold bands: [0, 0.30] → Safe, (0.30, 0.60] → Warning, (0.60, 0.80] → High Risk, (0.80, 1.00] → Critical.

**Validates: Requirements 6.1, 6.2, 6.3, 6.4**

---

### Property 3: Fatigue formula weights sum to 1.0

*For any* call to the fatigue engine with an adaptive multiplier of 1.0, the sum of all weight coefficients (0.25 + 0.25 + 0.15 + 0.15 + 0.15 + 0.05) must equal 1.0, ensuring the unscaled score is a proper weighted average.

**Validates: Requirements 5.1**

---

### Property 4: Safety score is monotonically non-increasing

*For any* sequence of penalty-applying events, the safety score after each event must be less than or equal to the score before that event, and must never go below 0.

**Validates: Requirements 8.2, 8.3**

---

### Property 5: Behavioral memory window eviction

*For any* stream of FrameSignals, the Behavior_Memory's 30s buffer must contain only signals with timestamps within the last 30 seconds, the 1min buffer within 60 seconds, and the 5min buffer within 300 seconds.

**Validates: Requirements 4.1, 4.2**

---

### Property 6: EAR formula invariant

*For any* set of 6 eye landmark coordinates, compute_ear must return a value ≥ 0.0, and the result must equal (|p2−p6| + |p3−p5|) / (2 × |p1−p4|) by definition.

**Validates: Requirements 3.2**

---

### Property 7: MAR formula invariant

*For any* set of mouth landmark coordinates, compute_mar must return a value ≥ 0.0, representing the ratio of vertical opening to horizontal width.

**Validates: Requirements 3.3**

---

### Property 8: Fatigue predictor output clamping

*For any* fatigue score history producing a linear regression extrapolation, the predicted score must be clamped to [0.0, 1.0] regardless of the regression line's extrapolated value.

**Validates: Requirements 7.3**

---

### Property 9: Recovery logic is monotonically decreasing

*For any* sequence of frames with no fatigue symptoms (all component scores < 0.05 for > 60s), the fatigue confidence score must decrease or stay the same on each update (never increase during recovery).

**Validates: Requirements 5.10**

---

### Property 10: Data logger CSV round-trip

*For any* LogEvent written to CSV, reading that row back and parsing it must produce values equal to the original LogEvent's fields (within floating-point tolerance).

**Validates: Requirements 10.1**

---

### Property 11: Session totals are non-decreasing

*For any* sequence of behavioral events within a session, the session total counts for blinks, yawns, closures, distractions, and alerts must be non-decreasing (totals never go down during a session).

**Validates: Requirements 4.3**

---

## Error Handling

| Scenario | Module | Behavior |
|---|---|---|
| No face detected in frame | Face_Analyzer | Returns `None`; pipeline skips update |
| Webcam unavailable | app.py | Displays error message; session not started |
| Model file missing | EyeClassifier | Raises `FileNotFoundError` with descriptive message |
| Write error in CSV/SQLite | Data_Logger | Logs to stderr; continues operation |
| PDF directory missing | Report_Generator | Creates `reports/` directory |
| Prediction unavailable (<30s history) | Fatigue_Predictor | Returns `None`; Dashboard shows "—" |
| Alert audio file missing | Alert_Manager | Falls back to visual-only alert; logs warning |
| MediaPipe initialization failure | Face_Analyzer | Raises with clear message; app shows setup error |

---

## Testing Strategy

### Dual Testing Approach

Both unit tests and property-based tests are required and complementary:
- **Unit tests** catch concrete bugs with specific examples, edge cases, and integration points
- **Property-based tests** verify universal correctness across all valid inputs through randomization

### Property-Based Testing Library

Use **Hypothesis** (`hypothesis` Python library) for all property-based tests.

Each property test must run a minimum of **100 iterations** (configured via `@settings(max_examples=100)`).

Each test must reference its design property with a comment in the format:
`# Feature: ai-driver-monitoring-system, Property N: <property_text>`

### Property Test Coverage

| Property | Test Description |
|---|---|
| P1: Fatigue range | Generate random component scores ∈ [0,1] and multipliers ∈ [0.8,1.3]; assert result ∈ [0,1] |
| P2: Risk level consistency | Generate random fatigue scores; assert risk level matches threshold bands exactly |
| P3: Weight sum | Static check that WEIGHTS values sum to 1.0 |
| P4: Safety score monotonic | Generate random event sequences; assert score never increases and stays ≥ 0 |
| P5: Memory window eviction | Generate random timestamped signals; assert buffers contain only in-window entries |
| P6: EAR formula | Generate random 2D landmark coords; assert EAR ≥ 0 and matches formula |
| P7: MAR formula | Generate random 2D landmark coords; assert MAR ≥ 0 and matches formula |
| P8: Predictor clamping | Generate score histories with extreme trends; assert prediction ∈ [0,1] |
| P9: Recovery monotonic | Generate recovery-phase sequences; assert fatigue score never increases |
| P10: CSV round-trip | Generate random LogEvent objects; write then read back; assert field equality |
| P11: Session totals | Generate event streams; assert all totals are non-decreasing |

### Unit Test Coverage

- `EyeClassifier.predict`: test with known awake/sleepy eye image crops
- `FatigueEngine.compute`: test boundary fatigue score values (0.0, 0.30, 0.60, 0.80, 1.0)
- `AlertManager.evaluate`: test that alerts fire at correct thresholds and respect min_interval
- `ReportGenerator.generate`: test that PDF is created and non-empty
- `DataLogger`: test session start/end writes correct rows
- `FaceAnalyzer.analyze_frame`: test with blank frame (no face → None), and a synthetic face image

### Test File Structure

```
tests/
├── test_ear_mar.py           # P6, P7 + unit tests
├── test_fatigue_engine.py    # P1, P2, P3, P9 + unit tests
├── test_safety_score.py      # P4 + unit tests
├── test_driver_memory.py     # P5, P11 + unit tests
├── test_fatigue_predictor.py # P8 + unit tests
├── test_data_logger.py       # P10 + unit tests
└── test_alert_system.py      # unit tests
```
