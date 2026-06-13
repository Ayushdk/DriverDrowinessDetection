# Requirements Document

## Introduction

The AI Driver Monitoring System (DMS) is a real-time safety application that continuously monitors a driver's behavior through a webcam. It detects fatigue, distraction, and drowsiness by combining a MobileNetV2 CNN classifier with computer vision signals (EAR, MAR, head pose). Behavioral signals are aggregated over multiple time windows and fed into a weighted fatigue confidence engine that drives a tiered alert system, a driver safety score, structured event logging, and a Streamlit dashboard with session PDF reports.

The system must never base safety decisions on a single frame; all decisions are grounded in behavioral memory over 30-second, 1-minute, and 5-minute sliding windows.

---

## Glossary

- **DMS**: Driver Monitoring System — the overall application.
- **EAR**: Eye Aspect Ratio — a geometric ratio derived from eye landmarks that indicates eye openness.
- **MAR**: Mouth Aspect Ratio — a geometric ratio derived from mouth landmarks that indicates mouth openness (yawning).
- **CNN**: Convolutional Neural Network — specifically MobileNetV2 fine-tuned for Awake/Sleepy classification.
- **MediaPipe**: Google's face mesh library providing 468 facial landmarks per frame.
- **Fatigue_Engine**: The module that computes the weighted fatigue confidence score from all input signals.
- **Fatigue_Predictor**: The module that uses linear regression over the 5-minute fatigue history to forecast fatigue 5 minutes ahead.
- **Behavior_Memory**: The sliding-window behavioral store that maintains 30s, 1min, and 5min signal histories.
- **Safety_Score**: A 0–100 penalty-based score representing the driver's overall safety state for the session.
- **Alert_Manager**: The module responsible for triggering visual, audio, and voice alerts at defined fatigue thresholds.
- **Data_Logger**: The module that writes events to CSV and SQLite.
- **Report_Generator**: The module that produces per-session PDF reports.
- **Dashboard**: The Streamlit-based real-time UI displaying camera feed, metrics, statistics, trends, and event timeline.
- **Adaptive_Baseline**: Per-session calibration values computed from the first 5 minutes of driving that normalize individual driver differences.
- **Risk_Level**: A categorical label — Safe (0–30%), Warning (31–60%), High Risk (61–80%), Critical (81–100%) — derived from the fatigue confidence score.
- **Recovery_Logic**: The mechanism that decays the fatigue confidence score over time when no fatigue symptoms are detected.
- **Frame**: A single image captured from the webcam at a point in time.
- **Session**: A continuous monitoring period from the time the DMS starts until it stops.
- **Event**: A timestamped record of a notable behavioral occurrence (blink, yawn, alert, distraction, etc.).
- **Eye_Classifier**: The module that runs the MobileNetV2 model on cropped eye images to produce an Awake/Sleepy probability.
- **Face_Analyzer**: The top-level CV pipeline module that orchestrates MediaPipe, EAR/MAR computation, head pose, and eye classification for each frame.
- **Head_Pose_Estimator**: The module that computes pitch, yaw, and roll from facial landmarks.

---

## Requirements

### Requirement 1: Environment Setup and Dependencies

**User Story:** As a developer, I want a complete and pinned set of dependencies, so that the system can be installed and run reproducibly on any compatible machine.

#### Acceptance Criteria

1. THE DMS SHALL provide a `requirements.txt` file listing all Python dependencies with pinned version numbers.
2. THE DMS SHALL depend on TensorFlow/Keras, OpenCV, MediaPipe, Streamlit, NumPy, SciPy, scikit-learn, ReportLab (or equivalent PDF library), and SQLite3 support.
3. WHEN a developer runs `pip install -r requirements.txt`, THE DMS SHALL install all dependencies without unresolvable conflicts.

---

### Requirement 2: MobileNetV2 Model Training

**User Story:** As a developer, I want to train a MobileNetV2-based eye classifier on the existing dataset, so that the model can distinguish Awake from Sleepy eye states.

#### Acceptance Criteria

1. THE Eye_Classifier SHALL use MobileNetV2 pre-trained on ImageNet as the base model with transfer learning.
2. WHEN training is initiated, THE DMS SHALL load images from `data/train/awake`, `data/train/sleepy`, `data/val/awake`, and `data/val/sleepy`.
3. THE DMS SHALL apply data augmentation (horizontal flip, brightness jitter, zoom) during training.
4. WHEN training completes, THE DMS SHALL save the trained model to `models/mobilenetv2_eye.keras`.
5. THE DMS SHALL achieve a validation accuracy of at least 85% on the validation split.
6. WHEN training completes, THE DMS SHALL report training accuracy, validation accuracy, and loss curves.
7. THE DMS SHALL support evaluation on the held-out test split at `data/test/awake` and `data/test/sleepy`.

---

### Requirement 3: Computer Vision Pipeline (Face Analysis)

**User Story:** As a system engineer, I want per-frame facial landmark extraction and signal computation, so that behavioral metrics are available for every captured frame.

#### Acceptance Criteria

1. WHEN a frame is received, THE Face_Analyzer SHALL detect facial landmarks using MediaPipe Face Mesh.
2. WHEN landmarks are detected, THE Face_Analyzer SHALL compute the EAR for both eyes using the standard 6-point formula.
3. WHEN landmarks are detected, THE Face_Analyzer SHALL compute the MAR using the standard mouth landmark points.
4. WHEN landmarks are detected, THE Head_Pose_Estimator SHALL compute pitch, yaw, and roll angles in degrees using a PnP solver.
5. WHEN landmarks are detected, THE Face_Analyzer SHALL crop the eye region and pass it to the Eye_Classifier to obtain an Awake/Sleepy probability.
6. IF no face is detected in a frame, THEN THE Face_Analyzer SHALL return a null/absent signal for that frame without raising an exception.
7. THE Face_Analyzer SHALL process frames at a target rate of at least 15 frames per second on a standard laptop CPU.
8. WHEN the EAR falls below a configurable threshold, THE Face_Analyzer SHALL flag the frame as an eye-closure event.
9. WHEN the MAR exceeds a configurable threshold, THE Face_Analyzer SHALL flag the frame as a yawn event.
10. WHEN the absolute yaw angle exceeds a configurable threshold, THE Face_Analyzer SHALL flag the frame as a distraction event.
11. WHEN the absolute pitch angle exceeds a configurable threshold (head drooping), THE Face_Analyzer SHALL flag the frame as a head-down event.

---

### Requirement 4: Behavioral Memory Engine

**User Story:** As a safety engineer, I want multi-window behavioral history, so that fatigue decisions are based on sustained patterns rather than single-frame noise.

#### Acceptance Criteria

1. THE Behavior_Memory SHALL maintain rolling signal buffers for three time windows: 30 seconds, 1 minute, and 5 minutes.
2. WHEN a new frame signal is received, THE Behavior_Memory SHALL append it to all three buffers and evict entries outside each window's time boundary.
3. THE Behavior_Memory SHALL track cumulative counts per session for: total blinks, total yawns, total eye-closure events, total distraction events, and total alerts triggered.
4. THE Behavior_Memory SHALL expose per-window aggregates: average EAR, average MAR, blink rate (blinks/min), yawn rate (yawns/min), eye-closure duration (seconds), distraction duration (seconds), and average CNN sleepy probability.
5. WHEN the session starts, THE Behavior_Memory SHALL initialize all buffers to empty and all counts to zero.
6. THE Behavior_Memory SHALL support an adaptive baseline calibration phase during the first 2 minutes of the session, recording the driver's personal resting EAR and MAR values.
7. WHEN the calibration phase ends, THE Behavior_Memory SHALL store baseline EAR and MAR values that the Fatigue_Engine uses as personal thresholds.

---

### Requirement 5: Fatigue Confidence Engine

**User Story:** As a safety engineer, I want a weighted, multi-signal fatigue confidence score, so that the system accurately reflects the driver's true fatigue state.

#### Acceptance Criteria

1. THE Fatigue_Engine SHALL compute a fatigue confidence score in the range [0.0, 1.0] using the following weighted formula:
   - `fatigue_confidence = (0.25 × cnn_score + 0.25 × eye_closure_score + 0.15 × yawn_score + 0.15 × head_pose_score + 0.15 × distraction_score + 0.05 × blink_rate_score) × adaptive_multiplier`
2. WHEN fatigue confidence is computed, THE Fatigue_Engine SHALL derive each component score from the 1-minute behavioral window.
3. THE Fatigue_Engine SHALL compute `cnn_score` as the average CNN sleepy probability over the last 60 seconds.
4. THE Fatigue_Engine SHALL compute `eye_closure_score` from both closure duration and closure rate within the 1-minute window.
5. THE Fatigue_Engine SHALL compute `yawn_score` as the yawn count per 5-minute window, normalized to [0, 1].
6. THE Fatigue_Engine SHALL compute `head_pose_score` from the cumulative head-down duration within the 1-minute window.
7. THE Fatigue_Engine SHALL compute `distraction_score` from the cumulative look-away duration within the 1-minute window.
8. THE Fatigue_Engine SHALL compute `blink_rate_score` from deviation of the current blink rate from the baseline blink rate.
9. THE Fatigue_Engine SHALL compute `adaptive_multiplier` from the driver's baseline data: drivers with lower baseline EAR receive a higher multiplier.
10. WHEN no fatigue symptoms are detected for a configurable recovery period, THE Fatigue_Engine SHALL apply recovery logic that gradually decays the fatigue confidence score toward zero.
11. THE Fatigue_Engine SHALL expose the individual component scores alongside the composite fatigue confidence score.

---

### Requirement 6: Risk Level Classification

**User Story:** As a safety officer, I want discrete risk levels derived from the fatigue score, so that alerts and responses are calibrated to the severity of driver impairment.

#### Acceptance Criteria

1. WHEN the fatigue confidence score is in [0.0, 0.30], THE DMS SHALL classify the Risk_Level as "Safe".
2. WHEN the fatigue confidence score is in (0.30, 0.60], THE DMS SHALL classify the Risk_Level as "Warning" and associate the message "Fatigue Increasing".
3. WHEN the fatigue confidence score is in (0.60, 0.80], THE DMS SHALL classify the Risk_Level as "High Risk" and associate the message "Take a Break".
4. WHEN the fatigue confidence score is in (0.80, 1.00], THE DMS SHALL classify the Risk_Level as "Critical" and associate the message "DROWSINESS DETECTED".
5. THE DMS SHALL re-evaluate the Risk_Level on every fatigue confidence score update.

---

### Requirement 7: Fatigue Trend Prediction

**User Story:** As a driver, I want to know where my fatigue is heading over the next 5 minutes, so that I can take preventive action before reaching a critical state.

#### Acceptance Criteria

1. THE Fatigue_Predictor SHALL use linear regression over the 5-minute fatigue score history to forecast the fatigue confidence score 5 minutes into the future.
2. WHEN fewer than 30 seconds of history are available, THE Fatigue_Predictor SHALL return a null/unavailable prediction.
3. THE Fatigue_Predictor SHALL clamp the predicted score to [0.0, 1.0].
4. THE Fatigue_Predictor SHALL expose the slope of the regression line as a fatigue trend indicator (positive = worsening, negative = improving).
5. WHEN the predicted score exceeds the High Risk threshold, THE Fatigue_Predictor SHALL flag an early warning to the Alert_Manager.

---

### Requirement 8: Driver Safety Score

**User Story:** As a fleet manager, I want a single 0–100 session safety score, so that I can compare driver performance across sessions.

#### Acceptance Criteria

1. THE Safety_Score SHALL initialize to 100 at the start of each session.
2. THE Safety_Score SHALL deduct points for each alert event, eye-closure event, yawn event, distraction event, and head-down event according to a configurable penalty table.
3. THE Safety_Score SHALL never fall below 0.
4. THE Safety_Score SHALL be updated on every new event.
5. THE Safety_Score SHALL be included in session summary logs and PDF reports.

---

### Requirement 9: Alert System

**User Story:** As a driver, I want timely and escalating alerts, so that I am warned before my fatigue reaches a dangerous level.

#### Acceptance Criteria

1. WHEN the Risk_Level transitions to "Warning", THE Alert_Manager SHALL trigger a visual alert on the Dashboard.
2. WHEN the Risk_Level transitions to "Critical", THE Alert_Manager SHALL trigger a visual alert, an audio alert using `assets/alert.wav`, and a voice alert with the message "DROWSINESS DETECTED".
3. THE Alert_Manager SHALL enforce a configurable minimum interval between repeated alerts of the same type to prevent alert fatigue.
4. WHEN the Risk_Level returns to "Safe", THE Alert_Manager SHALL clear active alerts.
5. THE Alert_Manager SHALL log every alert event with a timestamp to the Data_Logger.
6. WHEN the Fatigue_Predictor issues an early warning, THE Alert_Manager SHALL trigger a predictive "Fatigue Increasing Ahead" visual alert.

---

### Requirement 10: Data Logging

**User Story:** As a data analyst, I want all events persisted to structured storage, so that sessions can be reviewed and analyzed post-drive.

#### Acceptance Criteria

1. THE Data_Logger SHALL write every event to `logs/events.csv` with columns: timestamp, session_id, event_type, severity, fatigue_score, safety_score, ear, mar, pitch, yaw, roll, cnn_probability.
2. THE Data_Logger SHALL write session summaries to `logs/sessions.db` (SQLite) with columns: session_id, start_time, end_time, duration_seconds, max_fatigue_score, min_safety_score, total_alerts, total_yawns, total_blinks, total_distractions, final_risk_level.
3. WHEN a new session starts, THE Data_Logger SHALL generate a unique session_id.
4. THE Data_Logger SHALL flush event writes to CSV within 1 second of the event occurring.
5. IF a write error occurs, THEN THE Data_Logger SHALL log the error to stderr and continue operation without crashing the DMS.

---

### Requirement 11: Session PDF Report

**User Story:** As a fleet manager, I want an auto-generated PDF report per session, so that I have a permanent, shareable record of each drive.

#### Acceptance Criteria

1. WHEN a session ends, THE Report_Generator SHALL produce a PDF report saved to `reports/session_{session_id}.pdf`.
2. THE Report_Generator SHALL include in the PDF: session metadata (start/end time, duration), final safety score, risk level distribution (time spent in each level), peak fatigue score, total event counts (alerts, yawns, blinks, distractions), and a fatigue score time-series chart.
3. THE Report_Generator SHALL embed the fatigue score trend chart as an inline image in the PDF.
4. IF the `reports/` directory does not exist, THEN THE Report_Generator SHALL create it before writing.
5. THE Report_Generator SHALL complete PDF generation within 10 seconds of session end.

---

### Requirement 12: Streamlit Dashboard

**User Story:** As a driver or safety operator, I want a real-time dashboard, so that I can monitor all driver metrics and session history at a glance.

#### Acceptance Criteria

1. THE Dashboard SHALL display a live camera feed with facial landmark overlays, EAR/MAR values, and the current Risk_Level label rendered on the frame.
2. THE Dashboard SHALL display live metrics: EAR, MAR, Pitch, Yaw, Roll, CNN confidence, fatigue confidence score, and Risk_Level, refreshed on every processed frame.
3. THE Dashboard SHALL display session behavior statistics: total blinks, total yawns, total eye-closure events, total distraction events, and total alerts.
4. THE Dashboard SHALL display trend graphs for: fatigue score over time, yawns per minute, blink rate over time, and distraction frequency over time.
5. THE Dashboard SHALL display an event timeline: a scrollable, timestamped log of all events for the current session.
6. THE Dashboard SHALL display the current Driver Safety Score (0–100) prominently.
7. THE Dashboard SHALL display the fatigue trend prediction (predicted score 5 minutes ahead) when available.
8. WHEN the Risk_Level is "Warning" or higher, THE Dashboard SHALL highlight the risk indicator with a color-coded visual cue (yellow for Warning, orange for High Risk, red for Critical).
9. THE Dashboard SHALL refresh the display at a rate consistent with the frame processing rate (≥15 fps equivalent for live feed, ≥1 Hz for metrics panels).
10. THE Dashboard SHALL provide a "Start Session" and "Stop Session" control to begin and end monitoring.

---

### Requirement 14: Critical Event Screenshot Capture

**User Story:** As a fleet manager, I want visual evidence of critical fatigue events, so that I can review exactly what happened during a session.

#### Acceptance Criteria

1. WHEN the Risk_Level transitions to "Critical", THE DMS SHALL save the current annotated frame as a PNG image to the `captures/` directory.
2. THE DMS SHALL name the screenshot using the format `critical_{session_id}_{timestamp}.png`.
3. IF the `captures/` directory does not exist, THEN THE DMS SHALL create it before saving.
4. THE Data_Logger SHALL include a reference to the screenshot file path in the event log row for that critical alert event.
5. THE Report_Generator SHALL include references to captured critical screenshots in the session PDF report.

---

### Requirement 13: Session Lifecycle Management

**User Story:** As a user, I want clear session start and stop behavior, so that each drive is cleanly separated and all data is properly saved.

#### Acceptance Criteria

1. WHEN the user clicks "Start Session", THE DMS SHALL initialize a new session, reset all counters and buffers, open the webcam, and begin the adaptive baseline calibration phase.
2. WHEN the user clicks "Stop Session", THE DMS SHALL stop webcam capture, finalize event logging, compute the final safety score, trigger PDF report generation, and close the SQLite connection cleanly.
3. WHEN the session is in the calibration phase (first 2 minutes), THE Dashboard SHALL display a "Calibrating..." indicator.
4. IF the webcam cannot be opened, THEN THE DMS SHALL display an error message on the Dashboard and not start the session.
5. THE DMS SHALL support only one active session at a time.
