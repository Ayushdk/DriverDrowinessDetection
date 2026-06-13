# Implementation Plan: AI Driver Monitoring System

## Overview

Implementation follows a strict bottom-up pipeline order: environment setup → CV pipeline → behavioral engine → ML pipeline → alert/logging → dashboard → documentation/verification. Each phase produces fully integrated, runnable code before the next begins. No module is left as a stub.

---

## Tasks

- [~] 1. Phase 0 — Environment Setup
  - Create `requirements.txt` with all pinned dependencies: tensorflow==2.15.0, keras, opencv-python, mediapipe, streamlit, numpy, scipy, scikit-learn, reportlab, matplotlib, hypothesis, pyttsx3, pygame, pandas
  - Create the `models/`, `logs/`, `reports/`, `captures/`, `assets/`, `src/`, `tests/` directories
  - Create a minimal `src/__init__.py` and `tests/__init__.py`
  - _Requirements: 1.1, 1.2_

- [~] 2. Phase 1 — Computer Vision Pipeline

  - [~] 2.1 Implement EAR and MAR computation (`src/ear_mar.py`)
    - Implement `compute_ear(landmarks, eye_indices) -> float` using the 6-point formula: `(|p2-p6| + |p3-p5|) / (2 * |p1-p4|)`
    - Implement `compute_mar(landmarks, mouth_indices) -> float` as vertical opening / horizontal width
    - Define the canonical MediaPipe landmark index lists for left eye, right eye, and outer mouth
    - _Requirements: 3.2, 3.3_

  - [~] 2.2 Write property tests for EAR and MAR (`tests/test_ear_mar.py`)
    - **Property 6: EAR formula invariant** — for any 6 2D landmark points, compute_ear returns ≥ 0 and equals the formula
    - **Property 7: MAR formula invariant** — for any mouth landmark points, compute_mar returns ≥ 0
    - Use `@given(st.lists(st.tuples(...)))` from Hypothesis
    - _Requirements: 3.2, 3.3_

  - [~] 2.3 Implement Head Pose Estimation (`src/head_pose.py`)
    - Implement `HeadPoseEstimator.__init__(frame_shape)` — build camera matrix from frame dimensions
    - Implement `HeadPoseEstimator.estimate(landmarks) -> tuple[float, float, float]` returning (pitch, yaw, roll) in degrees using `cv2.solvePnP` with the standard 6-point 3D face model
    - _Requirements: 3.4_

  - [~] 2.4 Implement Eye Classifier wrapper (`src/eye_classifier.py`)
    - Implement `EyeClassifier.__init__(model_path)` — load Keras model from path
    - Implement `EyeClassifier.predict(eye_image) -> tuple[float, float]` — resize to 224×224, normalize to [0,1], return `(sleepy_probability, model_confidence)` where confidence = `max(prob, 1-prob)`
    - Handle `FileNotFoundError` when model is missing with a descriptive message
    - _Requirements: 2.1, 3.5_

  - [~] 2.5 Implement Face Analyzer (`src/face_analyzer.py`)
    - Define `FrameSignal` dataclass with all fields: timestamp, ear, mar, pitch, yaw, roll, cnn_sleepy_prob, is_eye_closed, is_yawning, is_distracted, is_head_down, annotated_frame
    - Implement `FaceAnalyzer.__init__(eye_classifier, config)` — initialize MediaPipe FaceMesh
    - Implement `FaceAnalyzer.analyze_frame(frame) -> FrameSignal | None` — return None if no face detected; otherwise compute EAR/MAR/head pose/CNN, set boolean flags, draw landmark overlays on the frame
    - Make thresholds configurable via config dict (ear_closed_threshold, mar_yawn_threshold, yaw_distraction_threshold, pitch_head_down_threshold)
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.8, 3.9, 3.10, 3.11_

- [~] 3. Checkpoint — CV Pipeline
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 4. Phase 2 — Behavioral Engine

  - [~] 4.1 Implement Behavioral Memory (`src/driver_memory.py`)
    - Define `WindowStats`, `SessionTotals`, and `Baseline` dataclasses
    - Implement `BehaviorMemory.__init__()` — initialize three deque buffers (30s, 1min, 5min) and session counters
    - Implement `BehaviorMemory.update(signal: FrameSignal)` — append to all buffers, evict stale entries by comparing timestamps, detect blinks (EAR below-then-above threshold within 150–400ms), increment counters
    - Implement `BehaviorMemory.get_window_stats(window: str) -> WindowStats` — compute all aggregates (avg EAR, avg MAR, avg CNN, blink rate, yawn rate, closure duration, distraction duration, head-down duration) for the given window
    - Implement `BehaviorMemory.get_session_totals() -> SessionTotals`
    - Implement `BehaviorMemory.is_calibrating() -> bool` — True during first 2 minutes
    - Implement `BehaviorMemory.get_baseline() -> Baseline | None` — store mean EAR/MAR/blink rate from calibration window once calibration phase ends
    - Implement `BehaviorMemory.get_signal_history(signal: str) -> list[tuple[float, float]]` — return rolling 5-min history of (timestamp, value) for "ear", "mar", or "cnn"
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7_

  - [~] 4.2 Write property tests for Behavioral Memory (`tests/test_driver_memory.py`)
    - **Property 5: Window eviction** — for any stream of timestamped signals, all three buffers contain only signals within their time boundary
    - **Property 11: Session totals non-decreasing** — for any sequence of events, total counts never go down
    - _Requirements: 4.1, 4.2, 4.3_

  - [~] 4.3 Implement Fatigue Engine (`src/fatigue_engine.py`)
    - Define `FatigueResult` dataclass with all component scores plus fatigue_confidence, risk_level, risk_message
    - Implement `FatigueEngine.compute(stats_1min, stats_5min, baseline, previous_score) -> FatigueResult`
    - Implement all 6 component score normalizations as per the design formulas
    - Implement adaptive multiplier computation from baseline EAR
    - Implement recovery logic: if all component scores < 0.05 for the configurable recovery window, decay score by 0.02/sec
    - Implement risk level classification: Safe [0,0.30], Warning (0.30,0.60], High Risk (0.60,0.80], Critical (0.80,1.00]
    - _Requirements: 5.1–5.11, 6.1–6.5_

  - [~] 4.4 Write property tests for Fatigue Engine (`tests/test_fatigue_engine.py`)
    - **Property 1: Fatigue confidence always in [0,1]** — for any valid component score combination
    - **Property 2: Risk level consistent with fatigue score** — for any score, risk level matches the defined threshold bands exactly
    - **Property 3: Weight sum is 1.0** — static assertion on WEIGHTS dict
    - **Property 9: Recovery is monotonically decreasing** — for recovery-phase inputs, score never increases
    - _Requirements: 5.1, 6.1–6.4_

  - [ ] 4.5 Implement Fatigue Predictor (`src/fatigue_predictor.py`)
    - Define `PredictionResult` dataclass with predicted_score, slope, confidence (R²), warn_ahead
    - Implement `FatiguePredictor.__init__(strategy=None)` — default strategy uses linear regression; pluggable for future LSTM/XGBoost strategies by accepting an object implementing `.fit_predict(times, scores, horizon)`
    - Implement `FatiguePredictor.update(timestamp, score)` — append to 5min rolling history
    - Implement `FatiguePredictor.predict() -> PredictionResult | None` — return None if < 30s of history; otherwise fit `scipy.stats.linregress`, extrapolate 300 seconds ahead, clamp to [0,1], set warn_ahead = (predicted_score > 0.60)
    - _Requirements: 7.1–7.5_

  - [ ] 4.6 Write property tests for Fatigue Predictor (`tests/test_fatigue_predictor.py`)
    - **Property 8: Predicted score always clamped to [0,1]** — for any score history including extreme trends
    - Test edge case: < 30s history returns None
    - _Requirements: 7.2, 7.3_

  - [ ] 4.7 Implement Safety Score (`src/safety_score.py`)
    - Implement `SafetyScore.__init__()` — initialize score to 100
    - Implement `SafetyScore.apply_penalty(event_type: str)` — look up penalty in PENALTIES table, subtract, clamp to 0
    - Expose `SafetyScore.score` property
    - _Requirements: 8.1–8.4_

  - [ ] 4.8 Write property tests for Safety Score (`tests/test_safety_score.py`)
    - **Property 4: Safety score monotonically non-increasing and ≥ 0** — for any sequence of penalty events
    - _Requirements: 8.2, 8.3_

- [ ] 5. Checkpoint — Behavioral Engine
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Phase 3 — ML Training Pipeline

  - [ ] 6.1 Implement model training script (`src/train_model.py`)
    - Implement `build_model() -> keras.Model` — MobileNetV2 base (frozen) + GlobalAveragePooling2D + Dense(128, relu) + Dropout(0.3) + Dense(1, sigmoid)
    - Implement `get_data_generators()` — `ImageDataGenerator` with augmentation for train; rescale-only for val/test; load from `data/train`, `data/val`, `data/test`
    - Implement `train()` — Phase 1: freeze base, train 10 epochs lr=1e-3; Phase 2: unfreeze last 20 base layers, fine-tune 10 epochs lr=1e-5; save to `models/mobilenetv2_eye.keras`
    - Implement `evaluate()` — load test generator, print test accuracy and classification report
    - _Requirements: 2.1–2.7_

- [ ] 7. Phase 4 — Alert System, Logging, and Reporting

  - [ ] 7.0 Implement critical screenshot capture utility (inline in `alert_system.py`)
    - Implement `save_critical_screenshot(frame, session_id, timestamp, captures_dir="captures") -> str` — create `captures/` dir if needed, save BGR frame as PNG using `cv2.imwrite`, return file path
    - File naming: `captures/critical_{session_id}_{YYYY-MM-DD_HH-MM-SS}.png`
    - _Requirements: 14.1, 14.2, 14.3_

  - [ ] 7.1 Implement Alert Manager (`src/alert_system.py`)
    - Define `AlertEvent` dataclass
    - Implement `AlertManager.__init__(alert_wav_path, min_interval_sec=30.0, captures_dir="captures")` — initialize pygame mixer; load wav; create captures dir if needed
    - Implement `AlertManager.evaluate(result: FatigueResult, prediction: PredictionResult | None, frame: np.ndarray, session_id: str) -> list[AlertEvent]` — trigger visual alert at Warning+, audio+voice at Critical, predictive alert when prediction.warn_ahead is True; enforce min_interval per alert type; on Critical transition, call `save_critical_screenshot(frame, session_id, timestamp)` and include the screenshot path in the AlertEvent
    - Run voice (pyttsx3) in a daemon thread to avoid blocking
    - Implement `AlertManager.clear()` — reset active alert state when risk returns to Safe
    - _Requirements: 9.1–9.6, 14.1–14.3_

  - [ ] 7.2 Implement Data Logger (`src/data_logger.py`)
    - Implement `DataLogger.__init__(csv_path, db_path)` — open CSV in append mode; open SQLite connection; create sessions table if not exists
    - Implement `DataLogger.start_session() -> str` — generate UUID4 session_id, write header if CSV is empty
    - Implement `DataLogger.log_event(event: LogEvent)` — write CSV row and call flush()
    - Implement `DataLogger.end_session(summary: SessionSummary)` — insert row into sessions SQLite table
    - Implement `DataLogger.close()` — close file handles and SQLite connection
    - Wrap all writes in try/except; log errors to stderr without crashing
    - _Requirements: 10.1–10.5_

  - [ ] 7.3 Write property tests for Data Logger (`tests/test_data_logger.py`)
    - **Property 10: CSV round-trip** — for any LogEvent, write then read back and assert field equality (within float tolerance)
    - Test edge case: write error is caught and does not raise
    - _Requirements: 10.1, 10.5_

  - [ ] 7.4 Implement Report Generator (`src/report_generator.py`)
    - Implement `ReportGenerator.__init__(reports_dir)` — create reports dir if not exists
    - Implement `ReportGenerator.generate(summary, fatigue_history, event_log, critical_screenshots) -> str`
      - Build a Matplotlib fatigue score time-series chart; save to BytesIO
      - Use ReportLab `SimpleDocTemplate` to build a PDF with: title, session metadata table, risk level distribution, peak fatigue score, event count table, the embedded chart image, and a table of critical event screenshots with timestamps
      - Save to `reports/session_{session_id}.pdf`; return the path
    - _Requirements: 11.1–11.5, 14.4, 14.5_

- [ ] 8. Checkpoint — Alert, Logging, Reporting
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 9. Phase 5 — Streamlit Dashboard (`app.py`)

  - [ ] 9.1 Set up session state and control sidebar
    - Initialize `st.session_state` keys: is_running, face_analyzer, behavior_memory, fatigue_engine, fatigue_predictor, safety_score, alert_manager, data_logger, current_signal, current_result, event_log, fatigue_history
    - Add sidebar "Start Session" button — instantiate all components, open `cv2.VideoCapture(0)`, set is_running=True; show error and abort if webcam unavailable
    - Add sidebar "Stop Session" button — stop capture, call data_logger.end_session(), call report_generator.generate(), set is_running=False
    - _Requirements: 12.10, 13.1, 13.2, 13.4, 13.5_

  - [ ] 9.2 Implement live camera feed section (Section 1)
    - In the main loop, read a frame from VideoCapture, call face_analyzer.analyze_frame(), store result in session state
    - Display annotated_frame (BGR→RGB) via `st.image()` in a placeholder container
    - Overlay EAR/MAR values and risk level label on the frame before display
    - Show "Calibrating..." banner when behavior_memory.is_calibrating() is True
    - _Requirements: 12.1, 13.3_

  - [ ] 9.3 Implement live metrics section (Section 2)
    - Display `st.metric()` tiles in a row: EAR, MAR, Pitch, Yaw, Roll, CNN Sleepy%, CNN Confidence%, Fatigue%, Risk Level
    - Color-code the risk level indicator: yellow (Warning), orange (High Risk), red (Critical) via `st.markdown` with HTML
    - Show predicted fatigue score (5 min ahead) below metrics when available
    - Display current Driver Safety Score prominently
    - _Requirements: 12.2, 12.6, 12.7, 12.8_

  - [ ] 9.4 Implement behavior statistics section (Section 3)
    - Display session total counters: Blinks, Yawns, Eye Closures, Distractions, Alerts as metric tiles
    - Update from `behavior_memory.get_session_totals()` on every frame cycle
    - _Requirements: 12.3_

  - [ ] 9.5 Implement trend graphs section (Section 4)
    - Maintain rolling deques for fatigue score, yawns/min, blink rate, distraction frequency
    - Render four `st.line_chart()` plots in a 2×2 grid
    - _Requirements: 12.4_

  - [ ] 9.6 Implement event timeline section (Section 5)
    - Maintain `st.session_state.event_log` as a list of dicts
    - Append every AlertEvent and significant FrameSignal event as a new row
    - Display as a `st.dataframe()` with columns: Time, Event, Severity, Fatigue Score
    - Auto-scroll to show latest events
    - _Requirements: 12.5_

  - [ ] 9.7 Wire the main processing loop
    - After analyzing each frame: call behavior_memory.update(), compute fatigue via fatigue_engine, update fatigue_predictor, apply safety_score penalties for new events, call alert_manager.evaluate(result, prediction, frame, session_id), call data_logger.log_event(), trigger dashboard refresh via `st.rerun()` or `time.sleep(0.05)` loop
    - Ensure the loop exits cleanly when is_running becomes False
    - _Requirements: 12.9, 13.1, 13.2_

- [ ] 10. Checkpoint — Full Pipeline Integration
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 11. Phase 6 — Documentation (`README.md`)
  - Write `README.md` with sections: Project Overview, Architecture Diagram, Installation, Usage (train model, run dashboard), Configuration (threshold table), File Structure, and a brief description of each module

- [ ] 12. Phase 7 — Final Verification

  - [ ] 12.1 Run the full test suite
    - Run `pytest tests/ -v` and confirm all property tests and unit tests pass
    - Fix any remaining failures

  - [ ] 12.2 Run property tests with extended iterations
    - Run `pytest tests/ -v --hypothesis-seed=0` with `@settings(max_examples=500)` on all property tests
    - Confirm no counterexamples found

  - [ ] 12.3 Verify model training pipeline
    - Run `python src/train_model.py` on a small subset (10% of data) to confirm the training script executes end-to-end without errors
    - Confirm `models/mobilenetv2_eye.keras` is created

  - [ ] 13. Final Checkpoint
    - Ensure all tests pass and the Streamlit app starts without errors (`streamlit run app.py`), ask the user if questions arise.

---

## Notes

- All tests are required — property tests and unit tests are part of each phase
- Property tests use Hypothesis with `@settings(max_examples=100)` minimum
- Each property test references its design document property number
- Checkpoints ensure incremental validation at each phase boundary
- Training (`train_model.py`) is a standalone script; the runtime loads the saved model only
