from __future__ import annotations

import csv
import os
import sqlite3
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path


DEFAULT_FLUSH_INTERVAL_SEC = 5.0
DEFAULT_MAX_BUFFER_SIZE = 10


@dataclass
class LogEvent:
    """Single alert/event row written to the CSV event log."""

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
    screenshot_path: str = ""


@dataclass
class SessionSummary:
    """Session-level aggregate stored in SQLite and used for PDF reports."""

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


class DataLogger:
    """Buffered CSV event logger plus SQLite session-summary writer."""

    EVENT_COLUMNS = [
        "timestamp",
        "session_id",
        "event_type",
        "severity",
        "fatigue_score",
        "safety_score",
        "ear",
        "mar",
        "pitch",
        "yaw",
        "roll",
        "cnn_probability",
        "screenshot_path",
    ]

    def __init__(self, csv_path: str = "logs/events.csv", db_path: str = "logs/sessions.db"):
        self.csv_path = Path(csv_path)
        self.db_path = Path(db_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        self.csv_file = self.csv_path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.csv_file, fieldnames=self.EVENT_COLUMNS)
        if needs_header:
            self.writer.writeheader()
            self.csv_file.flush()
        self._create_tables()
        self.session_id = ""
        self.start_time = 0.0
        self._buffer: list[LogEvent] = []
        self.flush_interval_sec = DEFAULT_FLUSH_INTERVAL_SEC
        self.max_buffer_size = DEFAULT_MAX_BUFFER_SIZE
        self._last_flush = time.time()

    def start_session(self) -> str:
        """Create a new session identifier and record its start time."""
        self.session_id = str(uuid.uuid4())
        self.start_time = time.time()
        return self.session_id

    def log_event(self, event: LogEvent) -> None:
        """Buffer an event and flush when the configured policy says to persist it."""
        self._buffer.append(event)
        if len(self._buffer) >= self.max_buffer_size or time.time() - self._last_flush >= self.flush_interval_sec:
            self.flush()

    def flush(self) -> None:
        """Write buffered CSV events to disk."""
        if not self._buffer:
            return
        try:
            for event in self._buffer:
                row = asdict(event)
                self.writer.writerow({key: row.get(key, "") for key in self.EVENT_COLUMNS})
            self.csv_file.flush()
            os.fsync(self.csv_file.fileno())
            self._buffer.clear()
            self._last_flush = time.time()
        except Exception as exc:
            print(f"DataLogger CSV write error: {exc}", file=sys.stderr)

    def end_session(self, summary: SessionSummary) -> None:
        """Persist the session summary after flushing pending event rows."""
        self.flush()
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO sessions (
                        session_id, start_time, end_time, duration_seconds, max_fatigue_score,
                        min_safety_score, total_alerts, total_yawns, total_blinks,
                        total_distractions, final_risk_level
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        summary.session_id,
                        summary.start_time,
                        summary.end_time,
                        summary.duration_seconds,
                        summary.max_fatigue_score,
                        summary.min_safety_score,
                        summary.total_alerts,
                        summary.total_yawns,
                        summary.total_blinks,
                        summary.total_distractions,
                        summary.final_risk_level,
                    ),
                )
        except Exception as exc:
            print(f"DataLogger SQLite write error: {exc}", file=sys.stderr)

    def close(self) -> None:
        """Flush and close the CSV handle."""
        try:
            self.flush()
            self.csv_file.close()
        except Exception as exc:
            print(f"DataLogger close error: {exc}", file=sys.stderr)

    def _create_tables(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    start_time REAL,
                    end_time REAL,
                    duration_seconds REAL,
                    max_fatigue_score REAL,
                    min_safety_score INTEGER,
                    total_alerts INTEGER,
                    total_yawns INTEGER,
                    total_blinks INTEGER,
                    total_distractions INTEGER,
                    final_risk_level TEXT
                )
                """
            )
