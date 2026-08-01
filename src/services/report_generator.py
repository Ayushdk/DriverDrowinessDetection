from __future__ import annotations

from collections import Counter
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet

from src.services.data_logger import LogEvent, SessionSummary


class ReportGenerator:
    def __init__(self, reports_dir: str = "reports"):
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        summary: SessionSummary,
        fatigue_history: list[tuple[float, float]],
        event_log: list[LogEvent],
        critical_screenshots: list[str],
    ) -> str:
        path = self.reports_dir / f"session_{summary.session_id}.pdf"
        styles = getSampleStyleSheet()
        story = [Paragraph("Driver Monitoring Session Report", styles["Title"]), Spacer(1, 12)]
        metadata = [
            ["Session ID", summary.session_id],
            ["Duration (sec)", f"{summary.duration_seconds:.1f}"],
            ["Final Safety Score", str(summary.min_safety_score)],
            ["Final Risk Level", summary.final_risk_level],
            ["Peak Fatigue Score", f"{summary.max_fatigue_score:.2f}"],
        ]
        story.append(_table(metadata))
        story.append(Spacer(1, 12))
        counts = Counter(event.event_type for event in event_log)
        story.append(Paragraph("Event Counts", styles["Heading2"]))
        story.append(_table([["Event", "Count"], *[[k, str(v)] for k, v in sorted(counts.items())]]))
        story.append(Spacer(1, 12))
        if fatigue_history:
            story.append(Paragraph("Fatigue Trend", styles["Heading2"]))
            story.append(Image(_chart(fatigue_history), width=450, height=220))
            story.append(Spacer(1, 12))
        story.append(Paragraph("Critical Screenshots", styles["Heading2"]))
        rows = [["Screenshot Path"], *[[item] for item in critical_screenshots]]
        story.append(_table(rows if len(rows) > 1 else [["Screenshot Path"], ["None"]]))
        SimpleDocTemplate(str(path), pagesize=letter).build(story)
        return str(path)


def _chart(history: list[tuple[float, float]]) -> BytesIO:
    base = history[0][0]
    xs = [(t - base) / 60.0 for t, _ in history]
    ys = [score for _, score in history]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(xs, ys, color="#2563eb", linewidth=2)
    ax.set_xlabel("Minutes")
    ax.set_ylabel("Fatigue")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    buf = BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    buf.seek(0)
    return buf


def _table(rows: list[list[str]]) -> Table:
    table = Table(rows, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table
