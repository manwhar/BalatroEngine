"""Structured CSV / JSONL / Markdown metrics logging for BC, Critic Warmup, and RL."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any


def _fmt_csv(v: Any) -> Any:
    if isinstance(v, float):
        return "nan" if (math.isnan(v) or math.isinf(v)) else f"{v:.6g}"
    return v


class MetricsLogger:
    """Writes structured `metrics.csv`, `events.jsonl`, and rolling `summary.md` to a metrics dir."""

    def __init__(self, metrics_dir: str | Path, *, resume: bool = False, resume_step: int | None = None) -> None:
        self.dir = Path(metrics_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.dir / "metrics.csv"
        self.jsonl_path = self.dir / "events.jsonl"
        self.summary_path = self.dir / "summary.md"

        self.cols: list[str] | None = None
        self.rows: list[dict[str, Any]] = []

        if resume and self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            with self.csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = list(csv.DictReader(f))
            if reader:
                self.cols = list(reader[0].keys())
                for r in reader:
                    parsed: dict[str, Any] = {}
                    for k, val in r.items():
                        try:
                            parsed[k] = float(val)
                        except (TypeError, ValueError):
                            parsed[k] = val
                    step_val = parsed.get("step", parsed.get("epoch", parsed.get("update", 0)))
                    if resume_step is not None and float(step_val) > float(resume_step):
                        continue
                    self.rows.append(parsed)
                if resume_step is not None:
                    self._rewrite_csv()
                return

        # Start fresh CSV/JSONL if not resuming
        self.jsonl_path.write_text("", encoding="utf-8")

    def _rewrite_csv(self) -> None:
        if not self.cols:
            return
        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.cols)
            for row in self.rows:
                writer.writerow([_fmt_csv(row.get(c, float("nan"))) for c in self.cols])

    def log(self, row: dict[str, Any]) -> None:
        """Appends a metric row to memory, `metrics.csv`, and `events.jsonl`."""
        self.rows.append(dict(row))
        if self.cols is None:
            self.cols = list(row.keys())
            with self.csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(self.cols)
                writer.writerow([_fmt_csv(row.get(c, float("nan"))) for c in self.cols])
        else:
            new_keys = [k for k in row.keys() if k not in self.cols]
            if new_keys:
                self.cols.extend(new_keys)
                self._rewrite_csv()
            else:
                with self.csv_path.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([_fmt_csv(row.get(c, float("nan"))) for c in self.cols])

        with self.jsonl_path.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(row, default=str) + "\n")

    def write_summary(
        self,
        title: str,
        highlights: dict[str, Any],
        extra_sections: list[tuple[str, list[str]]] | None = None,
    ) -> None:
        """Writes an up-to-date Markdown summary of key run metrics."""
        lines = [f"# {title}", "", "## Key Metrics", ""]
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        for k, v in highlights.items():
            if isinstance(v, float):
                lines.append(f"| {k} | {v:.4f} |")
            else:
                lines.append(f"| {k} | {v} |")
        if extra_sections:
            for sec_title, sec_lines in extra_sections:
                lines.extend(["", f"## {sec_title}", "", *sec_lines])
        self.summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
