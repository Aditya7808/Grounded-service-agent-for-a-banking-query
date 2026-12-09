"""Structured observability trace logging (traces, tokens, latency, errors)."""

from __future__ import annotations

from pathlib import Path

from app.config import TRACES_FILE
from app.schemas import TraceRecord


def log_trace(trace: TraceRecord, traces_path: Path = TRACES_FILE) -> None:
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    with traces_path.open("a", encoding="utf-8") as f:
        f.write(trace.model_dump_json() + "\n")
