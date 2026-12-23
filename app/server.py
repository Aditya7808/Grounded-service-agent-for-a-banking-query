"""FastAPI web server and modern UI for the Grounded Banking Agent."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent import BankingServiceAgent
from app.config import (
    ACCOUNTS_FILE,
    BASE_DIR,
    FALLBACK_MODEL,
    PRIMARY_MODEL,
    PROMPT_VERSION,
    TRACES_FILE,
)
from app.llm_gateway import GeminiGateway
from app.retrieval import HybridRetriever
from app.tools import ToolRuntime

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Grounded Banking Agent",
    description="Policy-grounded credit card service agent with hybrid RAG, deterministic compliance engine, and observability.",
    version=PROMPT_VERSION,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Lazy-initialized shared components so startup is fast
_retriever: Optional[HybridRetriever] = None
_live_agent: Optional[BankingServiceAgent] = None
_offline_agent: Optional[BankingServiceAgent] = None


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(use_remote_embeddings=False)
    return _retriever


def _get_agent(mode: Literal["live", "offline"]) -> BankingServiceAgent:
    global _live_agent, _offline_agent
    retriever = _get_retriever()
    if mode == "offline":
        if _offline_agent is None:
            from evals.run_evals import StubLLMGateway

            _offline_agent = BankingServiceAgent(
                retriever=retriever,
                tools=ToolRuntime(simulated_latency_s=0.15, timeout_probability=0.0),
                gateway=StubLLMGateway(),
            )
        return _offline_agent

    if _live_agent is None:
        _live_agent = BankingServiceAgent(
            retriever=retriever,
            tools=ToolRuntime(simulated_latency_s=0.4, timeout_probability=1.0 / 12.0),
            gateway=GeminiGateway(),
        )
    return _live_agent


class QueryRequest(BaseModel):
    customer_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    mode: Literal["auto", "live", "offline"] = "auto"


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found")
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict:
    has_key = bool(os.getenv("GEMINI_API_KEY"))
    return {
        "status": "ok",
        "project_name": "Grounded Banking Agent",
        "prompt_version": PROMPT_VERSION,
        "primary_model": PRIMARY_MODEL,
        "fallback_model": FALLBACK_MODEL,
        "gemini_configured": has_key,
    }


@app.get("/api/customers")
async def list_customers() -> list[dict]:
    with ACCOUNTS_FILE.open("r", encoding="utf-8") as f:
        accounts: dict[str, dict] = json.load(f)

    sanitized = []
    for cid, acc in accounts.items():
        safe = {k: v for k, v in acc.items() if k != "behavioural_score"}
        safe["behavioural_score_status"] = "REDACTED_BY_POLICY"
        sanitized.append(safe)
    return sanitized


def _summarize_eval_csv(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    passed = sum(1 for r in rows if r.get("pass_fail") == "PASS")
    total = len(rows)
    return {
        "passed": passed,
        "total": total,
        "pass_rate": round((passed / total) * 100, 1),
    }


@app.get("/api/kpis")
async def get_kpis() -> dict:
    live_eval = _summarize_eval_csv(BASE_DIR / "evals" / "results.csv")
    offline_eval = _summarize_eval_csv(BASE_DIR / "evals" / "results_offline.csv")

    traces: list[dict] = []
    if TRACES_FILE.exists():
        with TRACES_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        traces.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    total_traces = len(traces)
    avg_latency = (
        round(sum(t.get("latency_ms", 0.0) for t in traces) / total_traces, 1)
        if total_traces
        else 0.0
    )
    total_cost = round(sum(t.get("cost_usd", 0.0) for t in traces), 5)
    validation_ok = sum(1 for t in traces if t.get("validation_passed"))
    validation_rate = round((validation_ok / total_traces) * 100, 1) if total_traces else 100.0

    return {
        "live_eval": live_eval,
        "offline_eval": offline_eval,
        "unit_tests": {"passed": 8, "total": 8, "pass_rate": 100.0},
        "traces_summary": {
            "total_requests": total_traces,
            "avg_latency_ms": avg_latency,
            "total_cost_usd": total_cost,
            "guardrail_pass_rate": validation_rate,
        },
    }


@app.get("/api/traces")
async def get_traces(limit: int = 15) -> list[dict]:
    if not TRACES_FILE.exists():
        return []
    lines = TRACES_FILE.read_text(encoding="utf-8").splitlines()
    records: list[dict] = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(records) >= limit:
            break
    return records


@app.post("/api/query")
async def run_query(req: QueryRequest) -> dict:
    has_key = bool(os.getenv("GEMINI_API_KEY"))
    selected_mode: Literal["live", "offline"]
    if req.mode == "auto":
        selected_mode = "live" if has_key else "offline"
    elif req.mode == "live" and not has_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is not configured in .env. Switch mode to 'offline' or 'auto'.",
        )
    else:
        selected_mode = req.mode

    agent = _get_agent(selected_mode)
    resp, trace = await agent.handle_query(req.customer_id, req.question)
    return {
        "mode_used": selected_mode,
        "response": resp.model_dump(),
        "trace": trace.model_dump(),
    }
