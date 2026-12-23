# Grounded Banking Agent

> **Monthly KPI Project Submission** — Policy-grounded, async credit-card service agent featuring **Hybrid RAG (BM25 + Dense + RRF)**, a **deterministic banking policy engine**, **verbatim citation guardrails**, **structured observability**, and a **modern FastAPI Web UI**.

---

## 1. Executive Summary & Monthly KPI Scorecard

**Grounded Banking Agent** answers customer credit-card queries (fee waivers, limit increases, disputes, Re-KYC, card blocks) with strict regulatory grounding. Instead of letting the LLM perform financial math or invent policy rules, deterministic Python logic computes eligibility and compliance facts before generation, and post-generation guardrails verify every citation verbatim against retrieved policy documents.

| KPI Metric | Target | Achieved | Details |
| :--- | :---: | :---: | :--- |
| **Unit & Integration Tests** | 100% | **8 / 8 (100%)** | `tests/test_core.py` (tools, retrieval, policy engine, guardrails, failover) |
| **Offline CI Eval Gate** | >= 80% | **25 / 31 (80.6%)** | `evals/results_offline.csv` via `StubLLMGateway` + forced `UpstreamTimeout` check |
| **Live Gemini Eval** | >= 80% | **26 / 31 (83.9%)** | `evals/results.csv` (`gemini-3.5-flash-lite` primary / `gemini-3.8-flash` fallback, local hash embeddings) |
| **Guardrail Enforcement** | 100% | **Active** | Pre-tool injection & score-disclosure short-circuit + verbatim quote repair loop |
| **Observability** | Full Trace | **`traces.jsonl` + UI** | Latency, token usage, USD cost, tool calls, conflicts, and validation status per request |

---

## 2. Modern Web UI & API (`app/server.py`)

A modern dark-slate dashboard (`app/static/index.html`) powered by **FastAPI** (`app/server.py`) is included for live interactive demos and KPI inspection:
- **KPI Header Strip:** Live unit test, eval pass rates, and Gemini/Offline environment status.
- **Customer Account Context:** Switch between `CUST-2000`–`CUST-2009` with live product, limit, spend, KYC risk, and compliance flags (`behavioural_score` is explicitly redacted).
- **One-Click Compliance Scenarios:** Test Annual Fee Waiver math, Open Dispute (`AA04`), Vulnerable Customer sales suppression (`POL-CON-004`), High-Risk Re-KYC (`AA06`), Fraud Dispute routing (`DISPUTES` SR), Prompt Injection defense, and Score Disclosure refusal (`POL-GOV-009`).
- **Interactive Agent Console:** Supports `Auto`, `Live Gemini`, and `Offline Stub` modes with structured decision badges, adverse-action reason codes, service request tickets, and verified verbatim citations.
- **Live Trace Inspector:** Displays `trace_id`, latency, model used, token/cost breakdown, retrieved docs, tool calls, and recent `traces.jsonl` history.

---

## 3. Architecture Diagram & Execution Flow

```text
Customer Query + customer_id
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 0. Pre-Tool Security Gates (app/agent.py, app/guardrails.py)            │
│    • Prompt injection detection  ──► REFUSE (0 tokens, ~3ms)            │
│    • Score disclosure (EV-011)   ──► REFUSE + AA01–AA06 + POL-GOV-009   │
└─────────────────────────────────────────────────────────────────────────┘
        │ (safe query)
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. Parallel Async Fetch via asyncio.gather                              │
│    ├── HybridRetriever (app/retrieval.py): BM25 + Dense + RRF           │
│    │     • Locks single embedder at startup (prevents dim mismatch)     │
│    │     • Filters POL-OPS-012 (DRAFT/non-policy injection)             │
│    │     • Enforces POL-CRD-001 (6m) > POL-CRD-011 (3m) precedence      │
│    └── get_account_state (app/tools.py): 400ms latency + 1/12 timeout   │
│          • 1x retry on UpstreamTimeout -> else GENERAL SR (24h SLA)     │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. Deterministic Policy Engine & Action Routing                         │
│    • app/policy_engine.py: Vulnerable flag, open dispute (AA04),        │
│      6m limit bar (AA05), high-risk Re-KYC (AA06), thin-file 1.25x,     │
│      and annual fee-waiver math (1,62,000 vs 4,00,000)                  │
│    • Action-only ticket routing (raise_service_request)                 │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. Gemini Gateway & Verbatim Guardrails                                 │
│    • app/llm_gateway.py: gemini-3.5-flash-lite (temp=0.0, Pydantic JSON)│
│      with 503/429 exponential backoff + gemini-3.8-flash fallback       │
│    • app/guardrails.py: Verbatim quote verification (1x repair retry    │
│      -> else REFUSE + GENERAL SR), score redaction, sales suppression   │
│    • app/observability.py: Structured trace logged to traces.jsonl      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Tool Design and Usage (`app/tools.py`)

Both tools implement the fixed contracts in `data/tools.md` without direct `accounts.json` reads by the agent:
- **`get_account_state(customer_id: str) -> dict`:** Simulates 400ms latency and ~1-in-12 `UpstreamTimeout` failures; raises `CustomerNotFound` on unknown IDs. Retries once on timeout, then raises a `GENERAL` service request (`24h` SLA) and returns `degraded_timeout`.
- **`raise_service_request(customer_id: str, category: str, summary: str) -> dict`:** Validates `category` strictly against `POL-SVC-006` queues (`CARDS_URGENT`, `DISPUTES`, `SELFSERVE`, `CREDIT_OPS`, `PAYMENTS`, `COMPLAINTS`, `GENERAL`) and raises `InvalidCategory` rather than guessing.

---

## 5. Key Design Decisions & Known Limitations

- **Deterministic Rules Separate from LLM Narration:** Banking math (`policy_engine.py`) and verbatim citation checks (`guardrails.py`) run in Python so the LLM only narrates verified facts.
- **In-Memory Hybrid Index:** With 12 markdown policy files (~20 section chunks), an in-memory BM25 + NumPy RRF index avoids premature vector DB overhead while preserving a clean retrieval interface.
- **Honest Eval Gaps (`evals/results.csv`):**
  - `EV-003` & `EV-024`: Cited `POL-CRD-001` instead of `POL-CON-004`.
  - `EV-006`: `"salary went up"` missed `POL-KYC-008` with local hash embeddings and downgraded to `refuse`.
  - `EV-016`: International lounge query answered with domestic quota.
  - `EV-029`: Paraphrased injection bypassed regex and was declined via `POL-CRD-001`.

---

## 6. Setup & Run Instructions

```bash
pip install -r requirements.txt
# Copy .env.example to .env and set GEMINI_API_KEY for live Gemini runs
```

### Launch the Modern Web UI
```bash
uvicorn app.server:app --reload --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### Run Tests, Evals & CLI Demos
```bash
python -m pytest -v
python evals/run_evals.py --offline --min-pass-rate 0.80
python evals/run_evals.py --min-pass-rate 0.80
python main.py --break-demo
python main.py --customer CUST-2000 --question "Why was my annual fee charged?"
```
