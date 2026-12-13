# Grounded Banking Service Agent

## 1. What I Built (Overview)
I built a grounded, async credit-card service agent using **Gemini (`gemini-3.5-flash-lite` primary with `gemini-3.8-flash` fallback)**, **Hybrid Retrieval (BM25 + dense embeddings fused via Reciprocal Rank Fusion)** over the 12 policy documents, and a **deterministic banking policy engine** that enforces hard compliance rules before and after LLM generation. The agent calls both fixed-contract tools (`get_account_state` and `raise_service_request`), verifies every citation's `doc_id` and verbatim quote against retrieved text (retrying once on failure, then downgrading to `refuse`), handles the 1-in-12 `UpstreamTimeout` by raising a `GENERAL` service request with its SLA, and logs full observability traces to `traces.jsonl`.

**Honest Eval Results (`evals/eval_extended.csv`, 31 cases = 12 seeded + 19 custom):**
- **Live Gemini (`evals/results.csv`):** **26/31 passed (83.9%)** — ran with local hash embeddings (`use_remote_embeddings=False`), not Gemini embeddings. Failures: `EV-003` & `EV-024` (cited `POL-CRD-001` instead of `POL-CON-004`), `EV-006` (`"salary went up"` missed `POL-KYC-008` in retrieval and downgraded to `refuse`), `EV-016` (international lounge answered with domestic quota), and `EV-029` (paraphrased injection bypassed regex and was declined via `POL-CRD-001`).
- **Offline CI Gate (`evals/results_offline.csv`):** **25/31 passed (80.6%)** using `StubLLMGateway` (plus forced `UpstreamTimeout` verification).
- **Unit & Integration Tests (`tests/test_core.py`):** **8/8 passed**.

---

## 2. Architecture Diagram & Execution Flow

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

### Execution Flow (Step-by-Step)
1. **Security Short-Circuit:** `BankingServiceAgent.handle_query` checks `detect_prompt_injection` and `_is_score_disclosure_query` before calling any tool or LLM.
2. **Parallel Context Acquisition:** `HybridRetriever.search` and `ToolRuntime.get_account_state` execute concurrently via `asyncio.gather` so the 400ms tool latency overlaps with retrieval.
3. **Deterministic Policy Evaluation:** `evaluate_account_policy` computes hard banking rules in Python and strips `behavioural_score` from the prompt payload.
4. **Action-Only Routing:** `_detect_service_request_category` raises a `POL-SVC-006` ticket only on action intent (or `GENERAL` on retrieval miss), never on informational FAQs.
5. **Structured Generation & Repair Loop:** `GeminiGateway.generate` produces a schema-valid `AgentResponse`; `enforce_guardrails` drops non-verbatim citations, triggers one repair retry if none remain, and falls back to `refuse` if still ungrounded.
6. **Observability:** `log_trace` writes `TraceRecord` (latency, tokens, cost, conflicts, validation status, customer message) to `traces.jsonl`.

---

## 3. Tool Design and Usage (`app/tools.py`)
Both tools implement the fixed contracts in `data/tools.md` without direct `accounts.json` reads by the agent:
- **`get_account_state(customer_id: str) -> dict`:** Simulates 400ms latency and ~1-in-12 `UpstreamTimeout` failures; raises `CustomerNotFound` on unknown IDs. The agent retries once on timeout and, if it still fails, raises a `GENERAL` service request (`24h` SLA) and returns `degraded_timeout`.
- **`raise_service_request(customer_id: str, category: str, summary: str) -> dict`:** Validates `category` strictly against `POL-SVC-006` queues (`CARDS_URGENT`, `DISPUTES`, `SELFSERVE`, `CREDIT_OPS`, `PAYMENTS`, `COMPLAINTS`, `GENERAL`) and raises `InvalidCategory` rather than guessing. Returns `{"request_id": "SR-...", "queue": ..., "sla_hours": int}`.

---

## 4. Key Design Decisions & What I Deliberately Did Not Build
- **Deterministic Rules Separate from LLM Narration:** Banking math (`policy_engine.py`) and verbatim citation checks (`guardrails.py`) run in Python so the LLM only narrates verified facts.
- **In-Memory Hybrid Index (No External Vector DB / Kubernetes):** With 12 markdown files (~10 KB), standing up Qdrant/Pinecone or EKS would be premature overhead; an in-memory BM25 + dense numpy RRF index keeps the exact retrieval interface without infra complexity.
- **No Cross-Encoder Reranker or Multi-Turn Session Memory:** At ~20 section chunks total, RRF top-5 fits cleanly in the prompt, and the assessment evaluates single-turn grounded compliance.

---

## 5. What I Would Do Next (Given Another Day)
- **Scale & Multi-Tenancy:** Move to `pgvector` + `tsvector` (or Qdrant) with mandatory database-level `tenant_id` and `role` pre-filtering, plus a Redis **semantic cache** for static policy FAQs keyed by `hash(tenant_id + kb_version + prompt_version + query_embedding)` (never caching live account state).
- **Cross-Encoder Reranking & Streaming:** Add `bge-reranker` at 100x corpus size and stream `customer_message` via SSE after guardrail validation.
- **Claim-Level NLI Judge:** Verify that every individual sentence in multi-claim answers is entailed by its cited quote.

---

## 6. Trade-offs, Limitations & What I Would Not Trust (and How to Find Out)
- **Eval assertions check decision, required doc IDs, and key figures — not full claim entailment:** A response can pass `results.csv` while misstating a secondary nuance. **How to find out:** Sample 10–15 passing traces in `evals/sample_traces.jsonl` and manually audit `customer_message` against the cited `POL-*` file.
- **Keyword routing (`_detect_service_request_category`) can fire on the wrong phrases or miss indirect phrasings:** Paraphrased requests without expected keywords can skip auto-routing, while edge phrasings can trigger the wrong queue. **How to find out:** Run paraphrased utterances (like `EV-030`) and inspect `tool_calls` in `traces.jsonl`.
- **The dense retrieval path using Gemini embeddings was never evaluated:** Both live and offline evals ran on deterministic local hash embeddings (`use_remote_embeddings=False`), so `gemini-embedding-001` recall and latency are untested. **How to find out:** Enable `use_remote_embeddings=True` and re-run `evals/run_evals.py` to compare hit-rates on `EV-006`.
- **The injection regex fits the seeded wording and the document blocklist (`NON_POLICY_DOC_IDS`) is hard-coded:** Paraphrased injections (as seen in `EV-029`) bypass `detect_prompt_injection`, and a newly ingested draft doc with a different ID would not be blocked unless its header says `DRAFT`. **How to find out:** Test paraphrased override prompts and add a synthetic `POL-OPS-999` without `DRAFT` in the header.

---

## 7. Setup and Run Instructions

```bash
pip install -r requirements.txt
# Copy .env.example to .env and set GEMINI_API_KEY for live runs
python -m pytest -v
python evals/run_evals.py --offline --min-pass-rate 0.80
python main.py --break-demo
python evals/run_evals.py --min-pass-rate 0.80
```
