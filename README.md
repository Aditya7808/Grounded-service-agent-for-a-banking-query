# Grounded Banking Service Agent

## 1. What I Built
I built a grounded, async credit-card service agent using **Gemini (`gemini-3.5-flash-lite` primary with `gemini-3.8-flash` fallback)**, **Hybrid Retrieval (BM25 + dense embeddings fused via Reciprocal Rank Fusion)** over the 12 policy documents, and a **deterministic banking policy engine** that enforces hard compliance rules (vulnerable customer suppression, open-dispute blocks, 6-month limit bar precedence, Re-KYC overdue handling, thin-file 1.25x caps, and fee-waiver math) before and after LLM generation. The agent calls both fixed-contract tools (`get_account_state` and `raise_service_request`), outputs schema-validated Pydantic JSON with enforced `POL-*` citations, blocks prompt injection from `POL-OPS-012`, handles the deliberate 1-in-12 `UpstreamTimeout` with a bounded retry and a `degraded_timeout` customer response, and logs full observability traces (`trace_id`, `prompt_version`, `model_used`, `fallback_triggered`, `latency_ms`, `tokens`, `cost_usd`, `errors`) to `traces.jsonl`.

## 2. What I Deliberately Did Not Build, and Why
- **External Vector Database / Kubernetes Cluster:** With 12 markdown policy files, standing up Qdrant/Pinecone or EKS would be premature overhead; an in-memory BM25 + dense numpy RRF index is fast, inspectable, and zero-ops while preserving the exact retrieval interface.
- **Cross-Encoder Reranker:** At ~15–20 section chunks total, RRF top-5 already fits cleanly into the context window without losing recall.
- **Full Multi-Turn Conversational Memory & Auth:** The assessment evaluates single-turn grounded compliance and tool contracts; adding session storage or OAuth would dilute focus inside the 6-hour time-box.

## 3. What I Would Do Next (Given Another Day)
- **Scale & Multi-Tenancy:** Move to `pgvector` + `tsvector` (or Qdrant) with mandatory database-level `tenant_id` and `role` pre-filtering, plus a Redis **semantic cache** for static policy FAQs keyed by `hash(tenant_id + kb_version + prompt_version + query_embedding)` (never caching live account state).
- **Cross-Encoder Reranking & Parent-Child Chunking:** Add `bge-reranker` when the corpus grows 100x, and enable **SSE token streaming** after citation/guardrail checks.
- **Automated LLM-as-Judge Groundedness:** Add claim-level NLI/faithfulness verification in `evals/run_evals.py` to catch subtle numeric paraphrases.

## 4. What I Would Not Trust About My Own Submission (and How to Find Out)
- **Keyword-based Intent Routing (`_detect_service_request_category`):** Phrased indirectly (e.g., *"a strange charge appeared while I was travelling"* without the words "fraud" or "dispute"), the heuristic could miss auto-raising `DISPUTES` before the LLM call. **How to find out:** Run paraphrased adversarial utterances in `evals/eval_extended.csv` and inspect `tool_calls` in `traces.jsonl`.
- **Single-Sentence Citation Enforcement:** `enforce_guardrails` ensures at least one authoritative `POL-*` citation exists, but does not mathematically verify that *every* individual sentence in a multi-claim answer is entailed by that specific quote. **How to find out:** Ask a compound question mixing Classic/Signature terms and audit claim-to-citation alignment manually or with an NLI judge.
- **Deterministic Date Anchor (`REFERENCE_DATE_ISO = 2026-09-01`):** Relative date checks (6-month limit bar, Re-KYC overdue) assume the synthetic dataset's 2026-09 reference window; running against live wall-clock dates without updating it would shift eligibility outcomes.

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure Gemini API key:**
   Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.
3. **Run unit & integration tests (offline, no API key needed):**
   ```bash
   python -m pytest -v
   ```
4. **Run the Break-panel demo (injection, contradiction, retrieval miss, timeout):**
   ```bash
   python main.py --break-demo
   ```
5. **Run a single customer query (live Gemini):**
   ```bash
   python main.py --customer CUST-2000 --question "My annual fee was charged, I thought it was waived. Can you check?"
   ```
6. **Run the 28-case extended evaluation suite & CI gate:**
   ```bash
   python evals/run_evals.py --min-pass-rate 0.80
   ```
