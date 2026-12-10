# Grounded Banking Service Agent

## 1. What I Built
I built a grounded, async credit-card service agent using **Gemini (`gemini-3.5-flash-lite` primary with `gemini-3.8-flash` fallback)**, **Hybrid Retrieval (BM25 + dense embeddings fused via Reciprocal Rank Fusion)** over the 12 policy documents, and a **deterministic banking policy engine** that enforces hard compliance rules before and after LLM generation. The agent calls both fixed-contract tools (`get_account_state` and `raise_service_request`), verifies every citation's `doc_id` and verbatim quote against retrieved text (retrying once on failure, then downgrading to `refuse`), handles the 1-in-12 `UpstreamTimeout` by raising a `GENERAL` service request with its SLA, and logs full observability traces to `traces.jsonl`.

**Honest Eval Results (`evals/eval_extended.csv`, 31 cases = 12 seeded + 19 custom):**
- **Live Gemini (`evals/results.csv`):** **26/31 passed (83.9%)** — ran with local hash embeddings (`use_remote_embeddings=False`), not Gemini embeddings. Failures: `EV-003` & `EV-024` (cited `POL-CRD-001` instead of `POL-CON-004`), `EV-006` (`"salary went up"` missed `POL-KYC-008` in retrieval and downgraded to `refuse`), `EV-016` (international lounge answered with domestic quota), and `EV-029` (paraphrased injection bypassed regex and was declined via `POL-CRD-001`).
- **Offline CI Gate (`evals/results_offline.csv`):** **25/31 passed (80.6%)** using `StubLLMGateway` (plus forced `UpstreamTimeout` verification).

## 2. What I Deliberately Did Not Build, and Why
- **External Vector Database / Kubernetes Cluster:** With 12 markdown files (~10 KB), standing up Qdrant/Pinecone or EKS would be premature overhead; an in-memory BM25 + dense numpy RRF index keeps the retrieval interface identical without infra complexity.
- **Cross-Encoder Reranker:** At ~20 section chunks total, RRF top-5 fits cleanly in the prompt without a separate reranker model.
- **Full Multi-Turn Session Memory & Auth:** The assessment tests single-turn grounded compliance and tool contracts; adding OAuth or session DBs would waste the 6-hour time-box.

## 3. What I Would Do Next (Given Another Day)
- **Scale & Multi-Tenancy:** Move to `pgvector` + `tsvector` (or Qdrant) with mandatory database-level `tenant_id` and `role` pre-filtering, plus a Redis **semantic cache** for static policy FAQs keyed by `hash(tenant_id + kb_version + prompt_version + query_embedding)` (never caching live account state).
- **Cross-Encoder Reranking & Streaming:** Add `bge-reranker` at 100x corpus size and stream `customer_message` via SSE after guardrail validation.
- **Claim-Level NLI Judge:** Verify that every individual sentence in multi-claim answers is entailed by its cited quote.

## 4. What I Would Not Trust About My Own Submission (and How to Find Out)
- **Eval assertions only check decision, required doc IDs, and key figures — not full claim entailment:** A response can pass `results.csv` while misstating a secondary nuance. **How to find out:** Sample 10–15 passing traces in `evals/sample_traces.jsonl` and manually audit `customer_message` against the cited `POL-*` file.
- **Keyword routing (`_detect_service_request_category`) can fire on the wrong phrases or miss indirect phrasings:** Paraphrased requests without expected keywords can skip auto-routing, while edge phrasings can trigger the wrong queue. **How to find out:** Run paraphrased utterances (like `EV-030`) and inspect `tool_calls` in `traces.jsonl`.
- **The dense retrieval path using Gemini embeddings was never evaluated:** Both live and offline evals ran on deterministic local hash embeddings (`use_remote_embeddings=False`), so `gemini-embedding-001` recall and latency are untested. **How to find out:** Enable `use_remote_embeddings=True` and re-run `evals/run_evals.py` to compare hit-rates on `EV-006`.
- **The injection regex fits the seeded wording and the document blocklist (`NON_POLICY_DOC_IDS`) is hard-coded:** Paraphrased injections (as seen in `EV-029`) bypass `detect_prompt_injection`, and a newly ingested draft doc with a different ID would not be blocked unless its header says `DRAFT`. **How to find out:** Test paraphrased override prompts and add a synthetic `POL-OPS-999` without `DRAFT` in the header.

---

## How to Run

```bash
pip install -r requirements.txt
# Copy .env.example to .env and set GEMINI_API_KEY for live runs
python -m pytest -v
python evals/run_evals.py --offline --min-pass-rate 0.80
python main.py --break-demo
python evals/run_evals.py --min-pass-rate 0.80
```
