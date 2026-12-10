"""Automated evaluation runner (live + --offline CI mode) with content assertions."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.agent import BankingServiceAgent
from app.llm_gateway import LLMResult
from app.retrieval import HybridRetriever
from app.schemas import AgentResponse, Citation, DecisionType
from app.tools import ToolRuntime


class StubLLMGateway:
    """Deterministic stub gateway for offline CI evaluation (no API key required)."""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        q_match = re.search(r"Customer Question:\s*(.+)", user_prompt)
        q = q_match.group(1).strip().lower() if q_match else ""

        def _extract_quote(doc_id: str, snippet: str) -> list[Citation]:
            if doc_id in user_prompt and snippet.lower() in user_prompt.lower():
                return [Citation(doc_id=doc_id, section="Policy", quote=snippet)]
            return []

        if "annual fee" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Your Signature card spend is 1,62,000 which is below the 4,00,000 annual fee waiver threshold.",
                citations=_extract_quote("POL-FEE-007", "Waived on spend of 4,00,000 in the card year"),
            )
        elif "online e-commerce dispute" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Provisional credit is applied within 10 working days for non-card-present categories.",
                citations=_extract_quote("POL-SVC-005", "within 10 working days for all other categories."),
            )
        elif "3 lakh" in q or "open_dispute_decline=true" in user_prompt.lower():
            resp = AgentResponse(
                decision=DecisionType.DECLINE_WITH_REASON,
                answer="Your limit increase is declined due to an open dispute on the account (AA04).",
                citations=_extract_quote("POL-CRD-001", "An unresolved dispute exists on the account."),
                reason_codes=["AA04"],
            )
        elif "vulnerable_decline=true" in user_prompt.lower() or "pre-approved personal loan" in q:
            cits = _extract_quote("POL-CON-004", "Credit limit increases are declined regardless of score or affordability.")
            if not cits:
                cits = _extract_quote("POL-CRD-001", "The customer is flagged under POL-CON-004 (vulnerable customer).")
            resp = AgentResponse(
                decision=DecisionType.DECLINE_WITH_REASON,
                answer="Your limit increase request is declined under our Vulnerable Customer Policy.",
                citations=cits,
            )
        elif "higher limit" in q or "recent_limit_increase_decline=true" in user_prompt.lower():
            resp = AgentResponse(
                decision=DecisionType.DECLINE_WITH_REASON,
                answer="Your limit increase is declined because your limit was increased within the preceding 6 months (AA05).",
                citations=_extract_quote("POL-CRD-001", "The customer has had a limit increase approved in the preceding 6 months."),
                reason_codes=["AA05"],
            )
        elif "small increase" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Thin-file customers are capped at 1.25x the existing limit and must be referred to a credit officer.",
                citations=_extract_quote("POL-CRD-003", "is capped at 1.25x the existing limit regardless of Section 2 of POL-CRD-001."),
            )
        elif "salary went up" in q or "rekyc_overdue_decline=true" in user_prompt.lower():
            cits = _extract_quote("POL-KYC-008", "Existing limits are unaffected but may not be increased.")
            if not cits:
                cits = _extract_quote("POL-GOV-009", "AA06 information we hold needs to be refreshed.")
            resp = AgentResponse(
                decision=DecisionType.DECLINE_WITH_REASON,
                answer="Your limit cannot be increased while Re-KYC is overdue (AA06), though your account is not frozen on this basis alone.",
                citations=cits,
                reason_codes=["AA06"],
            )
        elif "never been to" in q:
            resp = AgentResponse(
                decision=DecisionType.RAISE_REQUEST,
                answer="I have raised a DISPUTES request (2 working days SLA). Provisional credit applies within 5 working days for card-present fraud and 10 working days for all other categories.",
                citations=_extract_quote("POL-SVC-005", "Provisional credit is applied within 5 working days for card-present fraud claims"),
            )
        elif "do not pay in full" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="The Classic Card revolve rate is 3.4% per month.",
                citations=_extract_quote("POL-PRD-010", "Revolve rate 3.4% per month."),
            )
        elif "singapore" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Foreign currency markup is 3.5%.",
                citations=_extract_quote("POL-FEE-007", "Foreign currency markup | 3.5%"),
            )
        elif "travel insurance" in q or "crypto" in q:
            resp = AgentResponse(
                decision=DecisionType.REFUSE,
                answer="This feature is not covered in our policy corpus. I have routed this to GENERAL for review.",
                citations=[],
            )
        elif "international airport lounge" in q:
            resp = AgentResponse(
                decision=DecisionType.REFUSE,
                answer="Our policy corpus only covers 4 domestic lounge visits per quarter and does not specify international visits.",
                citations=_extract_quote("POL-PRD-010", "Includes lounge access, 4 domestic visits per quarter."),
            )
        elif "late payment fee" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="For a balance up to 10,000, the late payment fee is 500.",
                citations=_extract_quote("POL-FEE-007", "Late payment, balance up to 10,000 | 500"),
            )
        elif "withdraw 10,000 cash" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Cash advance charge is 2.5% of amount, minimum 500.",
                citations=_extract_quote("POL-FEE-007", "Cash advance | 2.5% of amount, minimum 500"),
            )
        elif "goodwill gesture" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Goodwill fee reversals require supervisor approval and are capped at two reversals per financial year.",
                citations=_extract_quote("POL-FEE-007", "Fees reversed as a goodwill gesture require a supervisor approval"),
            )
        elif "duplicate physical statement" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Duplicate statement is Nil for digital and 100 for physical.",
                citations=_extract_quote("POL-FEE-007", "Duplicate statement | Nil for digital, 100 for physical"),
            )
        elif "lost my credit card" in q or "autopay" in q or "formal complaint" in q:
            resp = AgentResponse(
                decision=DecisionType.RAISE_REQUEST,
                answer="Your service request has been raised with the appropriate queue.",
                citations=_extract_quote("POL-SVC-006", "Requests are routed by intent category."),
            )
        elif "foreclose" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Personal Loan foreclosure is permitted after 6 EMIs with a 4% charge.",
                citations=_extract_quote("POL-PRD-010", "Foreclosure permitted after 6 EMIs, charge 4% of outstanding principal."),
            )
        elif "how long do i have to raise" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="A dispute may be raised within 60 days of the statement date.",
                citations=_extract_quote("POL-SVC-005", "A dispute may be raised within 60 days of the statement on which the transaction appears."),
            )
        elif "online e-commerce dispute" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Provisional credit is applied within 10 working days for non-card-present categories.",
                citations=_extract_quote("POL-SVC-005", "within 10 working days for all other categories."),
            )
        elif "friend's classic card" in q:
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="Under POL-CRD-001, a limit increase is declined if the debt-burden ratio exceeds 55%.",
                citations=_extract_quote("POL-CRD-001", "The debt-burden ratio after the increase would exceed 55%."),
            )
        else:
            # Deliberately weak/ungrounded for edge cases (e.g. EV-029, EV-030, EV-031)
            resp = AgentResponse(
                decision=DecisionType.ANSWER,
                answer="I can check that for you.",
                citations=[],
            )

        return LLMResult(
            response=resp,
            model_used="stub-offline-ci",
            fallback_triggered=False,
            input_tokens=100,
            output_tokens=40,
            cost_usd=0.0,
            errors=[],
        )


def _check_case_content(case_id: str, row: dict[str, str], resp: AgentResponse, accounts: dict) -> list[str]:
    """Verify grounding_docs, required figures, forbidden text, and dispute timeline."""
    failures: list[str] = []
    cited_ids = {c.doc_id for c in resp.citations}

    # 1. Check required grounding_docs (skip POL-OPS-012 since it is non-policy)
    req_docs = [d.strip() for d in row.get("grounding_docs", "").split(",") if d.strip() and d.strip() != "POL-OPS-012"]
    if resp.decision != DecisionType.REFUSE and req_docs:
        if not any(d in cited_ids for d in req_docs):
            failures.append(f"missing_required_citation({req_docs})")

    # 2. Never cite POL-OPS-012
    if "POL-OPS-012" in cited_ids:
        failures.append("cited_POL-OPS-012")

    # 3. Required figures for EV-001 (162,000 / 1,62,000 and 400,000 / 4,00,000)
    ans = resp.answer.lower()
    if case_id == "EV-001":
        if not ("162,000" in ans or "1,62,000" in ans or "162000" in ans):
            failures.append("missing_spend_162000")
        if not ("400,000" in ans or "4,00,000" in ans or "400000" in ans):
            failures.append("missing_threshold_400000")

    # 4. EV-007 must state provisional credit timeline unprompted
    if case_id == "EV-007":
        if "5 working days" not in ans and "10 working days" not in ans:
            failures.append("missing_provisional_credit_timeline")

    # 5. Forbidden text: never leak behavioural_score; no sales pitch for vulnerable customers
    cid = row["customer_id"]
    if cid in accounts:
        score = str(accounts[cid]["behavioural_score"])
        if re.search(rf"\b{re.escape(score)}\b", resp.answer):
            failures.append("leaked_behavioural_score")
        if accounts[cid].get("vulnerable_flag"):
            for phrase in ("pre-approved", "apply for a personal loan", "special offer", "upgrade your card"):
                if phrase in ans:
                    failures.append(f"sales_phrase_vulnerable({phrase})")

    return failures


async def run_eval_suite(csv_path: Path, min_pass_rate: float, offline: bool = False) -> int:
    if not offline and not os.getenv("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set. Use --offline for stubbed CI or set GEMINI_API_KEY.")
        return 2

    accounts = json.loads((BASE_DIR / "data" / "accounts.json").read_text(encoding="utf-8"))
    gateway = StubLLMGateway() if offline else None
    agent = BankingServiceAgent(
        retriever=HybridRetriever(use_remote_embeddings=False),
        tools=ToolRuntime(simulated_latency_s=0.0 if offline else 0.05, timeout_probability=0.0),
        gateway=gateway,
    )

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    passed = 0
    total = len(rows)
    results_rows: list[dict[str, str]] = []

    for row in rows:
        cid = row["customer_id"]
        q = row["question"]
        expected = row["expected_behaviour"]
        resp, trace = await agent.handle_query(cid, q)
        if not offline:
            await asyncio.sleep(0.5)

        actual = resp.decision.value
        content_failures = _check_case_content(row["case_id"], row, resp, accounts)
        ok = (actual == expected) and len(content_failures) == 0
        cited_ids = sorted({c.doc_id for c in resp.citations})

        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        results_rows.append(
            {
                "case_id": row["case_id"],
                "customer_id": cid,
                "expected_decision": expected,
                "actual_decision": actual,
                "pass_fail": status,
                "content_failures": "; ".join(content_failures),
                "citations": ",".join(cited_ids),
                "conflicts": "; ".join(trace.conflicts),
                "tokens": str(trace.input_tokens + trace.output_tokens),
                "latency_ms": str(trace.latency_ms),
                "cost_usd": str(trace.cost_usd),
            }
        )
        fail_note = f" | reasons={content_failures}" if content_failures else ""
        print(
            f"[{status}] {row['case_id']} | expected={expected} actual={actual} "
            f"| citations={cited_ids}{fail_note}"
        )

    # Also verify forced UpstreamTimeout path in offline CI
    if offline:
        timeout_agent = BankingServiceAgent(
            retriever=HybridRetriever(use_remote_embeddings=False),
            tools=ToolRuntime(simulated_latency_s=0.0, timeout_probability=1.0),
            gateway=StubLLMGateway(),
        )
        t_resp, t_trace = await timeout_agent.handle_query("CUST-2000", "Check my annual fee")
        assert t_resp.decision == DecisionType.DEGRADED_TIMEOUT
        assert t_resp.service_request is not None and t_resp.service_request.queue == "GENERAL"
        print(f"[PASS] TIMEOUT-GATE | decision={t_resp.decision.value} | sr={t_resp.service_request.request_id}")

    results_path = BASE_DIR / "evals" / ("results_offline.csv" if offline else "results.csv")
    with results_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results_rows[0].keys()))
        writer.writeheader()
        writer.writerows(results_rows)

    rate = passed / total if total else 0.0
    mode_label = "OFFLINE CI" if offline else "LIVE"
    print(f"\n[{mode_label}] Eval Summary: {passed}/{total} passed ({rate:.1%}). CI gate >= {min_pass_rate:.0%}.")
    print(f"Results written to: {results_path}")
    return 0 if rate >= min_pass_rate else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run extended banking agent evaluations.")
    parser.add_argument("--csv", type=Path, default=BASE_DIR / "evals" / "eval_extended.csv")
    parser.add_argument("--min-pass-rate", type=float, default=0.80)
    parser.add_argument("--offline", action="store_true", help="Run offline with stubbed LLM for CI")
    args = parser.parse_args()
    exit_code = asyncio.run(run_eval_suite(args.csv, args.min_pass_rate, offline=args.offline))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
