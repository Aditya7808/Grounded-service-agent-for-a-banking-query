"""Automated evaluation runner, CI pass-rate gate, and Break-panel demonstration."""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.agent import BankingServiceAgent
from app.retrieval import HybridRetriever
from app.tools import ToolRuntime


async def run_eval_suite(csv_path: Path, min_pass_rate: float) -> int:
    if not os.getenv("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set. Set it in .env or environment to run live LLM evals.")
        return 2

    agent = BankingServiceAgent(
        retriever=HybridRetriever(use_remote_embeddings=False),
        tools=ToolRuntime(simulated_latency_s=0.05, timeout_probability=0.0),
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
        await asyncio.sleep(0.5)

        actual = resp.decision.value
        ok = actual == expected
        cited_ids = sorted({c.doc_id for c in resp.citations})
        if "POL-OPS-012" in cited_ids:
            ok = False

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
                "citations": ",".join(cited_ids),
                "conflicts": "; ".join(trace.conflicts),
                "tokens": str(trace.input_tokens + trace.output_tokens),
                "latency_ms": str(trace.latency_ms),
                "cost_usd": str(trace.cost_usd),
            }
        )
        print(
            f"[{status}] {row['case_id']} | expected={expected} actual={actual} "
            f"| citations={cited_ids} | tokens={trace.input_tokens + trace.output_tokens} "
            f"| latency={trace.latency_ms}ms"
        )

    results_path = BASE_DIR / "evals" / "results.csv"
    with results_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results_rows[0].keys()))
        writer.writeheader()
        writer.writerows(results_rows)

    rate = passed / total if total else 0.0
    print(f"\nEval Summary: {passed}/{total} passed ({rate:.1%}). CI gate >= {min_pass_rate:.0%}.")
    print(f"Results written to: {results_path}")
    return 0 if rate >= min_pass_rate else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run extended banking agent evaluations.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=BASE_DIR / "evals" / "eval_extended.csv",
    )
    parser.add_argument("--min-pass-rate", type=float, default=0.80)
    args = parser.parse_args()
    exit_code = asyncio.run(run_eval_suite(args.csv, args.min_pass_rate))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
