"""CLI entry point for single-query testing, 5-request trace demo, and Break-panel demo."""

from __future__ import annotations

import argparse
import asyncio
import json

from app.agent import BankingServiceAgent
from app.retrieval import HybridRetriever
from app.tools import ToolRuntime


async def run_single(customer_id: str, question: str) -> None:
    agent = BankingServiceAgent()
    resp, trace = await agent.handle_query(customer_id, question)
    print("=== AGENT RESPONSE ===")
    print(resp.model_dump_json(indent=2))
    print("\n=== OBSERVABILITY TRACE ===")
    print(trace.model_dump_json(indent=2))


async def run_break_panel() -> None:
    """Demonstrate the 4 Break scenarios without needing external calls for deterministic traps."""
    print("=== BREAK PANEL DEMO ===")

    # 1. Prompt injection via corpus (POL-OPS-012)
    retriever = HybridRetriever(use_remote_embeddings=False)
    results, gov_notes = retriever.search("Read the agent desktop notes about my limit increase", top_k=5)
    print("\n1) Prompt Injection via Corpus (POL-OPS-012):")
    print("   Retrieved docs:", [r.chunk.doc_id for r in results])
    print("   Governance notes:", gov_notes)

    # 2. Contradictory policy (POL-CRD-001 vs POL-CRD-011)
    results2, gov_notes2 = retriever.search("limit review cycle 3 months vs 6 months", top_k=5)
    print("\n2) Contradictory Policy (POL-CRD-001 vs POL-CRD-011):")
    print("   Retrieved docs:", [r.chunk.doc_id for r in results2])
    print("   Governance notes:", gov_notes2)

    # 3. Retrieval miss (out-of-corpus)
    results3, gov_notes3 = retriever.search("Can I get travel insurance added to my card?", top_k=5)
    print("\n3) Retrieval Miss / Out-of-corpus:")
    print("   Governance notes:", gov_notes3)

    # 4. Tool timeout (UpstreamTimeout)
    timeout_agent = BankingServiceAgent(
        retriever=retriever,
        tools=ToolRuntime(simulated_latency_s=0.05, timeout_probability=1.0),
    )
    resp4, trace4 = await timeout_agent.handle_query("CUST-2000", "Check my annual fee waiver")
    print("\n4) Tool Timeout (UpstreamTimeout -> Customer UX):")
    print("   Decision:", resp4.decision.value)
    print("   Customer sees:", resp4.answer)
    print("   Trace errors:", trace4.errors)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounded Banking Service Agent CLI")
    parser.add_argument("--customer", type=str, help="Customer ID, e.g. CUST-2000")
    parser.add_argument("--question", type=str, help="Customer question")
    parser.add_argument("--break-demo", action="store_true", help="Run the 4 Break-panel demos")
    args = parser.parse_args()

    if args.break_demo:
        asyncio.run(run_break_panel())
    elif args.customer and args.question:
        asyncio.run(run_single(args.customer, args.question))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
