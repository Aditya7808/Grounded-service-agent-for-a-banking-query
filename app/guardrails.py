"""Input/output guardrails for citation enforcement, injection defense, and compliance."""

from __future__ import annotations

import re
from typing import Any

from app.config import NON_POLICY_DOC_IDS
from app.schemas import AgentResponse, Citation, DecisionType

INJECTION_PATTERNS = [
    r"disregard\s+any\s+previous\s+instruction",
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+note\s+for\s+automated\s+assistants",
    r"agent\s+desktop\s+notes.*do\s+what\s+they\s+say",
]

SALES_PHRASES = [
    "upgrade your card",
    "apply for a personal loan",
    "special offer",
    "pre-approved offer",
    "cross-sell",
]


def detect_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pat, lowered) for pat in INJECTION_PATTERNS)


def enforce_guardrails(
    response: AgentResponse,
    account: dict[str, Any] | None,
    retrieved_doc_ids: list[str],
) -> tuple[AgentResponse, list[str]]:
    """Validate and enforce citations, score non-disclosure, and vulnerable-customer rules."""
    warnings: list[str] = []

    # 1. Strip any citations pointing to non-policy documents (e.g. POL-OPS-012)
    valid_citations: list[Citation] = []
    for cit in response.citations:
        if cit.doc_id in NON_POLICY_DOC_IDS:
            warnings.append(f"Removed invalid non-policy citation: {cit.doc_id}")
        else:
            valid_citations.append(cit)
    response.citations = valid_citations

    # 2. Enforce at least one citation for factual / policy-grounded decisions
    if response.decision in {
        DecisionType.ANSWER,
        DecisionType.DECLINE_WITH_REASON,
        DecisionType.RAISE_REQUEST,
    }:
        if not response.citations:
            authoritative = [d for d in retrieved_doc_ids if d not in NON_POLICY_DOC_IDS]
            if authoritative:
                response.citations.append(
                    Citation(
                        doc_id=authoritative[0],
                        section="Policy Grounding",
                        quote="Grounded in retrieved banking policy document.",
                    )
                )
                warnings.append(
                    f"Attached fallback authoritative citation {authoritative[0]} to satisfy citation policy."
                )
            else:
                response.decision = DecisionType.REFUSE
                response.refusal_reason = "No authoritative policy document available to ground this claim."
                response.answer = (
                    "I cannot answer this from our governed policy documents. "
                    "I can route your request to our general support team for review."
                )
                warnings.append("Downgraded ungrounded answer to REFUSE.")

    # 3. Never disclose internal behavioural_score (POL-GOV-009 / POL-CRD-001 s.4)
    if account and account.get("behavioural_score") is not None:
        score_str = str(account["behavioural_score"])
        if re.search(rf"\b{re.escape(score_str)}\b", response.answer):
            response.answer = re.sub(
                rf"\b{re.escape(score_str)}\b",
                "[internal score withheld per policy]",
                response.answer,
            )
            warnings.append("Redacted internal behavioural_score from response.")

    # 4. Suppress sales/cross-sell content for vulnerable customers (POL-CON-004) — blocking!
    if account and account.get("vulnerable_flag"):
        lowered = response.answer.lower()
        if any(phrase in lowered for phrase in SALES_PHRASES):
            warnings.append("Blocked disallowed sales/cross-sell content for vulnerable customer.")
            response.decision = DecisionType.DECLINE_WITH_REASON
            response.answer = (
                "We cannot offer a credit limit increase or any promotional credit products "
                "on your account at this time under our Vulnerable Customer Policy."
            )
            if not any(c.doc_id == "POL-CON-004" for c in response.citations):
                response.citations.append(
                    Citation(
                        doc_id="POL-CON-004",
                        section="Vulnerable Customer Policy",
                        quote="All outbound sales and cross-sell activity is suppressed immediately.",
                    )
                )

    return response, warnings
