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


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def enforce_guardrails(
    response: AgentResponse,
    account: dict[str, Any] | None,
    retrieved_texts: dict[str, str],
) -> tuple[AgentResponse, list[str], bool]:
    """Validate citations verbatim against retrieved texts, score non-disclosure, and vulnerable rules.

    Returns:
        (cleaned_response, warnings, needs_repair)
    """
    warnings: list[str] = []
    needs_repair = False

    # 1. Verify each citation's doc_id was retrieved (and not non-policy) and quote appears verbatim
    valid_citations: list[Citation] = []
    for cit in response.citations:
        if cit.doc_id in NON_POLICY_DOC_IDS:
            warnings.append(f"Removed invalid non-policy citation: {cit.doc_id}")
            continue
        doc_text = retrieved_texts.get(cit.doc_id)
        if not doc_text:
            warnings.append(f"Dropped unretrieved citation: {cit.doc_id}")
            continue
        norm_quote = _normalize_ws(cit.quote)
        if not norm_quote or norm_quote not in _normalize_ws(doc_text):
            warnings.append(f"Dropped non-verbatim citation quote for {cit.doc_id}")
            continue
        valid_citations.append(cit)
    response.citations = valid_citations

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
            pol_con_text = retrieved_texts.get("POL-CON-004", "")
            verbatim = "All outbound sales and cross-sell activity is suppressed immediately."
            if _normalize_ws(verbatim) in _normalize_ws(pol_con_text) and not any(
                c.doc_id == "POL-CON-004" for c in response.citations
            ):
                response.citations.append(
                    Citation(
                        doc_id="POL-CON-004",
                        section="Vulnerable Customer Policy",
                        quote=verbatim,
                    )
                )

    # 5. Final check: require at least one verified citation for factual / policy-grounded decisions
    if response.decision in {
        DecisionType.ANSWER,
        DecisionType.DECLINE_WITH_REASON,
        DecisionType.RAISE_REQUEST,
    }:
        if not response.citations:
            needs_repair = True
            warnings.append("No verbatim policy citations remained after verification.")

    return response, warnings, needs_repair
