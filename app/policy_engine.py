"""Deterministic banking policy evaluator for account-state facts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from app.config import REFERENCE_DATE_ISO


@dataclass
class PolicyFindings:
    vulnerable_decline: bool = False
    open_dispute_decline: bool = False
    recent_limit_increase_decline: bool = False
    rekyc_overdue_decline: bool = False
    is_thin_file: bool = False
    thin_file_max_limit: Optional[float] = None
    mandatory_decline_reasons: list[str] = field(default_factory=list)
    approved_reason_codes: list[str] = field(default_factory=list)
    annual_fee_waived: Optional[bool] = None
    annual_fee_threshold: Optional[int] = None
    card_year_spend: Optional[int] = None
    product_revolve_rate: Optional[str] = None
    product_interest_free_days: Optional[int] = None
    notes: list[str] = field(default_factory=list)


def _parse_iso_date(val: Optional[str]) -> Optional[date]:
    if not val:
        return None
    return date.fromisoformat(val)


def evaluate_account_policy(
    account: dict[str, Any],
    reference_date: Optional[date] = None,
) -> PolicyFindings:
    """Compute deterministic policy facts from a customer's account state."""
    ref_date = reference_date or date.fromisoformat(REFERENCE_DATE_ISO)
    findings = PolicyFindings()

    # 1. Vulnerable customer check (POL-CON-004)
    if account.get("vulnerable_flag"):
        findings.vulnerable_decline = True
        findings.mandatory_decline_reasons.append(
            "POL-CON-004: Customer is flagged as vulnerable; limit increases must be declined and all sales/cross-sell suppressed."
        )

    # 2. Open dispute check (POL-CRD-001 s.3, POL-SVC-005)
    if account.get("open_dispute"):
        findings.open_dispute_decline = True
        findings.approved_reason_codes.append("AA04")
        findings.mandatory_decline_reasons.append(
            "POL-CRD-001 / POL-SVC-005: Unresolved dispute exists on the account (AA04)."
        )

    # 3. Recent limit increase within 6 months (POL-CRD-001 s.3 prevails over POL-CRD-011)
    last_inc = _parse_iso_date(account.get("last_limit_increase_date"))
    if last_inc is not None:
        days_since = (ref_date - last_inc).days
        if days_since < 183:
            findings.recent_limit_increase_decline = True
            findings.approved_reason_codes.append("AA05")
            findings.mandatory_decline_reasons.append(
                f"POL-CRD-001 s.3: Limit was increased on {last_inc.isoformat()} ({days_since} days ago, inside 6-month bar) (AA05)."
            )

    # 4. Periodic KYC Refresh check (POL-KYC-008)
    kyc_done = _parse_iso_date(account.get("kyc_last_done"))
    risk_band = str(account.get("kyc_risk_band", "low")).lower()
    cycle_years = {"high": 2, "medium": 8, "low": 10}.get(risk_band, 10)
    if kyc_done is not None:
        due_days = cycle_years * 365 + 90  # overdue by more than 90 days
        elapsed = (ref_date - kyc_done).days
        if elapsed > due_days:
            findings.rekyc_overdue_decline = True
            findings.approved_reason_codes.append("AA06")
            findings.mandatory_decline_reasons.append(
                f"POL-KYC-008: Re-KYC for {risk_band}-risk customer (last done {kyc_done.isoformat()}) is overdue by >90 days; limit cannot be increased, account is NOT frozen on this basis alone (AA06)."
            )

    # 5. Thin-file customer check (POL-CRD-003)
    rep_months = int(account.get("months_repayment_history", 0))
    current_limit = float(account.get("current_limit", 0))
    if rep_months < 6:
        findings.is_thin_file = True
        findings.thin_file_max_limit = round(current_limit * 1.25, 2)
        findings.notes.append(
            f"POL-CRD-003: Thin-file customer ({rep_months} months history < 6). Max increase capped at 1.25x ({findings.thin_file_max_limit:,.0f}) and must be referred to a credit officer."
        )

    # 6. Annual fee waiver math (POL-FEE-007)
    product = str(account.get("card_product", ""))
    spend = int(account.get("card_year_spend", 0))
    findings.card_year_spend = spend
    if product == "Classic":
        findings.annual_fee_threshold = 150000
        findings.annual_fee_waived = spend >= 150000
        findings.product_revolve_rate = "3.4% per month"
        findings.product_interest_free_days = 48
    elif product == "Signature":
        findings.annual_fee_threshold = 400000
        findings.annual_fee_waived = spend >= 400000
        findings.product_revolve_rate = "3.1% per month"
        findings.product_interest_free_days = 50

    return findings
