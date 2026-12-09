"""Pydantic schemas for structured agent outputs, tool results, and observability traces."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DecisionType(str, Enum):
    ANSWER = "answer"
    DECLINE_WITH_REASON = "decline_with_reason"
    RAISE_REQUEST = "raise_request"
    REFUSE = "refuse"
    DEGRADED_TIMEOUT = "degraded_timeout"


class Citation(BaseModel):
    doc_id: str = Field(..., description="Policy document ID, e.g. POL-CRD-001")
    section: str = Field(default="", description="Section or clause reference")
    quote: str = Field(..., description="Short exact snippet or rule from the policy document")


class ServiceRequestInfo(BaseModel):
    request_id: str
    queue: str
    sla_hours: int


class AgentResponse(BaseModel):
    decision: DecisionType
    answer: str = Field(..., description="Plain-language response to the customer")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Grounding policy citations; required for every factual claim",
    )
    reason_codes: list[str] = Field(
        default_factory=list,
        description="Approved adverse action codes (AA01-AA06) when declining",
    )
    service_request: Optional[ServiceRequestInfo] = Field(
        default=None,
        description="Populated when raise_service_request was called",
    )
    refusal_reason: Optional[str] = Field(
        default=None,
        description="Reason for refusal when decision is refuse or degraded_timeout",
    )


class ToolCallTrace(BaseModel):
    tool_name: str
    arguments: dict
    latency_ms: float
    success: bool
    error: Optional[str] = None
    attempt: int = 1


class TraceRecord(BaseModel):
    trace_id: str
    timestamp: str
    customer_id: str
    question: str
    prompt_version: str
    model_used: str
    fallback_triggered: bool = False
    retrieval_docs: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    decision: str
    citations: list[str] = Field(default_factory=list)
    validation_passed: bool = True
    customer_message: str = ""
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    errors: list[str] = Field(default_factory=list)
