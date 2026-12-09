"""Model/provider abstraction using Google Gemini with automatic fallback and cost accounting."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

from google import genai
from google.genai import types

from app.config import FALLBACK_MODEL, MODEL_PRICING_PER_1M, PRIMARY_MODEL
from app.schemas import AgentResponse


@dataclass
class LLMResult:
    response: AgentResponse
    model_used: str
    fallback_triggered: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    errors: list[str]


def compute_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING_PER_1M.get(model, {"input": 0.15, "output": 0.60})
    return round(
        (input_tokens / 1_000_000.0) * pricing["input"]
        + (output_tokens / 1_000_000.0) * pricing["output"],
        6,
    )


class GeminiGateway:
    """Calls Gemini primary model with structured output and falls back on failure."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        primary_model: str = PRIMARY_MODEL,
        fallback_model: str = FALLBACK_MODEL,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self._client = genai.Client(api_key=self.api_key) if self.api_key else None

    def _call_model(
        self, model: str, system_prompt: str, user_prompt: str
    ) -> tuple[AgentResponse, int, int]:
        if self._client is None:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        resp = self._client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=AgentResponse,
            ),
        )
        parsed = AgentResponse.model_validate_json(resp.text)
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return parsed, in_tok, out_tok

    def _call_with_retry(
        self, model: str, system_prompt: str, user_prompt: str, max_retries: int = 2
    ) -> tuple[AgentResponse, int, int]:
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                return self._call_model(model, system_prompt, user_prompt)
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                is_transient = any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                if is_transient and attempt < max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        errors: list[str] = []
        try:
            parsed, in_tok, out_tok = self._call_with_retry(
                self.primary_model, system_prompt, user_prompt
            )
            return LLMResult(
                response=parsed,
                model_used=self.primary_model,
                fallback_triggered=False,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=compute_cost_usd(self.primary_model, in_tok, out_tok),
                errors=errors,
            )
        except Exception as primary_exc:
            errors.append(f"Primary model ({self.primary_model}) failed: {primary_exc}")
            parsed, in_tok, out_tok = self._call_with_retry(
                self.fallback_model, system_prompt, user_prompt
            )
            return LLMResult(
                response=parsed,
                model_used=self.fallback_model,
                fallback_triggered=True,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=compute_cost_usd(self.fallback_model, in_tok, out_tok),
                errors=errors,
            )
