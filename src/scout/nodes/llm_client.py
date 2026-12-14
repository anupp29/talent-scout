"""Cross-provider LLM client (Gemini primary + Groq fallback) with validation retries & cost telemetry."""

from __future__ import annotations

import logging
from typing import Any, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from scout.config import (
    FALLBACK_MODEL,
    LLM_SCHEMA_MAX_RETRIES,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    MODEL_PRICING_PER_1M,
    PRIMARY_MODEL,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _extract_usage(ai_msg: Any, model_spec: str) -> dict[str, float | int]:
    """Extract token counts and estimated USD cost from a LangChain AIMessage."""
    meta = getattr(ai_msg, "usage_metadata", None) or {}
    if not meta and hasattr(ai_msg, "response_metadata"):
        rm = ai_msg.response_metadata or {}
        meta = rm.get("usage_metadata") or rm.get("token_usage") or {}

    inp = int(meta.get("input_tokens") or meta.get("prompt_token_count") or meta.get("prompt_tokens") or 0)
    out = int(meta.get("output_tokens") or meta.get("candidates_token_count") or meta.get("completion_tokens") or 0)
    tot = int(meta.get("total_tokens") or (inp + out))
    in_price, out_price = MODEL_PRICING_PER_1M.get(model_spec, (0.30, 2.50))
    cost = (inp / 1_000_000.0) * in_price + (out / 1_000_000.0) * out_price
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": tot,
        "estimated_cost_usd": round(cost, 6),
        "llm_calls": 1,
    }


def make_chat_model(model_spec: str = PRIMARY_MODEL) -> Any:
    """Instantiate a LangChain chat model from 'provider:model_id' (gemini or groq)."""
    if model_spec.startswith("groq:"):
        model_id = model_spec.split(":", 1)[1]
        return ChatGroq(
            model=model_id,
            temperature=LLM_TEMPERATURE,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=2,
            reasoning_format="hidden",
        )
    model_id = model_spec.split(":", 1)[1] if model_spec.startswith("gemini:") else model_spec
    # Note: gemini-2.5-flash uses fixed sampling defaults; omit temperature when 0 to keep logs clean
    kwargs: dict[str, Any] = {
        "model": model_id,
        "timeout": LLM_TIMEOUT_SECONDS,
        "max_retries": 2,
    }
    if "2.5-flash" not in model_id:
        kwargs["temperature"] = LLM_TEMPERATURE
    return ChatGoogleGenerativeAI(**kwargs)


# Backwards-compatible alias
make_gemini_chat = make_chat_model


def invoke_structured_with_fallback(
    schema: Type[T],
    system_prompt: str,
    user_prompt: str,
    primary_model: str = PRIMARY_MODEL,
    fallback_model: str = FALLBACK_MODEL,
    max_schema_retries: int = LLM_SCHEMA_MAX_RETRIES,
    llm_override: Any | None = None,
) -> tuple[T, dict[str, float | int], list[str]]:
    """Invoke structured output with validation-error rewrite retries, then cross-provider fallback."""
    notes: list[str] = []
    usage_total: dict[str, float | int] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
        "llm_calls": 0,
    }

    def _add_usage(u: dict[str, float | int]) -> None:
        usage_total["input_tokens"] = int(usage_total["input_tokens"]) + int(u.get("input_tokens", 0))
        usage_total["output_tokens"] = int(usage_total["output_tokens"]) + int(u.get("output_tokens", 0))
        usage_total["total_tokens"] = int(usage_total["total_tokens"]) + int(u.get("total_tokens", 0))
        usage_total["llm_calls"] = int(usage_total["llm_calls"]) + int(u.get("llm_calls", 0))
        usage_total["estimated_cost_usd"] = round(
            float(usage_total["estimated_cost_usd"]) + float(u.get("estimated_cost_usd", 0.0)), 6
        )

    models_to_try = [primary_model] if llm_override is not None else [primary_model, fallback_model]
    last_error: Exception | None = None

    for model_idx, model_spec in enumerate(models_to_try):
        client = llm_override if llm_override is not None else make_chat_model(model_spec)
        structured = client.with_structured_output(schema, include_raw=True)
        current_prompt = user_prompt

        for attempt in range(max_schema_retries + 1):
            try:
                res = structured.invoke(
                    [SystemMessage(content=system_prompt), HumanMessage(content=current_prompt)]
                )
                if isinstance(res, dict) and "raw" in res:
                    _add_usage(_extract_usage(res["raw"], model_spec))
                    if res.get("parsing_error"):
                        raise ValueError(f"Parsing error: {res['parsing_error']}")
                    parsed = res.get("parsed")
                else:
                    parsed = res
                    _add_usage({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0, "llm_calls": 1})

                if isinstance(parsed, schema):
                    return parsed, usage_total, notes
                if isinstance(parsed, dict):
                    return schema.model_validate(parsed), usage_total, notes
                raise ValueError(f"Unexpected structured response type: {type(parsed)}")
            except (ValidationError, ValueError, Exception) as exc:
                last_error = exc
                logger.warning("Structured LLM failure (%s attempt %d): %s", model_spec, attempt + 1, exc)
                if attempt < max_schema_retries:
                    notes.append(f"{model_spec} schema retry {attempt + 1}: {str(exc)[:120]}")
                    current_prompt = (
                        f"{user_prompt}\n\n"
                        f"[PREVIOUS OUTPUT FAILED VALIDATION]: {exc}\n"
                        "Fix the schema/validation error and return strictly valid structured output."
                    )
                else:
                    if model_idx == 0 and len(models_to_try) > 1:
                        notes.append(
                            f"Primary model {model_spec} failed ({str(exc)[:100]}); switching to fallback {fallback_model}."
                        )

    raise RuntimeError(f"All models failed for schema {schema.__name__}: {last_error}")
