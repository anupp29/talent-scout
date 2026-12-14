"""Typed LangGraph state schema (Section 4 of Architecture Specification)."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages

from scout.schemas.brief import (
    DedupeStats,
    MarketBrief,
    MarketInfo,
    Metrics,
    Posting,
    RawRequest,
    ResolvedRequest,
)
from scout.schemas.llm import ClarityVerdict, Extraction, SearchPlan, SufficiencyResult


def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Reducer merging dictionaries keyed by posting ID across parallel Send() workers."""
    merged = dict(left or {})
    if right:
        merged.update(right)
    return merged


def merge_token_usage(left: dict[str, float | int] | None, right: dict[str, float | int] | None) -> dict[str, float | int]:
    """Reducer summing token counts and approximate USD cost across nodes and parallel Send workers."""
    base: dict[str, float | int] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
        "llm_calls": 0,
    }
    for src in (left, right):
        if not src:
            continue
        base["input_tokens"] = int(base["input_tokens"]) + int(src.get("input_tokens", 0))
        base["output_tokens"] = int(base["output_tokens"]) + int(src.get("output_tokens", 0))
        base["total_tokens"] = int(base["total_tokens"]) + int(src.get("total_tokens", 0))
        base["llm_calls"] = int(base["llm_calls"]) + int(src.get("llm_calls", 0))
        base["estimated_cost_usd"] = round(
            float(base["estimated_cost_usd"]) + float(src.get("estimated_cost_usd", 0.0)), 6
        )
    return base


def replace_or_append_messages(left: list[Any] | None, right: list[Any] | None) -> list[Any]:
    """Message reducer that clears history when a sentinel {'__reset__': True} entry is emitted."""
    if right and isinstance(right[0], dict) and right[0].get("__reset__"):
        return list(right[1:])
    return add_messages(left or [], right or [])


class ScoutState(TypedDict, total=False):
    """Primary LangGraph StateGraph schema."""

    # Caller & long-term Store identity
    user_id: str
    review_plan: bool
    replay_mode: bool
    preferences_applied: dict[str, str]

    # Request & clarity resolution
    request: RawRequest
    market: MarketInfo
    clarity: ClarityVerdict
    clarification_round: int
    qa_log: Annotated[list[dict[str, Any]], operator.add]
    resolved_request: ResolvedRequest
    pending_answers: dict[str, str]
    is_vague_answer: bool
    vague_hint: str | None

    # Search planning & fetch loop
    search_plan: SearchPlan
    plan_approved: bool
    fetch_messages: Annotated[list[Any], replace_or_append_messages]
    tool_calls_in_round: int
    raw_postings: Annotated[list[Posting], operator.add]
    data_source: Literal["adzuna", "public_fallback"]
    api_total_matches: int | None
    postings: list[Posting]
    unextracted_postings: list[Posting]
    dedupe_stats: DedupeStats
    fetch_errors: Annotated[list[str], operator.add]
    retry_count: int
    broadening_steps: Annotated[list[str], operator.add]

    # Parallel batch extraction & sufficiency
    extractions: Annotated[dict[str, Extraction], merge_dicts]
    failed_batches: Annotated[list[str], operator.add]
    sufficiency: SufficiencyResult

    # Metrics, brief & audit trail
    metrics: Metrics
    conversions_applied: Annotated[list[str], operator.add]
    brief_draft: Any
    brief_validation_errors: list[str]
    brief_rewrite_count: int
    brief_needs_rewrite: bool
    brief: MarketBrief
    output_paths: dict[str, str]
    run_notes: Annotated[list[str], operator.add]
    nodes_visited: Annotated[list[str], operator.add]
    token_usage: Annotated[dict[str, float | int], merge_token_usage]
    status: Literal["running", "awaiting_user", "completed", "completed_partial", "failed"]
    error_message: str | None


class BatchWorkerState(TypedDict):
    """Input payload sent to each parallel extract_batch worker via LangGraph Send()."""

    batch_index: int
    batch_postings: list[Posting]
    resolved_request: ResolvedRequest
