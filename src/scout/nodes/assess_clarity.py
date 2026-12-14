"""Node 2: assess_clarity — judges role/location specificity before planning."""

from __future__ import annotations

from typing import Any

from scout.config import MARKETS, MAX_CLARIFICATION_ROUNDS
from scout.nodes.llm_client import invoke_structured_with_fallback
from scout.prompts.templates import CLARITY_SYSTEM_PROMPT
from scout.schemas.llm import ClarifyingQuestion, ClarityVerdict
from scout.state.models import ScoutState


def assess_clarity_node(state: ScoutState, *, llm_override: Any | None = None) -> dict[str, Any]:
    """Determine if request is clear enough to search, or produce 1-3 clarifying questions."""
    req = state["request"]
    market = state["market"]
    round_num = int(state.get("clarification_round", 0))
    vague_hint = state.get("vague_hint")
    qa_log = state.get("qa_log") or []

    # D8: Handle unsupported/unmapped location deterministically
    if not market.is_supported:
        supported_list = ", ".join(f"{m.country_name} ({m.country_code.upper()})" for m in MARKETS.values())
        if round_num >= MAX_CLARIFICATION_ROUNDS:
            msg = (
                f"Location '{req.location}' is not in a supported market. "
                f"Supported markets: {supported_list}."
            )
            return {
                "clarity": ClarityVerdict(
                    is_clear=False,
                    unsupported_location=True,
                    ambiguities=[msg],
                    questions=[],
                    reason=msg,
                ),
                "status": "failed",
                "error_message": msg,
                "nodes_visited": ["assess_clarity"],
                "run_notes": [f"assess_clarity: failed cleanly — {msg}"],
            }

        verdict = ClarityVerdict(
            is_clear=False,
            unsupported_location=True,
            ambiguities=[f"Location '{req.location}' could not be mapped to a supported market."],
            questions=[
                ClarifyingQuestion(
                    id="target_location",
                    question=(
                        f"'{req.location}' is outside our mapped markets. Which city/country should we search instead? "
                        f"(Supported: India, US, UK, Canada, Australia, Germany, France, Netherlands, Singapore, South Africa, Brazil, Poland)"
                    ),
                    options=["Bangalore, India", "Austin, TX (US)", "London, UK", "Remote (Public Fallback)"],
                )
            ],
            reason="Unmapped or unsupported location requires clarification.",
        )
        return {
            "clarity": verdict,
            "nodes_visited": ["assess_clarity"],
            "run_notes": [f"assess_clarity: unmapped location '{req.location}', asking user to clarify market."],
        }

    if round_num >= MAX_CLARIFICATION_ROUNDS:
        return {
            "clarity": ClarityVerdict(
                is_clear=True,
                reason="Clarification round limit reached; proceeding with logged assumptions.",
            ),
            "nodes_visited": ["assess_clarity"],
            "run_notes": ["assess_clarity: max clarification rounds reached; proceeding."],
        }

    prompt = (
        f"Role: {req.role}\n"
        f"Location: {req.location} (mapped market: {market.country_name})\n"
        f"Optional seniority: {req.seniority or 'none'}\n"
        f"Optional work_mode: {req.work_mode}\n"
        f"Optional free_text: {req.free_text or 'none'}\n"
        f"Prior Q&A: {qa_log}\n"
    )
    if vague_hint:
        prompt += f"\nPrevious user answer was too vague. Ask a narrower follow-up: {vague_hint}\n"

    verdict, usage, llm_notes = invoke_structured_with_fallback(
        ClarityVerdict,
        CLARITY_SYSTEM_PROMPT,
        prompt,
        llm_override=llm_override,
    )

    notes = list(llm_notes)
    notes.append(f"assess_clarity: is_clear={verdict.is_clear}, questions={len(verdict.questions)} ({verdict.reason})")
    return {
        "clarity": verdict,
        "token_usage": usage,
        "nodes_visited": ["assess_clarity"],
        "run_notes": notes,
    }
