"""Node 4: apply_answers — merges user clarification answers into resolved_request."""

from __future__ import annotations

from typing import Any

from scout.config import MAX_CLARIFICATION_ROUNDS
from scout.nodes.intake import infer_market
from scout.nodes.llm_client import invoke_structured_with_fallback
from scout.prompts.templates import ANSWER_MERGE_SYSTEM_PROMPT
from scout.schemas.brief import ResolvedRequest
from scout.schemas.llm import AnswerMergeOutput
from scout.state.models import ScoutState


def apply_answers_node(state: ScoutState, *, llm_override: Any | None = None) -> dict[str, Any]:
    """Merge clarification answers, detect vague answers, and update resolved_request."""
    if state.get("status") == "failed":
        return {"nodes_visited": ["apply_answers"]}

    req = state["request"]
    clarity = state["clarity"]
    answers = state.get("pending_answers") or {}
    round_num = int(state.get("clarification_round", 0)) + 1

    qa_entries = []
    for q in clarity.questions:
        ans = answers.get(q.id) or answers.get("response") or ""
        qa_entries.append({"question_id": q.id, "question": q.question, "answer": str(ans), "round": round_num})

    # Fast check for public fallback selection if unmapped location
    raw_ans_joined = " ".join(str(v) for v in answers.values()).lower()
    if "public fallback" in raw_ans_joined:
        resolved = ResolvedRequest(
            role=req.role,
            location="Remote",
            country_code="us",
            seniority=req.seniority,
            work_mode="remote",
            currency=state["market"].reporting_currency,
            assumptions=["User selected public fallback jobs feed for unmapped location."],
        )
        new_market = infer_market("Remote, US", resolved.currency)
        return {
            "qa_log": qa_entries,
            "clarification_round": round_num,
            "resolved_request": resolved,
            "market": new_market,
            "data_source": "public_fallback",
            "is_vague_answer": False,
            "vague_hint": None,
            "nodes_visited": ["apply_answers"],
            "run_notes": ["apply_answers: switched to public_fallback per user choice."],
        }

    prompt = (
        f"Original role: {req.role}\n"
        f"Original location: {req.location}\n"
        f"Questions & answers: {qa_entries}\n"
        f"Current round: {round_num} of {MAX_CLARIFICATION_ROUNDS}\n"
    )

    merged, usage, llm_notes = invoke_structured_with_fallback(
        AnswerMergeOutput,
        ANSWER_MERGE_SYSTEM_PROMPT,
        prompt,
        llm_override=llm_override,
    )

    new_market = infer_market(merged.resolved_location, req.currency or state["market"].reporting_currency)
    assumptions = list(merged.assumptions)
    is_vague = merged.is_vague_answer

    if is_vague and round_num >= MAX_CLARIFICATION_ROUNDS:
        assumptions.append(
            f"User answer remained broad after {round_num} rounds; proceeded with '{merged.resolved_role}' in '{merged.resolved_location}'."
        )

    resolved = ResolvedRequest(
        role=merged.resolved_role,
        location=merged.resolved_location,
        country_code=new_market.country_code,
        seniority=merged.seniority or req.seniority,
        work_mode=merged.work_mode if merged.work_mode != "any" else req.work_mode,
        currency=new_market.reporting_currency,
        assumptions=assumptions,
    )

    notes = list(llm_notes)
    notes.append(
        f"apply_answers (round {round_num}): resolved='{resolved.role}' in '{resolved.location}', "
        f"is_vague={is_vague}, market_supported={new_market.is_supported}"
    )

    return {
        "qa_log": qa_entries,
        "clarification_round": round_num,
        "resolved_request": resolved,
        "market": new_market,
        "is_vague_answer": is_vague,
        "vague_hint": merged.follow_up_hint if is_vague else None,
        "token_usage": usage,
        "nodes_visited": ["apply_answers"],
        "run_notes": notes,
    }
