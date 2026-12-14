"""Nodes 11 & 12: check_sufficiency and broaden_search (deterministic retry ladder)."""

from __future__ import annotations

from typing import Any

from scout.config import MAX_BROADEN_RETRIES, SUFFICIENCY_MIN_RELEVANT
from scout.schemas.llm import SufficiencyResult
from scout.state.models import ScoutState


def check_sufficiency_node(state: ScoutState) -> dict[str, Any]:
    """Count relevant postings from extractions and decide whether enough evidence exists."""
    postings = state.get("postings") or []
    extractions = state.get("extractions") or {}
    retry_count = int(state.get("retry_count", 0))

    relevant_count = sum(1 for p in postings if p.id in extractions and extractions[p.id].relevant)
    enough = relevant_count >= SUFFICIENCY_MIN_RELEVANT
    partial = (not enough) and (retry_count >= MAX_BROADEN_RETRIES) and (relevant_count > 0)

    if enough:
        reason = f"{relevant_count} relevant postings meet threshold ({SUFFICIENCY_MIN_RELEVANT})."
    elif retry_count < MAX_BROADEN_RETRIES:
        reason = (
            f"Only {relevant_count} relevant postings (< {SUFFICIENCY_MIN_RELEVANT}); "
            f"broadening search (attempt {retry_count + 1}/{MAX_BROADEN_RETRIES})."
        )
    elif relevant_count > 0:
        reason = (
            f"Only {relevant_count} relevant postings after {MAX_BROADEN_RETRIES} broaden retries; "
            "proceeding with partial evidence."
        )
    else:
        reason = f"Zero relevant postings found after {MAX_BROADEN_RETRIES} broaden retries."

    suff = SufficiencyResult(
        enough=enough,
        relevant_count=relevant_count,
        partial_evidence=partial,
        reason=reason,
    )
    return {
        "sufficiency": suff,
        "status": "completed_partial" if partial else state.get("status", "running"),
        "nodes_visited": ["check_sufficiency"],
        "run_notes": [f"check_sufficiency: {reason}"],
    }


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """Apply the deterministic two-step broadening ladder and reset fetch_messages."""
    plan = state["search_plan"].model_copy(deep=True)
    new_retry = int(state.get("retry_count", 0)) + 1
    steps: list[str] = []

    if new_retry == 1:
        # Retry 1: drop seniority filter, widen date window to 60d, add broader title variant
        if plan.seniority:
            steps.append(f"Dropped seniority filter ('{plan.seniority}')")
            plan.seniority = None
        if plan.date_window_days < 60:
            plan.date_window_days = 60
            steps.append("Widened date window to 60 days")
        base_role = state["resolved_request"].role
        broad_role = base_role.replace("Senior ", "").replace("Junior ", "").replace("Lead ", "").strip()
        if broad_role and broad_role not in plan.title_variants:
            plan.title_variants.append(broad_role)
            steps.append(f"Added broader title variant '{broad_role}'")
        if len(plan.title_variants) == 1:
            parts = broad_role.split()
            if len(parts) > 1:
                plan.title_variants.append(parts[-1])
                steps.append(f"Added core occupation keyword '{parts[-1]}'")
    else:
        # Retry 2: widen geography (city -> region/country), drop work-mode restriction, widen date to 90d
        if plan.work_mode != "any":
            steps.append(f"Dropped work-mode restriction ('{plan.work_mode}')")
            plan.work_mode = "any"
        if "," in plan.location:
            broader_loc = plan.location.split(",")[-1].strip()
            steps.append(f"Widened location from '{plan.location}' to '{broader_loc}'")
            plan.location = broader_loc
        elif plan.location:
            steps.append(f"Removed city filter ('{plan.location}') to search country-wide ({plan.country_code.upper()})")
            plan.location = ""
        if plan.date_window_days < 90:
            plan.date_window_days = 90
            steps.append("Widened date window to 90 days")

    plan.broaden_level = new_retry
    step_desc = f"Retry {new_retry}: " + ("; ".join(steps) if steps else "widened search parameters")

    return {
        "search_plan": plan,
        "retry_count": new_retry,
        "broadening_steps": [step_desc],
        "fetch_messages": [{"__reset__": True}],
        "tool_calls_in_round": 0,
        "nodes_visited": ["broaden_search"],
        "run_notes": [f"broaden_search: {step_desc}"],
    }
