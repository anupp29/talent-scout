"""Node 6 (optional): approve_plan — second HITL interrupt() to review or edit SearchPlan."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from scout.schemas.llm import SearchPlan
from scout.state.models import ScoutState


def approve_plan_node(state: ScoutState) -> dict[str, Any]:
    """Pause to let the user approve, edit, or cancel the SearchPlan when review_plan=True."""
    plan = state["search_plan"]
    payload = {
        "type": "plan_approval",
        "search_plan": plan.model_dump(),
    }
    decision = interrupt(payload)

    if decision is False or (isinstance(decision, dict) and decision.get("approved") is False):
        return {
            "plan_approved": False,
            "status": "failed",
            "error_message": "Search plan cancelled by user.",
            "nodes_visited": ["approve_plan"],
            "run_notes": ["approve_plan: search plan cancelled by user."],
        }

    updated_plan = plan
    notes: list[str] = ["approve_plan: search plan approved by user."]
    if isinstance(decision, dict) and isinstance(decision.get("search_plan"), dict):
        merged_dict = plan.model_dump()
        merged_dict.update(decision["search_plan"])
        updated_plan = SearchPlan.model_validate(merged_dict)
        notes = [f"approve_plan: user edited search plan -> variants={updated_plan.title_variants}, location='{updated_plan.location}'."]

    return {
        "search_plan": updated_plan,
        "plan_approved": True,
        "status": "running",
        "nodes_visited": ["approve_plan"],
        "run_notes": notes,
    }
