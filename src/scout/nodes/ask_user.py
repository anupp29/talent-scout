"""Node 3: ask_user — pure interrupt() node with zero side effects."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from scout.state.models import ScoutState


def ask_user_node(state: ScoutState) -> dict[str, Any]:
    """Pause the graph cleanly using interrupt() and return user answers upon Command(resume=...)."""
    clarity = state["clarity"]
    payload = {
        "type": "clarification",
        "round": int(state.get("clarification_round", 0)) + 1,
        "reason": clarity.reason,
        "questions": [q.model_dump() for q in clarity.questions],
    }
    resume_value = interrupt(payload)

    if isinstance(resume_value, dict) and resume_value.get("cancel"):
        return {
            "status": "failed",
            "error_message": "Run cancelled by user during clarification.",
            "nodes_visited": ["ask_user"],
            "run_notes": ["ask_user: run cancelled by user at clarification pause."],
        }

    answers = resume_value if isinstance(resume_value, dict) else {"response": str(resume_value)}
    return {
        "pending_answers": answers,
        "status": "running",
        "nodes_visited": ["ask_user"],
        "run_notes": [f"ask_user: resumed with {len(answers)} answer(s)."],
    }
