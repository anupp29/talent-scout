"""Node 5: plan_search — generates SearchPlan with occupation variants and city aliases."""

from __future__ import annotations

from typing import Any

from scout.analysis.normalise import CITY_SYNONYMS
from scout.config import DEFAULT_TARGET_POSTINGS
from scout.nodes.llm_client import invoke_structured_with_fallback
from scout.prompts.templates import SEARCH_PLAN_SYSTEM_PROMPT
from scout.schemas.llm import SearchPlan
from scout.state.models import ScoutState


def _city_aliases(location: str) -> list[str]:
    low = (location or "").lower()
    aliases: list[str] = []
    for k, v in CITY_SYNONYMS.items():
        if k in low and v.title() not in aliases:
            aliases.append(v.title())
        elif v in low and k.title() not in aliases:
            aliases.append(k.title())
    return aliases


def plan_search_node(state: ScoutState, *, llm_override: Any | None = None) -> dict[str, Any]:
    """Create initial SearchPlan from resolved_request."""
    resolved = state["resolved_request"]
    raw_target = state["request"].target_postings or DEFAULT_TARGET_POSTINGS
    prompt = (
        f"Resolved role: {resolved.role}\n"
        f"Location: {resolved.location}\n"
        f"Country code: {resolved.country_code}\n"
        f"Seniority: {resolved.seniority or 'any'}\n"
        f"Work mode: {resolved.work_mode}\n"
        f"Target postings: {raw_target}\n"
    )
    plan, usage, llm_notes = invoke_structured_with_fallback(
        SearchPlan,
        SEARCH_PLAN_SYSTEM_PROMPT,
        prompt,
        llm_override=llm_override,
    )
    plan.country_code = resolved.country_code
    plan.target_postings = min(max(raw_target, 10), 400)
    plan.broaden_level = 0

    for alias in _city_aliases(resolved.location):
        if alias not in plan.location_aliases:
            plan.location_aliases.append(alias)

    notes = list(llm_notes)
    notes.append(
        f"plan_search: variants={plan.title_variants}, location='{plan.location}' "
        f"(aliases={plan.location_aliases}), target={plan.target_postings}."
    )
    return {
        "search_plan": plan,
        "fetch_messages": [{"__reset__": True}],
        "tool_calls_in_round": 0,
        "token_usage": usage,
        "nodes_visited": ["plan_search"],
        "run_notes": notes,
    }
