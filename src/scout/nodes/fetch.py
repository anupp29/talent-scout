"""Nodes 7 & 8: fetch_agent + fetch_tools (bounded LangChain @tool loop)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from scout.config import FALLBACK_MODEL, MAX_POSTINGS_CAP, MAX_TOOL_CALLS_PER_ROUND, PRIMARY_MODEL
from scout.nodes.llm_client import _extract_usage, make_chat_model
from scout.prompts.templates import FETCH_AGENT_SYSTEM_PROMPT
from scout.schemas.brief import Posting
from scout.state.models import ScoutState
from scout.tools.jobs import ALL_JOB_TOOLS

_TOOL_BY_NAME = {t.name: t for t in ALL_JOB_TOOLS}


def fetch_agent_node(state: ScoutState, *, llm_override: Any | None = None) -> dict[str, Any]:
    """Model decides which job-search tool calls to invoke within strict call & cap budgets."""
    plan = state["search_plan"]
    raw_postings = list(state.get("raw_postings") or [])
    raw_count = len(raw_postings)
    current_round = int(state.get("retry_count", 0)) + 1
    round_raw_count = sum(1 for p in raw_postings if p.fetch_round == current_round)
    calls_used = int(state.get("tool_calls_in_round", 0))
    messages = list(state.get("fetch_messages") or [])

    # Enforce hard stop budgets in code before invoking model (using current round count so broaden retries still run)
    if calls_used >= MAX_TOOL_CALLS_PER_ROUND or raw_count >= MAX_POSTINGS_CAP or round_raw_count >= plan.target_postings:
        stop_msg = AIMessage(
            content=(
                f"Fetch round {current_round} complete (round_postings={round_raw_count}, total_raw={raw_count}, tool_calls_in_round={calls_used})."
            )
        )
        return {
            "fetch_messages": [stop_msg],
            "nodes_visited": ["fetch_agent"],
            "run_notes": [
                f"fetch_agent: stopping round {current_round} (round_raw={round_raw_count}, total_raw={raw_count}, calls_used={calls_used})."
            ],
        }

    # If user already routed to public_fallback during clarification, guide tool choice cleanly
    preferred_source = state.get("data_source") or "adzuna"

    if not messages:
        prompt = (
            f"SearchPlan:\n{json.dumps(plan.model_dump(), indent=2)}\n\n"
            f"Current raw_postings collected: {raw_count}\n"
            f"Remaining tool call budget this round: {MAX_TOOL_CALLS_PER_ROUND - calls_used}\n"
            f"Preferred source: {preferred_source}\n"
            "Call the appropriate tool(s) now to collect postings up to target_postings."
        )
        messages = [SystemMessage(content=FETCH_AGENT_SYSTEM_PROMPT), HumanMessage(content=prompt)]

    notes: list[str] = []
    if llm_override is not None:
        ai_msg = llm_override.bind_tools(ALL_JOB_TOOLS).invoke(messages)
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0, "llm_calls": 1}
    else:
        try:
            ai_msg = make_chat_model(PRIMARY_MODEL).bind_tools(ALL_JOB_TOOLS).invoke(messages)
            usage = _extract_usage(ai_msg, PRIMARY_MODEL)
        except Exception as exc:
            notes.append(f"fetch_agent: {PRIMARY_MODEL} failed ({str(exc)[:100]}); falling back to {FALLBACK_MODEL}.")
            ai_msg = make_chat_model(FALLBACK_MODEL).bind_tools(ALL_JOB_TOOLS).invoke(messages)
            usage = _extract_usage(ai_msg, FALLBACK_MODEL)

    # Ensure outgoing fetch_messages stores the prompt messages on first turn + AI response
    out_msgs = messages + [ai_msg] if not state.get("fetch_messages") else [ai_msg]
    return {
        "fetch_messages": out_msgs,
        "token_usage": usage,
        "nodes_visited": ["fetch_agent"],
        "run_notes": notes,
    }


def fetch_tools_node(state: ScoutState) -> dict[str, Any]:
    """Execute tool calls from fetch_agent, store full postings, return compact ToolMessages."""
    messages = list(state.get("fetch_messages") or [])
    last_msg = messages[-1] if messages else None
    tool_calls = getattr(last_msg, "tool_calls", None) or []

    fetch_round = int(state.get("retry_count", 0)) + 1
    calls_used = int(state.get("tool_calls_in_round", 0))
    current_total = len(state.get("raw_postings") or [])
    current_source = state.get("data_source")

    new_postings: list[Posting] = []
    tool_messages: list[ToolMessage] = []
    errors: list[str] = []
    notes: list[str] = []
    api_total_matches = state.get("api_total_matches")
    detected_source = current_source

    for tc in tool_calls:
        tc_id = tc.get("id") or f"call_{calls_used}"
        name = tc.get("name", "")
        args = tc.get("args") or {}

        if calls_used >= MAX_TOOL_CALLS_PER_ROUND or current_total + len(new_postings) >= MAX_POSTINGS_CAP:
            tool_messages.append(
                ToolMessage(
                    content=json.dumps({"status": "budget_reached", "message": "Stop calling tools and finish."}),
                    tool_call_id=tc_id,
                )
            )
            continue

        # D6: Never mix public_fallback postings with Adzuna postings in the same run
        if name == "search_public_jobs" and current_source == "adzuna" and current_total > 0:
            tool_messages.append(
                ToolMessage(
                    content=json.dumps({
                        "status": "blocked_mixed_source",
                        "message": "Adzuna postings already exist for this run; do not mix public_fallback data.",
                    }),
                    tool_call_id=tc_id,
                )
            )
            continue

        tool_fn = _TOOL_BY_NAME.get(name)
        if tool_fn is None:
            err = f"Unknown tool '{name}'"
            errors.append(err)
            tool_messages.append(ToolMessage(content=json.dumps({"status": "error", "error": err}), tool_call_id=tc_id))
            continue

        calls_used += 1
        raw_out = tool_fn.invoke(args)
        payload = json.loads(raw_out) if isinstance(raw_out, str) else raw_out

        status = payload.get("status", "error")
        source = payload.get("source", "adzuna")
        if payload.get("error"):
            errors.append(f"{name}: {payload['error']}")

        if status == "ok":
            if detected_source is None:
                detected_source = source
            if payload.get("api_total_matches") is not None and api_total_matches is None:
                api_total_matches = int(payload["api_total_matches"])
            remaining_cap = MAX_POSTINGS_CAP - (current_total + len(new_postings))
            for item in (payload.get("postings") or [])[:max(0, remaining_cap)]:
                p = Posting.model_validate(item)
                p.fetch_round = fetch_round
                new_postings.append(p)
            notes.append(
                f"fetch_tools ({name}): round={fetch_round}, returned={payload.get('count_returned', 0)}, "
                f"added={len(new_postings)} cumulative_in_call."
            )
        else:
            notes.append(f"fetch_tools ({name}): status={status}, error={payload.get('error')}")

        # Return compact summary only (no full posting descriptions in fetch_messages)
        compact = {
            "status": status,
            "source": source,
            "count_returned": payload.get("count_returned", 0),
            "api_total_matches": payload.get("api_total_matches"),
            "cumulative_raw_postings": current_total + len(new_postings),
            "sample_titles": payload.get("sample_titles", [])[:3],
            "error": payload.get("error"),
            "note": payload.get("note"),
        }
        tool_messages.append(ToolMessage(content=json.dumps(compact), tool_call_id=tc_id))

    update: dict[str, Any] = {
        "fetch_messages": tool_messages,
        "tool_calls_in_round": calls_used,
        "raw_postings": new_postings,
        "fetch_errors": errors,
        "nodes_visited": ["fetch_tools"],
        "run_notes": notes,
    }
    if detected_source is not None:
        update["data_source"] = detected_source
    if api_total_matches is not None:
        update["api_total_matches"] = api_total_matches
    return update
