"""LangGraph StateGraph assembly, conditional routing, and Send() parallel batching."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send

from scout.config import (
    EXTRACTION_BATCH_SIZE,
    MAX_BROADEN_RETRIES,
    MAX_CLARIFICATION_ROUNDS,
    MAX_TOOL_CALLS_PER_ROUND,
)
from scout.nodes.apply_answers import apply_answers_node
from scout.nodes.approve_plan import approve_plan_node
from scout.nodes.ask_user import ask_user_node
from scout.nodes.assess_clarity import assess_clarity_node
from scout.nodes.brief import validate_brief_node, write_brief_node
from scout.nodes.dedupe import normalise_dedupe_node
from scout.nodes.extract import extract_batch_node
from scout.nodes.fetch import fetch_agent_node, fetch_tools_node
from scout.nodes.intake import intake_node
from scout.nodes.metrics import compute_metrics_node
from scout.nodes.plan_search import plan_search_node
from scout.nodes.render import load_store_from_disk, render_outputs_node
from scout.nodes.sufficiency import broaden_search_node, check_sufficiency_node
from scout.state.models import ScoutState


def route_after_clarity(state: ScoutState) -> str:
    if state.get("status") == "failed":
        return END
    clarity = state["clarity"]
    round_num = int(state.get("clarification_round", 0))
    if clarity.is_clear or round_num >= MAX_CLARIFICATION_ROUNDS:
        return "plan_search"
    return "ask_user"


def route_after_ask_user(state: ScoutState) -> str:
    if state.get("status") == "failed":
        return END
    return "apply_answers"


def route_after_answers(state: ScoutState) -> str:
    if state.get("status") == "failed":
        return END
    round_num = int(state.get("clarification_round", 0))
    market = state["market"]
    if state.get("is_vague_answer") and round_num < MAX_CLARIFICATION_ROUNDS:
        return "assess_clarity"
    if not market.is_supported:
        return "assess_clarity"
    return "plan_search"


def route_after_plan(state: ScoutState) -> str:
    if state.get("review_plan"):
        return "approve_plan"
    return "fetch_agent"


def route_after_approval(state: ScoutState) -> str:
    if state.get("status") == "failed" or state.get("plan_approved") is False:
        return END
    return "fetch_agent"


def route_after_fetch_agent(state: ScoutState) -> str:
    messages = state.get("fetch_messages") or []
    last_msg = messages[-1] if messages else None
    tool_calls = getattr(last_msg, "tool_calls", None) or []
    calls_used = int(state.get("tool_calls_in_round", 0))
    if tool_calls and calls_used < MAX_TOOL_CALLS_PER_ROUND:
        return "fetch_tools"
    return "normalise_dedupe"


def dispatch_extraction_batches(state: ScoutState) -> list[Send] | str:
    """Fan out unextracted postings via LangGraph Send(); bypass safely when empty."""
    unextracted = state.get("unextracted_postings") or []
    if not unextracted:
        return "check_sufficiency"

    resolved = state["resolved_request"]
    sends: list[Send] = []
    for idx, start in enumerate(range(0, len(unextracted), EXTRACTION_BATCH_SIZE)):
        chunk = unextracted[start : start + EXTRACTION_BATCH_SIZE]
        sends.append(
            Send(
                "extract_batch",
                {
                    "batch_index": idx,
                    "batch_postings": chunk,
                    "resolved_request": resolved,
                },
            )
        )
    return sends


def route_after_sufficiency(state: ScoutState) -> str:
    suff = state["sufficiency"]
    retry_count = int(state.get("retry_count", 0))
    if suff.enough:
        return "compute_metrics"
    if retry_count < MAX_BROADEN_RETRIES:
        return "broaden_search"
    return "compute_metrics"


def route_after_validate(state: ScoutState) -> str:
    if state.get("brief_needs_rewrite") and int(state.get("brief_rewrite_count", 0)) < 1:
        return "write_brief"
    return "render_outputs"


def build_graph(
    *,
    checkpointer: MemorySaver | None = None,
    store: BaseStore | None = None,
    llm_override: Any | None = None,
    output_dir: Path | None = None,
) -> tuple[Any, MemorySaver, InMemoryStore]:
    """Assemble and compile the 16-node Talent Market Scout StateGraph."""
    if checkpointer is None:
        serde = JsonPlusSerializer(
            allowed_msgpack_modules=[
                ("scout.schemas.brief", "RawRequest"),
                ("scout.schemas.brief", "MarketInfo"),
                ("scout.schemas.brief", "ResolvedRequest"),
                ("scout.schemas.brief", "Posting"),
                ("scout.schemas.brief", "DedupeStats"),
                ("scout.schemas.brief", "Metrics"),
                ("scout.schemas.brief", "MarketBrief"),
                ("scout.schemas.brief", "EmployerStat"),
                ("scout.schemas.brief", "SkillStat"),
                ("scout.schemas.brief", "TitleStat"),
                ("scout.schemas.brief", "CSMSignals"),
                ("scout.schemas.brief", "Insight"),
                ("scout.schemas.brief", "Recommendation"),
                ("scout.schemas.brief", "HiringOutlook"),
                ("scout.schemas.brief", "RunNotes"),
                ("scout.schemas.llm", "ClarityVerdict"),
                ("scout.schemas.llm", "ClarifyingQuestion"),
                ("scout.schemas.llm", "SearchPlan"),
                ("scout.schemas.llm", "Extraction"),
                ("scout.schemas.llm", "SufficiencyResult"),
                ("scout.schemas.llm", "BriefDraft"),
                ("scout.schemas.llm", "BriefInsightDraft"),
            ]
        )
        cp = MemorySaver(serde=serde)
    else:
        cp = checkpointer
    st = store if store is not None else InMemoryStore()
    if store is None and isinstance(st, InMemoryStore):
        load_store_from_disk(st)

    builder = StateGraph(ScoutState)

    builder.add_node("intake", partial(intake_node, store=st))
    builder.add_node("assess_clarity", partial(assess_clarity_node, llm_override=llm_override))
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("apply_answers", partial(apply_answers_node, llm_override=llm_override))
    builder.add_node("plan_search", partial(plan_search_node, llm_override=llm_override))
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch_agent", partial(fetch_agent_node, llm_override=llm_override))
    builder.add_node("fetch_tools", fetch_tools_node)
    builder.add_node("normalise_dedupe", normalise_dedupe_node)
    builder.add_node("extract_batch", partial(extract_batch_node, llm_override=llm_override))
    builder.add_node("check_sufficiency", check_sufficiency_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("compute_metrics", compute_metrics_node)
    builder.add_node("write_brief", partial(write_brief_node, llm_override=llm_override))
    builder.add_node("validate_brief", validate_brief_node)
    builder.add_node("render_outputs", partial(render_outputs_node, store=st, output_dir=output_dir))

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_clarity")

    builder.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {"ask_user": "ask_user", "plan_search": "plan_search", END: END},
    )
    builder.add_conditional_edges(
        "ask_user",
        route_after_ask_user,
        {"apply_answers": "apply_answers", END: END},
    )
    builder.add_conditional_edges(
        "apply_answers",
        route_after_answers,
        {"assess_clarity": "assess_clarity", "plan_search": "plan_search", END: END},
    )
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch_agent": "fetch_agent"},
    )
    builder.add_conditional_edges(
        "approve_plan",
        route_after_approval,
        {"fetch_agent": "fetch_agent", END: END},
    )
    builder.add_conditional_edges(
        "fetch_agent",
        route_after_fetch_agent,
        {"fetch_tools": "fetch_tools", "normalise_dedupe": "normalise_dedupe"},
    )
    builder.add_edge("fetch_tools", "fetch_agent")
    builder.add_conditional_edges(
        "normalise_dedupe",
        dispatch_extraction_batches,
        ["extract_batch", "check_sufficiency"],
    )
    builder.add_edge("extract_batch", "check_sufficiency")
    builder.add_conditional_edges(
        "check_sufficiency",
        route_after_sufficiency,
        {"broaden_search": "broaden_search", "compute_metrics": "compute_metrics"},
    )
    builder.add_edge("broaden_search", "fetch_agent")
    builder.add_edge("compute_metrics", "write_brief")
    builder.add_edge("write_brief", "validate_brief")
    builder.add_conditional_edges(
        "validate_brief",
        route_after_validate,
        {"write_brief": "write_brief", "render_outputs": "render_outputs"},
    )
    builder.add_edge("render_outputs", END)

    compiled = builder.compile(checkpointer=cp, store=st)
    return compiled, cp, st  # type: ignore[return-value]


def export_mermaid_diagram() -> str:
    """Return a Mermaid diagram of the compiled StateGraph."""
    graph, _, _ = build_graph()
    return graph.get_graph().draw_mermaid()
