"""End-to-end graph tests with stubbed LLM and offline fixtures (T6, T8, T9, T10, T12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.graph import build_graph, export_mermaid_diagram
from scout.nodes.brief import build_placeholder_map, find_validation_errors
from scout.nodes.llm_client import invoke_structured_with_fallback
from scout.schemas import (
    AnswerMergeOutput,
    BatchExtractionOutput,
    BriefDraft,
    BriefInsightDraft,
    ClarifyingQuestion,
    ClarityVerdict,
    Extraction,
    Metrics,
    Posting,
    RawRequest,
    SearchPlan,
)
from scout.tools import clear_replay_override, set_replay_override


class StubStructuredRunnable:
    def __init__(self, schema: type, handler):
        self.schema = schema
        self.handler = handler

    def invoke(self, messages: list[Any]) -> Any:
        # Pass only HumanMessage content so system prompt examples don't trigger test stubs
        human_msgs = [getattr(m, "content", str(m)) for m in messages[1:]] if len(messages) > 1 else [getattr(messages[0], "content", str(messages[0]))]
        return self.handler(self.schema, "\n".join(human_msgs))


class StubBoundToolRunnable:
    def __init__(self, handler):
        self.handler = handler

    def invoke(self, messages: list[Any]) -> AIMessage:
        return self.handler(messages)


class StubLLM:
    """Deterministic LLM stub supporting with_structured_output and bind_tools."""

    def __init__(self, structured_handler, tool_handler=None):
        self.structured_handler = structured_handler
        self.tool_handler = tool_handler or self._default_tool_handler

    def with_structured_output(self, schema: type, include_raw: bool = False):
        return StubStructuredRunnable(schema, self.structured_handler)

    def bind_tools(self, tools):
        return StubBoundToolRunnable(self.tool_handler)

    @staticmethod
    def _default_tool_handler(messages: list[Any]) -> AIMessage:
        # Call search_adzuna_jobs once on initial HumanMessage, then stop
        last = messages[-1]
        if last.__class__.__name__ == "ToolMessage":
            return AIMessage(content="Fetched postings successfully.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "search_adzuna_jobs",
                    "args": {"country": "in", "what": "Data Analyst", "where": "Bangalore", "page": 1},
                }
            ],
        )


def _default_structured(schema: type, text: str) -> Any:
    if schema is ClarityVerdict:
        if "Role: Engineer" in text and "Texas" in text:
            return ClarityVerdict(
                is_clear=False,
                ambiguities=["Generic 'Engineer' title", "State-wide 'Texas' scope"],
                questions=[
                    ClarifyingQuestion(id="role_discipline", question="Which engineering discipline?", options=["Software Engineer", "Civil Engineer"]),
                    ClarifyingQuestion(id="city_scope", question="Statewide or a specific city?", options=["Austin, TX", "All of Texas"]),
                ],
                reason="Role and location are both broad.",
            )
        return ClarityVerdict(is_clear=True, reason="Specific role and city.")

    if schema is AnswerMergeOutput:
        if "atlantis" in text.lower() or "nowhere" in text.lower():
            return AnswerMergeOutput(
                resolved_role="Data Analyst",
                resolved_location="Atlantis",
                is_vague_answer=False,
                assumptions=["User provided unmapped location."],
            )
        if "anything" in text.lower():
            return AnswerMergeOutput(
                resolved_role="Engineer",
                resolved_location="Texas",
                is_vague_answer=True,
                follow_up_hint="Pick Software, Civil, or Mechanical.",
                assumptions=["Kept broad Engineer pending clarification."],
            )
        return AnswerMergeOutput(
            resolved_role="Software Engineer",
            resolved_location="Austin, TX",
            is_vague_answer=False,
            assumptions=["Narrowed to Software Engineer in Austin, TX."],
        )

    if schema is SearchPlan:
        return SearchPlan(
            title_variants=["Data Analyst", "Business Data Analyst", "Reporting Analyst"],
            location="Bangalore",
            country_code="in",
            date_window_days=30,
            target_postings=200,
        )

    if schema is BatchExtractionOutput:
        marker = "<UNTRUSTED_POSTING_DATA>\n"
        payload = text.split(marker, 1)[1].split("\n</UNTRUSTED_POSTING_DATA>", 1)[0]
        rows = json.loads(payload)
        items = [
            Extraction(
                posting_id=r["posting_id"],
                relevant=True,
                reason="Matches target role.",
                skills=["SQL", "Python", "Excel", "Power BI"],
                seniority="mid",
                work_mode="onsite",
            )
            for r in rows
        ]
        return BatchExtractionOutput(items=items)

    if schema is BriefDraft:
        return BriefDraft(
            summary_template="Market for {role} in {location} has {relevant_count} relevant postings from {distinct_employers} employers, with B2B SaaS skills led by {top_skills_list}.",
            insights=[
                BriefInsightDraft(id="demand_volume", category="demand", metric_key="relevant_count", statement_template="Volume stands at {relevant_count} postings ({within_7d_pct} within 7 days)."),
                BriefInsightDraft(id="compensation_band", category="compensation", metric_key="salary_band", statement_template="Pay spans {salary_band_text} across {disclosed_salary_count} disclosed roles."),
                BriefInsightDraft(id="top_skills", category="skills", metric_key="top_skills", statement_template="Lead JD with Python 3 and {top_skill_1} and {top_skill_2}."),
            ],
            jd_next_step="Lead with {suggested_title} and highlight {top_skills_list}.",
            csm_campaign_note="Standardise title to {suggested_title} and publish pay band {salary_band_text}.",
            outlook_reason_template="Outlook is {outlook_label} given {relevant_count} postings across {distinct_employers} employers.",
        )
    raise AssertionError(f"Unexpected schema {schema}")


def test_clear_request_skips_pause_and_writes_artifacts(tmp_path: Path):
    graph, _, _ = build_graph(llm_override=StubLLM(_default_structured), output_dir=tmp_path)
    tokens = set_replay_override(replay=True)
    try:
        res = graph.invoke(
            {"user_id": "u1", "request": RawRequest(role="Data Analyst", location="Bangalore")},
            config={"configurable": {"thread_id": "t_clear"}},
        )
    finally:
        clear_replay_override(tokens)

    assert "__interrupt__" not in res
    assert res["status"] == "completed"
    assert "ask_user" not in res["nodes_visited"]
    assert res["brief"].metrics.relevant_count == 44
    assert (tmp_path / "brief.json").exists()
    assert (tmp_path / "brief.md").exists()
    assert (tmp_path / "evidence.json").exists()
    assert not (tmp_path / "questions.md").exists()


def test_ambiguous_request_pauses_and_resumes_on_same_thread(tmp_path: Path):
    graph, _, _ = build_graph(llm_override=StubLLM(_default_structured), output_dir=tmp_path)
    cfg = {"configurable": {"thread_id": "t_ambig"}}
    tokens = set_replay_override(replay=True)
    try:
        paused = graph.invoke(
            {"user_id": "u2", "request": RawRequest(role="Engineer", location="Texas")},
            config=cfg,
        )
        assert "__interrupt__" in paused
        payload = paused["__interrupt__"][0].value
        assert payload["type"] == "clarification"
        assert len(payload["questions"]) == 2

        resumed = graph.invoke(
            Command(resume={"role_discipline": "Software Engineer", "city_scope": "Austin, TX"}),
            config=cfg,
        )
    finally:
        clear_replay_override(tokens)

    assert "__interrupt__" not in resumed
    assert resumed["status"] == "completed"
    assert resumed["resolved_request"].role == "Software Engineer"
    assert (tmp_path / "questions.md").exists()


def test_vague_answer_reprompts_once_then_logs_assumption(tmp_path: Path):
    graph, _, _ = build_graph(llm_override=StubLLM(_default_structured), output_dir=tmp_path)
    cfg = {"configurable": {"thread_id": "t_vague"}}
    tokens = set_replay_override(replay=True)
    try:
        p1 = graph.invoke(
            {"user_id": "u3", "request": RawRequest(role="Engineer", location="Texas")},
            config=cfg,
        )
        assert "__interrupt__" in p1

        # Round 1 vague answer -> loops back to assess_clarity -> ask_user again
        p2 = graph.invoke(Command(resume={"role_discipline": "anything", "city_scope": "anything"}), config=cfg)
        assert "__interrupt__" in p2

        # Round 2 still vague -> proceeds with logged assumption
        done = graph.invoke(Command(resume={"role_discipline": "anything", "city_scope": "anything"}), config=cfg)
    finally:
        clear_replay_override(tokens)

    assert "__interrupt__" not in done
    assert done["clarification_round"] == 2
    assert any("2 rounds" in a for a in done["resolved_request"].assumptions)


def test_unsupported_location_stops_cleanly_after_cap(tmp_path: Path):
    graph, _, _ = build_graph(llm_override=StubLLM(_default_structured), output_dir=tmp_path)
    cfg = {"configurable": {"thread_id": "t_unsupp"}}
    p1 = graph.invoke(
        {"user_id": "u4", "request": RawRequest(role="Data Analyst", location="Atlantis")},
        config=cfg,
    )
    assert "__interrupt__" in p1
    p2 = graph.invoke(Command(resume={"target_location": "anything"}), config=cfg)
    assert "__interrupt__" in p2
    done = graph.invoke(Command(resume={"target_location": "still nowhere"}), config=cfg)
    assert done["status"] == "failed"
    assert "Supported markets" in done["error_message"]


def test_optional_plan_approval_pause_honours_edits(tmp_path: Path):
    graph, _, _ = build_graph(llm_override=StubLLM(_default_structured), output_dir=tmp_path)
    cfg = {"configurable": {"thread_id": "t_plan"}}
    tokens = set_replay_override(replay=True)
    try:
        paused = graph.invoke(
            {"user_id": "u5", "review_plan": True, "request": RawRequest(role="Data Analyst", location="Bangalore")},
            config=cfg,
        )
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["type"] == "plan_approval"

        done = graph.invoke(
            Command(resume={"approved": True, "search_plan": {"location": "Bengaluru"}}),
            config=cfg,
        )
    finally:
        clear_replay_override(tokens)

    assert done["search_plan"].location == "Bengaluru"
    assert done["plan_approved"] is True


def test_broaden_loop_caps_at_two_retries_and_proceeds(tmp_path: Path):
    def niche_structured(schema: type, text: str) -> Any:
        if schema is BatchExtractionOutput:
            # Mark all postings irrelevant so relevant_count == 0 -> triggers broaden_search twice
            marker = "<UNTRUSTED_POSTING_DATA>\n"
            payload = text.split(marker, 1)[1].split("\n</UNTRUSTED_POSTING_DATA>", 1)[0]
            rows = json.loads(payload)
            return BatchExtractionOutput(
                items=[Extraction(posting_id=r["posting_id"], relevant=False, reason="niche mismatch") for r in rows]
            )
        return _default_structured(schema, text)

    graph, _, _ = build_graph(llm_override=StubLLM(niche_structured), output_dir=tmp_path)
    tokens = set_replay_override(replay=True)
    try:
        done = graph.invoke(
            {"user_id": "u6", "request": RawRequest(role="Quantum Weaver", location="Bangalore")},
            config={"configurable": {"thread_id": "t_niche"}},
        )
    finally:
        clear_replay_override(tokens)

    assert done["retry_count"] == 2
    assert len(done["broadening_steps"]) == 2
    assert done["brief"].hiring_outlook.label == "Favourable"
    assert done["brief"].metrics.relevant_count == 0


def test_large_250_postings_send_fanout_and_batch_failure_skip(tmp_path: Path):
    # Generate 250 distinct postings in tool response -> 7 Send batches of 40 (last has 10)
    def large_tool_handler(messages: list[Any]) -> AIMessage:
        if messages[-1].__class__.__name__ == "ToolMessage":
            return AIMessage(content="Done fetching large batch.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_large",
                    "name": "search_adzuna_jobs",
                    "args": {"country": "in", "what": "Data Analyst", "where": "Bangalore", "page": 1},
                }
            ],
        )

    # Monkeypatch search_adzuna_jobs output via monkeypatch isn't even needed if we simulate 250 unique postings via 6 calls,
    # OR let's feed 250 synthetic postings directly via a stub tool handler returning 6 distinct tool calls!
    call_counter = {"n": 0}

    def multi_call_tool_handler(messages: list[Any]) -> AIMessage:
        if messages[-1].__class__.__name__ == "ToolMessage" and call_counter["n"] >= 6:
            return AIMessage(content="Done.")
        call_counter["n"] += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"c_{call_counter['n']}",
                    "name": "search_adzuna_jobs",
                    "args": {"country": "in", "what": "Data Analyst", "where": "Bangalore", "page": call_counter["n"]},
                }
            ],
        )

    def flaky_batch_structured(schema: type, text: str) -> Any:
        if schema is BatchExtractionOutput and "id_240" in text:
            raise RuntimeError("Simulated hard batch LLM failure")
        return _default_structured(schema, text)

    # Test Send dispatch directly on 250 postings (6 full batches + 1 partial = 7 Send workers)
    from scout.graph.builder import dispatch_extraction_batches
    from scout.schemas import ResolvedRequest
    from scout.nodes.extract import extract_batch_node

    postings_250 = [Posting(id=f"id_{i}", title="Data Analyst", company=f"Co{i}", location="Bangalore", description="SQL Python") for i in range(250)]
    sends = dispatch_extraction_batches(
        {
            "unextracted_postings": postings_250,
            "resolved_request": ResolvedRequest(role="Data Analyst", location="Bangalore", country_code="in"),
        }
    )
    assert isinstance(sends, list)
    assert len(sends) == 7  # ceil(250 / 40) = 7 parallel Send workers!

    # Run last batch (contains id_240) and verify graceful skip into failed_batches
    res_fail = extract_batch_node(sends[-1].arg, llm_override=StubLLM(flaky_batch_structured))
    assert len(res_fail["failed_batches"]) == 1
    assert "batch_6" in res_fail["failed_batches"][0]

    # Empty unextracted bypasses Send cleanly
    assert dispatch_extraction_batches({"unextracted_postings": []}) == "check_sufficiency"


def test_validator_rejects_ungrounded_digit_and_allows_python3_b2b(tmp_path: Path):
    metrics = Metrics(relevant_count=35, distinct_employers=12, suggested_title="Data Analyst")
    pmap = build_placeholder_map(metrics, "Data Analyst", "Bangalore")

    bad_errs = find_validation_errors("There are 999 openings right now.", set(pmap.keys()), set())
    assert len(bad_errs) == 1

    good_errs = find_validation_errors(
        "B2B SaaS roles require Python 3 and AWS S3 across {relevant_count} postings.",
        set(pmap.keys()),
        set(),
    )
    assert good_errs == []


def test_structured_fallback_triggers_on_primary_malformed_output():
    class FlakyPrimary:
        def with_structured_output(self, schema, include_raw=False):
            class _R:
                def invoke(self, _msgs):
                    raise ValueError("Malformed JSON from primary")
            return _R()

    # Use invoke_structured_with_fallback with explicit fallback check via monkeypatching make_chat_model
    import scout.nodes.llm_client as lc

    orig = lc.make_chat_model

    def fake_make(spec: str):
        if spec.startswith("gemini"):
            return FlakyPrimary()
        return StubLLM(_default_structured)

    lc.make_chat_model = fake_make
    try:
        res, _, notes = invoke_structured_with_fallback(
            ClarityVerdict, "sys", "Role: Data Analyst, Location: Bangalore", max_schema_retries=1
        )
    finally:
        lc.make_chat_model = orig

    assert res.is_clear is True
    assert any("switching to fallback" in n for n in notes)


def test_long_term_store_remembers_currency_across_runs(tmp_path: Path):
    store = InMemoryStore()
    cp = MemorySaver()
    graph, _, _ = build_graph(checkpointer=cp, store=store, llm_override=StubLLM(_default_structured), output_dir=tmp_path)

    tokens = set_replay_override(replay=True)
    try:
        # Run 1 explicitly requests USD -> persisted in Store for user_id="csm_anup"
        r1 = graph.invoke(
            {"user_id": "csm_anup", "request": RawRequest(role="Data Analyst", location="Bangalore", currency="USD")},
            config={"configurable": {"thread_id": "t_mem_1"}},
        )
        assert r1["brief"].metrics.salary_currency == "USD"

        # Run 2 omits currency -> recalled from Store automatically
        r2 = graph.invoke(
            {"user_id": "csm_anup", "request": RawRequest(role="Data Analyst", location="Bangalore")},
            config={"configurable": {"thread_id": "t_mem_2"}},
        )
    finally:
        clear_replay_override(tokens)

    assert r2["preferences_applied"].get("currency") == "USD"
    assert r2["brief"].metrics.salary_currency == "USD"


def test_mermaid_diagram_exports():
    diagram = export_mermaid_diagram()
    assert "assess_clarity" in diagram
    assert "ask_user" in diagram
    assert "extract_batch" in diagram


def test_full_graph_264_postings_end_to_end_via_send(tmp_path: Path, monkeypatch):
    import httpx

    monkeypatch.setenv("ADZUNA_APP_ID", "dummy_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "dummy_key")
    call_i = {"n": 0}

    def large_tool_handler(messages: list[Any]) -> AIMessage:
        if messages[-1].__class__.__name__ == "ToolMessage" and call_i["n"] >= 6:
            return AIMessage(content="Fetched 264 postings across 6 pages.")
        call_i["n"] += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"call_large_{call_i['n']}",
                    "name": "search_adzuna_jobs",
                    "args": {"country": "in", "what": "Data Analyst", "where": "Bangalore", "page": call_i["n"]},
                }
            ],
        )

    def mock_adzuna(req: httpx.Request) -> httpx.Response:
        page = int(str(req.url).split("/search/")[1].split("?")[0])
        start = (page - 1) * 50
        results = [
            {
                "id": str(20000 + start + idx),
                "title": f"Data Analyst ({['Core', 'BI', 'Product', 'Growth', 'Ops', 'Risk'][idx % 6]})",
                "company": {"display_name": f"Employer_{start + idx}"},
                "location": {"display_name": "Bangalore, Karnataka"},
                "created": "2026-12-10T10:00:00Z",
                "salary_min": 800000 + ((start + idx) % 5) * 100000,
                "salary_max": 1200000 + ((start + idx) % 5) * 100000,
                "salary_is_predicted": "0",
                "description": "Data Analyst role needing SQL, Python, Power BI, Excel, and Tableau.",
                "redirect_url": f"https://adzuna.in/details/{20000 + start + idx}",
            }
            for idx in range(44)
        ]
        return httpx.Response(200, json={"count": 1500, "results": results})

    client = httpx.Client(transport=httpx.MockTransport(mock_adzuna))
    tokens = set_replay_override(replay=False, client=client)
    try:
        graph, _, _ = build_graph(
            llm_override=StubLLM(_default_structured, tool_handler=large_tool_handler),
            output_dir=tmp_path,
        )
        res = graph.invoke(
            {
                "user_id": "stress",
                "request": RawRequest(role="Data Analyst", location="Bangalore", target_postings=260),
            },
            config={"configurable": {"thread_id": "t_stress_264"}},
        )
    finally:
        clear_replay_override(tokens)
        client.close()

    assert res["status"] == "completed"
    assert res["brief"].metrics.postings_analysed == 264
    assert len([n for n in res["nodes_visited"] if n.startswith("extract_batch_")]) == 7
    assert res["brief"].hiring_outlook.label in ("Competitive", "Hard to fill")


def test_broaden_retry_executes_fresh_fetch_calls_even_when_target_met_in_round_1(tmp_path: Path):
    import httpx

    monkeypatch_vals = {"ADZUNA_APP_ID": "dummy", "ADZUNA_APP_KEY": "dummy"}
    import os
    old_env = {k: os.environ.get(k) for k in monkeypatch_vals}
    os.environ.update(monkeypatch_vals)

    pages_seen: list[int] = []

    def one_call_per_round_tool(messages: list[Any]) -> AIMessage:
        if messages[-1].__class__.__name__ == "ToolMessage":
            return AIMessage(content="Round fetch complete.")
        round_page = len(pages_seen) + 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"r_{round_page}",
                    "name": "search_adzuna_jobs",
                    "args": {"country": "in", "what": "Niche Analyst", "where": "Bangalore", "page": round_page},
                }
            ],
        )

    def mock_adzuna(req: httpx.Request) -> httpx.Response:
        page = int(str(req.url).split("/search/")[1].split("?")[0])
        pages_seen.append(page)
        # Return 12 postings per round, only 4 relevant -> round 1 has 4 (<20), round 2 has 8 (<20), round 3 has 12 (<20)
        results = [
            {
                "id": f"niche_{page}_{i}",
                "title": "Niche Analyst" if i < 4 else "Store Clerk",
                "company": {"display_name": f"Co_{page}_{i}"},
                "location": {"display_name": "Bangalore"},
                "description": "SQL analytics" if i < 4 else "retail store",
                "redirect_url": f"https://adzuna.in/details/niche_{page}_{i}",
            }
            for i in range(12)
        ]
        return httpx.Response(200, json={"count": 30, "results": results})

    def niche_rel_structured(schema: type, text: str) -> Any:
        if schema is BatchExtractionOutput:
            marker = "<UNTRUSTED_POSTING_DATA>\n"
            payload = text.split(marker, 1)[1].split("\n</UNTRUSTED_POSTING_DATA>", 1)[0]
            rows = json.loads(payload)
            return BatchExtractionOutput(
                items=[
                    Extraction(
                        posting_id=r["posting_id"],
                        relevant=("Niche Analyst" in r["title"]),
                        reason="match" if "Niche Analyst" in r["title"] else "off-role",
                        skills=["SQL"] if "Niche Analyst" in r["title"] else [],
                    )
                    for r in rows
                ]
            )
        return _default_structured(schema, text)

    client = httpx.Client(transport=httpx.MockTransport(mock_adzuna))
    tokens = set_replay_override(replay=False, client=client)
    try:
        graph, _, _ = build_graph(
            llm_override=StubLLM(niche_rel_structured, tool_handler=one_call_per_round_tool),
            output_dir=tmp_path,
        )
        res = graph.invoke(
            {"user_id": "niche", "request": RawRequest(role="Niche Analyst", location="Bangalore", target_postings=12)},
            config={"configurable": {"thread_id": "t_broaden_rounds"}},
        )
    finally:
        clear_replay_override(tokens)
        client.close()
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # Must have fetched across initial + 2 broaden retries = 3 distinct rounds
    assert pages_seen == [1, 2, 3]
    assert res["retry_count"] == 2
    assert res["brief"].metrics.relevant_count == 12
    assert res["status"] == "completed_partial"


def test_validate_brief_triggers_rewrite_on_ungrounded_digit_in_graph(tmp_path: Path):
    attempts = {"n": 0}

    def bad_then_good_structured(schema: type, text: str) -> Any:
        if schema is BriefDraft:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return BriefDraft(
                    summary_template="There are 999 fake openings in {location}.",
                    insights=[
                        BriefInsightDraft(id="d", category="demand", metric_key="relevant_count", statement_template="{relevant_count} roles."),
                        BriefInsightDraft(id="c", category="compensation", metric_key="salary_band", statement_template="{salary_band_text}."),
                        BriefInsightDraft(id="s", category="skills", metric_key="top_skills", statement_template="{top_skill_1}."),
                    ],
                    jd_next_step="Lead with {suggested_title}.",
                    csm_campaign_note="Use {suggested_title}.",
                    outlook_reason_template="{outlook_label} market.",
                )
        return _default_structured(schema, text)

    graph, _, _ = build_graph(llm_override=StubLLM(bad_then_good_structured), output_dir=tmp_path)
    tokens = set_replay_override(replay=True)
    try:
        res = graph.invoke(
            {"user_id": "val", "request": RawRequest(role="Data Analyst", location="Bangalore")},
            config={"configurable": {"thread_id": "t_val_rewrite"}},
        )
    finally:
        clear_replay_override(tokens)

    assert attempts["n"] == 2
    assert "999" not in res["brief"].summary
    assert res["brief_rewrite_count"] == 1


def test_streamlit_app_imports_and_compiles():
    import importlib.util

    spec = importlib.util.spec_from_file_location("streamlit_app", Path("app/streamlit_app.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    g, cp, st_store = mod.get_scout_runtime()
    assert g is not None and cp is not None and st_store is not None


def test_caveat_placeholders_are_rendered(tmp_path: Path):
    def caveat_structured(schema: type, text: str) -> Any:
        if schema is BriefDraft:
            return BriefDraft(
                summary_template="Market for {role} in {location} has {relevant_count} relevant roles.",
                insights=[
                    BriefInsightDraft(
                        id="c",
                        category="compensation",
                        metric_key="salary_band",
                        statement_template="Pay spans {salary_band_text}.",
                        caveat="Disclosure rate is {salary_disclosure_rate_pct}.",
                    ),
                    BriefInsightDraft(id="d", category="demand", metric_key="relevant_count", statement_template="{relevant_count} roles."),
                    BriefInsightDraft(id="s", category="skills", metric_key="top_skills", statement_template="{top_skill_1}."),
                ],
                jd_next_step="Lead with {suggested_title}.",
                csm_campaign_note="Use {suggested_title}.",
                outlook_reason_template="{outlook_label} market.",
            )
        return _default_structured(schema, text)

    graph, _, _ = build_graph(llm_override=StubLLM(caveat_structured), output_dir=tmp_path)
    tokens = set_replay_override(replay=True)
    try:
        res = graph.invoke(
            {"user_id": "cav", "request": RawRequest(role="Data Analyst", location="Bangalore")},
            config={"configurable": {"thread_id": "t_caveat"}},
        )
    finally:
        clear_replay_override(tokens)

    comp = next(i for i in res["brief"].insights if i.id == "c")
    assert comp.caveat is not None
    assert "{" not in comp.caveat
    assert "%" in comp.caveat

