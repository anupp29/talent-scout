"""Minimal, resilient Streamlit UI for Talent Market Scout Agent.

Wraps MemorySaver, InMemoryStore, and the compiled StateGraph in @st.cache_resource
so Streamlit script reruns never lose paused HITL threads.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st
from langgraph.types import Command

from scout.graph import build_graph, export_mermaid_diagram
from scout.render import render_brief_markdown
from scout.schemas.brief import MarketBrief, RawRequest
from scout.tools import clear_replay_override, set_replay_override


@st.cache_resource
def get_scout_runtime():
    """Singleton graph + MemorySaver + InMemoryStore surviving Streamlit reruns."""
    return build_graph()


def _invoke_with_flags(graph, payload, config, replay: bool, record: bool):
    tokens = set_replay_override(replay=replay, record=record)
    try:
        return graph.invoke(payload, config=config)
    finally:
        clear_replay_override(tokens)


def _render_brief(result: dict) -> None:
    brief: MarketBrief = result["brief"]
    m = brief.metrics
    r = brief.recommendations
    rn = brief.run_notes

    outlook_colors = {
        "Favourable": "green",
        "Competitive": "orange",
        "Hard to fill": "red",
    }
    badge_color = outlook_colors.get(brief.hiring_outlook.label, "blue")

    st.subheader(f"Market Brief: {brief.role} — {brief.location}")
    st.markdown(
        f"**Hiring Outlook:** :{badge_color}[**{brief.hiring_outlook.label}**] — {brief.hiring_outlook.reason}"
    )
    st.info(brief.summary)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Relevant Postings", m.relevant_count, f"API matches: {m.api_total_matches or 'N/A'}")
    c2.metric(
        "Disclosed Pay Share",
        f"{round(m.salary_disclosure_rate * 100, 1)}%",
        f"{m.disclosed_salary_count} real / {m.predicted_only_salary_count} pred excl.",
    )
    c3.metric("Distinct Employers", m.distinct_employers, f"Top-3 share: {round(m.top_3_employer_share * 100, 1)}%")
    c4.metric("7-Day Velocity", f"{round(m.within_7d_share * 100, 1)}%", f"Dupes removed: {round(m.duplicate_rate * 100, 1)}%")

    st.markdown("### Evidence-Backed Insights")
    posting_map = {p.id: p for p in (result.get("postings") or [])}
    for ins in brief.insights:
        with st.container(border=True):
            st.markdown(f"**[{ins.confidence} Confidence | {ins.posting_count} postings]** {ins.statement}")
            if ins.caveat:
                st.caption(f"Caveat: {ins.caveat}")
            if ins.posting_ids:
                with st.expander(f"Trace to source postings ({len(ins.posting_ids)})"):
                    for pid in ins.posting_ids[:15]:
                        p = posting_map.get(pid)
                        if p:
                            link = f" — [link]({p.url})" if p.url else ""
                            st.markdown(f"- `{pid}` **{p.title}** at *{p.company}* ({p.location}){link}")
                        else:
                            st.markdown(f"- `{pid}`")

    st.markdown("### Recommendations (Joveo CSM & JD Strategy)")
    st.markdown(f"- **Suggested Job Title:** `{r.suggested_job_title}` (observed {r.suggested_title_posting_count} {'time' if r.suggested_title_posting_count == 1 else 'times'})")
    st.markdown(f"- **Recommended Salary Band:** {r.salary_band_text}")
    st.markdown(f"- **Top Skills to Lead With:** {', '.join(r.top_skills_to_lead_with) or 'N/A'}")
    st.markdown(f"- **CSM Campaign Takeaways:** {r.csm_campaign_takeaways}")
    st.markdown(f"- **Next Step:** {r.practical_next_step}")

    with st.expander("Run Notes, Audit Trail & Token Telemetry"):
        st.json(rn.model_dump())

    md_text = render_brief_markdown(brief)
    json_text = brief.model_dump_json(indent=2)
    evidence_obj = {
        ins.id: [
            {
                "id": pid,
                "title": posting_map[pid].title if pid in posting_map else "",
                "company": posting_map[pid].company if pid in posting_map else "",
                "url": posting_map[pid].url if pid in posting_map else "",
            }
            for pid in ins.posting_ids
        ]
        for ins in brief.insights
    }

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Download brief.md", md_text, file_name="brief.md", mime="text/markdown")
    d2.download_button("Download brief.json", json_text, file_name="brief.json", mime="application/json")
    d3.download_button(
        "Download evidence.json",
        json.dumps(evidence_obj, indent=2),
        file_name="evidence.json",
        mime="application/json",
    )
    if rn.questions_asked:
        q_lines = [f"# Clarifying Questions: {brief.role} — {brief.location}", ""]
        for q, a in zip(rn.questions_asked, rn.answers_given):
            q_lines.append(f"- **Q:** {q}\n  - **A:** {a}")
        d4.download_button(
            "Download questions.md",
            "\n".join(q_lines) + "\n",
            file_name="questions.md",
            mime="text/markdown",
        )


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout | Joveo", page_icon="🎯", layout="wide")
    st.title("Talent Market Scout Agent")
    st.caption("Human-in-the-loop LangGraph market intelligence for Joveo Customer Success Managers")

    graph, _, _ = get_scout_runtime()

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    if "graph_state" not in st.session_state:
        st.session_state.graph_state = None

    with st.sidebar:
        st.header("Run Settings")
        user_id = st.text_input("CSM User ID (LangGraph Store)", value="default_csm")
        review_plan = st.checkbox("Pause to review Search Plan before fetching", value=False)
        replay_mode = st.checkbox("Offline Replay Mode (use saved fixtures/)", value=False)
        record_mode = st.checkbox("Record live Adzuna responses to fixtures/", value=False)

        with st.expander("Graph Topology (Mermaid)"):
            st.code(export_mermaid_diagram(), language="mermaid")

    with st.form("intake_form"):
        col1, col2 = st.columns(2)
        role = col1.text_input("Role *", placeholder="e.g. Data Analyst or Engineer")
        location = col2.text_input("Location *", placeholder="e.g. Bangalore or Texas")

        col3, col4, col5 = st.columns(3)
        seniority = col3.text_input("Seniority (optional)", placeholder="e.g. Senior")
        work_mode = col4.selectbox("Work Mode", ["any", "remote", "hybrid", "onsite"])
        currency = col5.text_input("Currency override (optional)", placeholder="e.g. INR, USD")

        submitted = st.form_submit_button("Run Market Scout", type="primary")

    if submitted:
        if not role.strip() or not location.strip():
            st.error("Both Role and Location are required.")
        else:
            st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
            cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
            init_payload = {
                "user_id": user_id.strip() or "default_csm",
                "review_plan": review_plan,
                "replay_mode": replay_mode,
                "request": RawRequest(
                    role=role.strip(),
                    location=location.strip(),
                    seniority=seniority.strip() or None,
                    work_mode=work_mode,  # type: ignore[arg-type]
                    currency=currency.strip().upper() or None,
                    target_postings=50 if replay_mode else None,
                ),
            }
            with st.spinner("Running Talent Market Scout graph..."):
                st.session_state.graph_state = _invoke_with_flags(
                    graph, init_payload, cfg, replay=replay_mode, record=record_mode
                )

    result = st.session_state.graph_state
    if not result:
        return

    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}

    # Handle active HITL interrupt
    if "__interrupt__" in result:
        interrupt_obj = result["__interrupt__"][0]
        payload = interrupt_obj.value if hasattr(interrupt_obj, "value") else interrupt_obj
        kind = payload.get("type")

        if kind == "plan_approval":
            st.warning("Paused for Search Plan Review (Optional Second HITL)")
            plan = payload.get("search_plan", {})
            with st.form("plan_approval_form"):
                variants_txt = st.text_input(
                    "Title Variants (comma-separated)",
                    value=", ".join(plan.get("title_variants", [])),
                )
                edit_loc = st.text_input("Location", value=plan.get("location", ""))
                edit_days = st.number_input("Date Window (days)", min_value=1, max_value=365, value=int(plan.get("date_window_days", 30)))
                edit_target = st.number_input("Target Postings", min_value=10, max_value=400, value=int(plan.get("target_postings", 200)))
                c_ok, c_cancel = st.columns(2)
                approve_btn = c_ok.form_submit_button("Approve & Fetch", type="primary")
                cancel_btn = c_cancel.form_submit_button("Cancel Run")

            if approve_btn:
                edited_variants = [v.strip() for v in variants_txt.split(",") if v.strip()]
                resume_val = {
                    "approved": True,
                    "search_plan": {
                        "title_variants": edited_variants or plan.get("title_variants", []),
                        "location": edit_loc.strip(),
                        "date_window_days": int(edit_days),
                        "target_postings": int(edit_target),
                    },
                }
                with st.spinner("Resuming graph and fetching postings..."):
                    st.session_state.graph_state = _invoke_with_flags(
                        graph, Command(resume=resume_val), cfg, replay=replay_mode, record=record_mode
                    )
                st.rerun()
            elif cancel_btn:
                st.session_state.graph_state = _invoke_with_flags(
                    graph, Command(resume={"approved": False}), cfg, replay=replay_mode, record=record_mode
                )
                st.rerun()
            return

        st.warning(f"Paused for Clarification (Round {payload.get('round', 1)})")
        if payload.get("reason"):
            st.write(payload["reason"])
        with st.form("clarify_form"):
            answers: dict[str, str] = {}
            for q in payload.get("questions", []):
                qid = q["id"]
                st.markdown(f"**{q['question']}**")
                opts = q.get("options") or []
                if opts:
                    chosen = st.radio(
                        f"Select an option for {qid}",
                        options=opts + ["Custom..."],
                        key=f"rad_{qid}",
                        label_visibility="collapsed",
                    )
                    custom = st.text_input("Or type a custom answer", key=f"txt_{qid}")
                    answers[qid] = custom.strip() if (chosen == "Custom..." or custom.strip()) else chosen
                else:
                    answers[qid] = st.text_input("Your answer", key=f"txt_{qid}")

            c_res, c_can = st.columns(2)
            resume_btn = c_res.form_submit_button("Submit & Resume", type="primary")
            abort_btn = c_can.form_submit_button("Cancel")

        if resume_btn:
            with st.spinner("Resuming from checkpoint..."):
                st.session_state.graph_state = _invoke_with_flags(
                    graph, Command(resume=answers), cfg, replay=replay_mode, record=record_mode
                )
            st.rerun()
        elif abort_btn:
            st.session_state.graph_state = _invoke_with_flags(
                graph, Command(resume={"cancel": True}), cfg, replay=replay_mode, record=record_mode
            )
            st.rerun()
        return

    if result.get("status") == "failed":
        st.error(result.get("error_message") or "Run failed.")
        return

    if result.get("brief"):
        _render_brief(result)


if __name__ == "__main__":
    main()
