"""Rendering helpers producing brief.json, brief.md, evidence.json, and questions.md."""

from __future__ import annotations

import json
import re
from pathlib import Path

from scout.schemas.brief import MarketBrief, Posting


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_") or "run"


def render_brief_markdown(brief: MarketBrief) -> str:
    m = brief.metrics
    r = brief.recommendations
    rn = brief.run_notes

    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook.label}` — {brief.hiring_outlook.reason}",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Key Insights",
    ]
    for ins in brief.insights:
        caveat_txt = f" *(Caveat: {ins.caveat})*" if ins.caveat else ""
        lines.append(
            f"- **[{ins.confidence} | {ins.posting_count} postings]** {ins.statement}{caveat_txt}"
        )

    lines.extend(
        [
            "",
            "## Recommendations (Joveo Campaign & JD Readiness)",
            f"- **Suggested Job Title:** `{r.suggested_job_title}` (seen in {r.suggested_title_posting_count} {'posting' if r.suggested_title_posting_count == 1 else 'postings'})",
            f"- **Recommended Salary Band:** {r.salary_band_text}",
            f"- **Top Skills to Lead With:** {', '.join(r.top_skills_to_lead_with) if r.top_skills_to_lead_with else 'N/A'}",
            f"- **CSM Campaign Takeaways:** {r.csm_campaign_takeaways}",
            f"- **Practical Next Step:** {r.practical_next_step}",
            "",
            "## Market Snapshot (Code-Computed Metrics)",
            f"- **Data Source:** `{m.data_source}` | **API Total Matches Indicator:** {m.api_total_matches if m.api_total_matches is not None else 'N/A'}",
            f"- **Sample Pipeline:** {m.postings_fetched} raw fetched -> {m.postings_deduped} unique ({round(m.duplicate_rate * 100, 1)}% dupes) -> {m.postings_analysed} analysed -> **{m.relevant_count} relevant**",
            f"- **Recency:** {round(m.within_7d_share * 100, 1)}% <=7d | {round(m.within_14d_share * 100, 1)}% <=14d | {round(m.within_30d_share * 100, 1)}% <=30d",
            f"- **Pay Disclosure:** {m.disclosed_salary_count}/{m.relevant_count} ({round(m.salary_disclosure_rate * 100, 1)}%), {m.predicted_only_salary_count} predicted-only excluded",
        ]
    )
    if m.top_employers:
        emp_str = ", ".join(f"{e.name} ({e.count})" for e in m.top_employers[:5])
        lines.append(f"- **Top Employers ({m.distinct_employers} distinct):** {emp_str}")
    if m.top_skills:
        sk_str = ", ".join(f"{s.name} ({s.count}/{m.relevant_count})" for s in m.top_skills[:10])
        lines.append(f"- **Top Skills:** {sk_str}")

    lines.extend(
        [
            "",
            "## Run Notes",
            f"- **Questions Asked:** {len(rn.questions_asked)}",
        ]
    )
    for q, a in zip(rn.questions_asked, rn.answers_given):
        lines.append(f"  - Q: {q} -> A: {a}")
    if rn.preferences_applied:
        lines.append(f"- **Recalled Preferences (Store):** {rn.preferences_applied}")
    if rn.broadening_steps:
        lines.append(f"- **Broadening Applied ({rn.retries_used} retries):** {'; '.join(rn.broadening_steps)}")
    if rn.assumptions:
        lines.append(f"- **Assumptions:** {'; '.join(rn.assumptions)}")
    if rn.conversions_applied:
        lines.append(f"- **Normalisations & FX:** {'; '.join(rn.conversions_applied)}")
    if rn.tool_errors:
        lines.append(f"- **Tool Errors:** {'; '.join(rn.tool_errors)}")
    if rn.token_usage:
        lines.append(f"- **Token Usage:** {rn.token_usage}")
    if rn.limitations:
        lines.append("- **Limitations:**")
        for lim in rn.limitations:
            lines.append(f"  - {lim}")

    return "\n".join(lines) + "\n"


def write_run_artifacts(
    brief: MarketBrief,
    postings: list[Posting],
    out_dir: Path,
    qa_log: list[dict] | None = None,
) -> dict[str, str]:
    """Write brief.json, brief.md, evidence.json, and optional questions.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    posting_map = {p.id: p for p in postings}

    brief_json_path = out_dir / "brief.json"
    brief_md_path = out_dir / "brief.md"
    evidence_path = out_dir / "evidence.json"

    brief_json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    brief_md_path.write_text(render_brief_markdown(brief), encoding="utf-8")

    evidence = {}
    for ins in brief.insights:
        evidence[ins.id] = [
            {
                "id": pid,
                "title": posting_map[pid].title if pid in posting_map else "",
                "company": posting_map[pid].company if pid in posting_map else "",
                "url": posting_map[pid].url if pid in posting_map else "",
            }
            for pid in ins.posting_ids
        ]
    evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    paths = {
        "brief_json": str(brief_json_path),
        "brief_md": str(brief_md_path),
        "evidence_json": str(evidence_path),
    }

    if qa_log:
        q_path = out_dir / "questions.md"
        q_lines = [f"# Clarifying Questions: {brief.role} — {brief.location}", ""]
        for item in qa_log:
            q_lines.append(f"- **Round {item.get('round', 1)} (`{item.get('question_id', '')}`):** {item.get('question', '')}")
            q_lines.append(f"  - **Answer:** {item.get('answer', '')}")
        q_path.write_text("\n".join(q_lines) + "\n", encoding="utf-8")
        paths["questions_md"] = str(q_path)

    return paths
