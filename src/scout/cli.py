"""Interactive CLI runner supporting interrupt() pauses and Command(resume=...)."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from scout.graph import build_graph
from scout.schemas.brief import RawRequest
from scout.tools import clear_replay_override, set_replay_override


def _prompt_for_interrupt(payload: dict[str, Any]) -> Any:
    """Interactive terminal handler for clarification and plan-approval interrupts."""
    kind = payload.get("type")
    if kind == "plan_approval":
        print("\n=== PAUSE: Search Plan Review ===")
        print(json.dumps(payload.get("search_plan", {}), indent=2))
        choice = input("Approve plan? [Y/n/edit json]: ").strip()
        if choice.lower() in ("n", "no", "cancel"):
            return {"approved": False}
        if choice.startswith("{"):
            try:
                return {"approved": True, "search_plan": json.loads(choice)}
            except json.JSONDecodeError:
                print("Invalid JSON; approving existing plan.")
        return {"approved": True}

    print(f"\n=== PAUSE: Clarification Needed (Round {payload.get('round', 1)}) ===")
    if payload.get("reason"):
        print(f"Reason: {payload['reason']}")
    answers: dict[str, str] = {}
    for q in payload.get("questions", []):
        print(f"\n[{q['id']}] {q['question']}")
        if q.get("options"):
            print("  Options:", " | ".join(q["options"]))
        ans = input("  Your answer (or 'cancel' to abort): ").strip()
        if ans.lower() == "cancel":
            return {"cancel": True}
        answers[q["id"]] = ans
    return answers


def run_cli(
    role: str,
    location: str,
    *,
    seniority: str | None = None,
    work_mode: str = "any",
    currency: str | None = None,
    target_postings: int | None = None,
    user_id: str = "default_csm",
    review_plan: bool = False,
    replay: bool = False,
    record: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    graph, _, _ = build_graph(output_dir=output_dir)
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "user_id": user_id,
        "review_plan": review_plan,
        "replay_mode": replay,
        "request": RawRequest(
            role=role,
            location=location,
            seniority=seniority,
            work_mode=work_mode,  # type: ignore[arg-type]
            currency=currency,
            target_postings=target_postings,
        ),
    }

    tokens = set_replay_override(replay=replay, record=record)
    try:
        result = graph.invoke(initial_state, config=config)
        while "__interrupt__" in result:
            interrupts = result["__interrupt__"]
            payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
            resume_val = _prompt_for_interrupt(payload)
            result = graph.invoke(Command(resume=resume_val), config=config)
        return result
    finally:
        clear_replay_override(tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--role", required=True, help="Target job role (e.g., 'Data Analyst')")
    parser.add_argument("--location", required=True, help="Target location (e.g., 'Bangalore')")
    parser.add_argument("--seniority", default=None, help="Optional seniority filter")
    parser.add_argument("--work-mode", default="any", choices=["any", "remote", "hybrid", "onsite"])
    parser.add_argument("--currency", default=None, help="Optional target currency (e.g., INR, USD)")
    parser.add_argument("--target-postings", type=int, default=None, help="Optional target postings override (10-400)")
    parser.add_argument("--user-id", default="default_csm", help="User ID for LangGraph Store preferences")
    parser.add_argument("--review-plan", action="store_true", help="Enable second pause to review search plan")
    parser.add_argument("--replay", action="store_true", help="Replay Adzuna fixtures offline without API calls")
    parser.add_argument("--record", action="store_true", help="Save live Adzuna responses to fixtures/")
    parser.add_argument("--output-dir", default=None, help="Custom directory for output artifacts")
    args = parser.parse_args()

    out = Path(args.output_dir) if args.output_dir else None
    final_state = run_cli(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        target_postings=args.target_postings,
        user_id=args.user_id,
        review_plan=args.review_plan,
        replay=args.replay,
        record=args.record,
        output_dir=out,
    )

    if final_state.get("status") == "failed":
        print(f"\n[FAILED]: {final_state.get('error_message')}")
        return

    brief = final_state.get("brief")
    if brief:
        print(f"\n=== MARKET BRIEF ({brief.hiring_outlook.label}) ===")
        print(brief.summary)
        print("\nSaved files:", json.dumps(final_state.get("output_paths", {}), indent=2))


if __name__ == "__main__":
    main()
