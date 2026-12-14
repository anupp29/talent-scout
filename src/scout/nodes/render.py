"""Node 16: render_outputs — writes run artifacts and persists preferences to LangGraph Store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.store.base import BaseStore

from scout.config import OUTPUTS_DIR, STORE_PATH
from scout.render.outputs import slugify, write_run_artifacts
from scout.state.models import ScoutState


def persist_store_to_disk(store: BaseStore, user_id: str, path: Path = STORE_PATH) -> None:
    """Save current user preferences from InMemoryStore to local JSON file."""
    item = store.get(("preferences", user_id), "user_prefs")
    if not item:
        return
    existing: dict[str, Any] = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing[user_id] = item.value
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def load_store_from_disk(store: BaseStore, path: Path = STORE_PATH) -> None:
    """Hydrate InMemoryStore from local JSON file on startup."""
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for uid, prefs in data.items():
            if isinstance(prefs, dict):
                store.put(("preferences", uid), "user_prefs", prefs)
    except Exception:
        pass


def render_outputs_node(
    state: ScoutState,
    *,
    store: BaseStore | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Write brief.json, brief.md, evidence.json, questions.md and save user preferences."""
    brief = state["brief"]
    postings = state.get("postings") or []
    qa_log = state.get("qa_log") or []
    user_id = state.get("user_id") or "default_csm"
    resolved = state["resolved_request"]
    raw = state["request"]

    if store is not None:
        existing_item = store.get(("preferences", user_id), "user_prefs")
        prefs = dict(existing_item.value) if existing_item and isinstance(existing_item.value, dict) else {}
        if raw.currency:
            prefs["preferred_currency"] = raw.currency.upper()
        if resolved.work_mode != "any":
            prefs["default_work_mode"] = resolved.work_mode
        if prefs:
            store.put(("preferences", user_id), "user_prefs", prefs)
            persist_store_to_disk(store, user_id)

    target_dir = output_dir or (OUTPUTS_DIR / f"{slugify(brief.role)}_{slugify(brief.location)}")
    paths = write_run_artifacts(brief, postings, target_dir, qa_log=qa_log)

    final_status = "completed_partial" if state.get("status") == "completed_partial" else "completed"
    return {
        "output_paths": paths,
        "status": final_status,
        "nodes_visited": ["render_outputs"],
        "run_notes": [f"render_outputs: saved artifacts to {target_dir}."],
    }
