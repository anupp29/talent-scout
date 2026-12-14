"""Node 9: normalise_dedupe — global deduplication and new-posting selection."""

from __future__ import annotations

from typing import Any

from scout.analysis.normalise import dedupe_postings
from scout.state.models import ScoutState


def normalise_dedupe_node(state: ScoutState) -> dict[str, Any]:
    """Deduplicate raw_postings across all rounds and identify unextracted postings."""
    raw = list(state.get("raw_postings") or [])
    unique, stats = dedupe_postings(raw)
    existing = state.get("extractions") or {}
    unextracted = [p for p in unique if p.id not in existing]

    note = (
        f"normalise_dedupe: raw={stats.total_raw}, unique={stats.unique_count}, "
        f"dupes_removed={stats.duplicates_removed} ({round(stats.duplicate_rate * 100, 1)}%), "
        f"unextracted={len(unextracted)}."
    )
    return {
        "postings": unique,
        "unextracted_postings": unextracted,
        "dedupe_stats": stats,
        "nodes_visited": ["normalise_dedupe"],
        "run_notes": [note],
    }
