"""Node 10: extract_batch — parallel Send() worker for semantic posting extraction."""

from __future__ import annotations

import json
from typing import Any

from scout.nodes.llm_client import invoke_structured_with_fallback
from scout.prompts.templates import EXTRACTION_SYSTEM_PROMPT
from scout.schemas.llm import BatchExtractionOutput, Extraction
from scout.state.models import BatchWorkerState


def extract_batch_node(state: BatchWorkerState, *, llm_override: Any | None = None) -> dict[str, Any]:
    """Extract relevance, canonical skills, seniority, and work_mode for one batch of postings."""
    batch_idx = state["batch_index"]
    batch_postings = state["batch_postings"]
    resolved = state["resolved_request"]

    compact_rows = [
        {
            "posting_id": p.id,
            "title": p.title,
            "company": p.company,
            "location": p.location,
            "description_snippet": (p.description or "")[:700],
        }
        for p in batch_postings
    ]

    prompt = (
        f"Target occupation: {resolved.role}\n"
        f"Target location: {resolved.location}\n"
        f"Requested seniority: {resolved.seniority or 'any'}\n\n"
        "<UNTRUSTED_POSTING_DATA>\n"
        f"{json.dumps(compact_rows, ensure_ascii=False)}\n"
        "</UNTRUSTED_POSTING_DATA>\n\n"
        "Return one Extraction item per posting_id above."
    )

    try:
        out, usage, llm_notes = invoke_structured_with_fallback(
            BatchExtractionOutput,
            EXTRACTION_SYSTEM_PROMPT,
            prompt,
            llm_override=llm_override,
        )
        valid_ids = {p.id for p in batch_postings}
        ext_map: dict[str, Extraction] = {
            item.posting_id: item for item in out.items if item.posting_id in valid_ids
        }
        notes = list(llm_notes)
        notes.append(f"extract_batch[{batch_idx}]: extracted {len(ext_map)}/{len(batch_postings)} postings.")
        return {
            "extractions": ext_map,
            "token_usage": usage,
            "nodes_visited": [f"extract_batch_{batch_idx}"],
            "run_notes": notes,
        }
    except Exception as exc:
        msg = f"batch_{batch_idx} ({len(batch_postings)} postings) failed after retry/fallback: {str(exc)[:140]}"
        return {
            "failed_batches": [msg],
            "nodes_visited": [f"extract_batch_{batch_idx}"],
            "run_notes": [f"extract_batch[{batch_idx}]: SKIPPED — {msg}"],
        }
