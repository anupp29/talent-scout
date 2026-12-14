# Architecture Note: Talent Market Scout Agent

## 1. Graph Topology (16 Nodes)

```mermaid
graph TD
    __start__([START]) --> intake
    intake --> assess_clarity
    assess_clarity -. "clear or max rounds" .-> plan_search
    assess_clarity -. "ambiguous" .-> ask_user
    assess_clarity -. "unsupported after cap" .-> __end__([END])
    ask_user -. "answers" .-> apply_answers
    ask_user -. "cancelled" .-> __end__
    apply_answers -. "resolved" .-> plan_search
    apply_answers -. "vague & rounds left" .-> assess_clarity
    plan_search -. "review_plan=True" .-> approve_plan
    plan_search -. "review_plan=False" .-> fetch_agent
    approve_plan -. "approved/edited" .-> fetch_agent
    approve_plan -. "cancelled" .-> __end__
    fetch_agent -. "tool_calls & budget left" .-> fetch_tools
    fetch_agent -. "done or cap" .-> normalise_dedupe
    fetch_tools --> fetch_agent
    normalise_dedupe -. "unextracted > 0 (Send)" .-> extract_batch
    normalise_dedupe -. "unextracted == 0" .-> check_sufficiency
    extract_batch --> check_sufficiency
    check_sufficiency -. "enough or retries used" .-> compute_metrics
    check_sufficiency -. "too few & retry < 2" .-> broaden_search
    broaden_search --> fetch_agent
    compute_metrics --> write_brief
    write_brief --> validate_brief
    validate_brief -. "invalid & rewrites < 1" .-> write_brief
    validate_brief -. "valid or fallback" .-> render_outputs
    render_outputs --> __end__
```

## 2. Typed State Design (`ScoutState`)

| Field Group | Key Fields & Reducers | Why It Exists |
| --- | --- | --- |
| Identity & Memory | `user_id`, `review_plan`, `replay_mode`, `preferences_applied` | Keys LangGraph `Store` preferences and controls optional second HITL pause & offline replay |
| Intake & Clarity | `request`, `market`, `clarity`, `clarification_round`, `qa_log` (`add`), `resolved_request`, `is_vague_answer` | Separates immutable user input from clarified truth and caps Q&A at 2 rounds |
| Search & Fetch Loop | `search_plan`, `fetch_messages` (`replace_or_append_messages`), `tool_calls_in_round`, `raw_postings` (`add`), `data_source`, `api_total_matches` | Keeps LLM tool messages compact, resets history between broaden retries, and separates raw API total from sample |
| Dedupe & Extraction | `postings`, `unextracted_postings`, `dedupe_stats`, `extractions` (`merge_dicts`), `failed_batches` (`add`) | Enables parallel `Send()` workers to merge by posting ID and avoids re-extracting earlier postings on retries |
| Sufficiency & Retry | `sufficiency`, `retry_count`, `broadening_steps` (`add`) | Drives the conditional broaden loop (max 2 retries) and logs every broadening step |
| Metrics, Brief & Audit | `metrics`, `brief_draft`, `brief_validation_errors`, `brief_rewrite_count`, `brief`, `run_notes` (`add`), `nodes_visited` (`add`), `token_usage` (`merge_token_usage`) | Enforces code-only numbers, 1-rewrite validation, and full interview auditability |

## 3. Key Architectural Guarantees
- **Replay-Safe HITL (`ask_user`, `approve_plan`):** Both `interrupt()` calls sit in side-effect-free nodes; Streamlit wraps `MemorySaver`, `InMemoryStore`, and the compiled graph in `@st.cache_resource`.
- **No-Mix Fallback (`D6`):** `fetch_tools` blocks mixing `search_public_jobs` with `search_adzuna_jobs` in the same run so market denominators and currency rules stay consistent.
- **Cross-Provider LLM Resilience:** `gemini:gemini-2.5-flash` primary with schema validation retries and automatic fallback to `groq:qwen/qwen3.8-27b` (verified live during Gemini 503 traffic spikes).
