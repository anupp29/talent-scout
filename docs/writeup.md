# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture & Why a Graph
The agent is built as a 16-node LangGraph `StateGraph` backed by a typed `ScoutState` schema, a `MemorySaver` checkpointer, and an `InMemoryStore` (persisted to `.scout_store.json`) for cross-run user preferences (currency, default work mode).

A single prompt cannot cleanly pause mid-execution, enforce a bounded tool-calling budget, cache extractions across retry loops, or fan out 200+ postings in parallel. Separating concerns across nodes lets **code compute every number** while the **LLM judges ambiguity, extracts per-posting attributes, and writes client prose**:
- **Routing & Gathering:** `intake` $\rightarrow$ `assess_clarity` $\rightarrow$ (`ask_user` $\rightarrow$ `apply_answers` if ambiguous) $\rightarrow$ `plan_search` $\rightarrow$ (optional `approve_plan`) $\rightarrow$ bounded `fetch_agent` $\leftrightarrow$ `fetch_tools` loop $\rightarrow$ `normalise_dedupe`.
- **Parallel Extraction & Retry Loop:** `normalise_dedupe` fans out unextracted batches of 40 via LangGraph's `Send("extract_batch", ...)` API and merges into `extractions` using a `merge_dicts` reducer keyed by posting ID. `check_sufficiency` counts **relevant** postings (not raw hits) and routes via `broaden_search` (max 2 deterministic retries) before `compute_metrics` $\rightarrow$ `write_brief` $\rightarrow$ `validate_brief` $\rightarrow$ `render_outputs`.
- **Trust Design:** `write_brief` receives only pre-computed `Metrics` (never raw postings) and writes named placeholders (`{relevant_count}`, `{salary_band_text}`). `validate_brief` rejects unknown placeholders or ungrounded numeric quantities (while allowlisting real tech tokens like `Python 3`, `B2B`, `AWS S3`), triggers at most one rewrite, and attaches exact posting counts, confidence tags, and traceable `posting_ids` (`evidence.json`). Confidence floors (`30` High / `10` Medium) reflect standard statistical stability vs. directional minimums, and wide pay spread (`IQR/median > 0.50`) or low disclosure (`< 30%`) caps pay confidence.

## 2. Human-in-the-Loop (HITL)
- **Step 2 Clarification (`ask_user`):** Isolating `interrupt()` inside a dedicated side-effect-free node ensures LangGraph's replay-from-node-start semantics on `Command(resume=...)` never repeat LLM calls or tool side effects.
- **Vague Answers & Cap:** `apply_answers` detects non-narrowing answers (e.g. `"anything"`) and loops once for a narrower question; after 2 rounds it logs an explicit assumption and proceeds cleanly.
- **Optional Second Pause (`approve_plan`):** Controlled by `review_plan=False` (off by default so clear requests go straight through; toggleable in UI/CLI to edit `SearchPlan` before fetching).

## 3. Honest Failure Modes
1. **Job postings $\neq$ real hiring demand:** Repeat/ghost postings inflate counts; deduplication catches cross-publisher clones on `(title, company, location)` + URL, not intentional multi-city reposts by the same employer.
2. **Sparse & biased salary disclosure:** In live US Adzuna data (`Austin, TX`), **80% (40/50)** of salaries were Adzuna-predicted estimates (`salary_is_predicted="1"`). Excluding them preserves truth (`20%` real disclosure) but narrows pay samples.
3. **500-char truncated snippets:** Adzuna descriptions truncate at 500 characters, so extracted skill frequencies are conservative lower bounds and can miss full-JD requirements.
4. **Heuristic Hiring Outlook:** `Favourable / Competitive / Hard to fill` scores posting volume + snippet skill/seniority stringency because postings APIs carry no candidate-supply signal.
5. **LLM relevance noise & ephemeral `MemorySaver`:** Keyword-broad search hits (e.g. `Mechanical Engineer` inside a `Software Engineer` query) rely on `extract_batch` relevance judgements; `MemorySaver` loses paused threads on process restart.

## 4. What's Next
1. Persistent `SqliteSaver` / `PostgresSaver` checkpointer for durable multi-day paused campaigns.
2. Live FX API and Adzuna/employer multi-source ingestion (Greenhouse/Lever ATS feeds for full untruncated JDs).
3. Direct Joveo Mojo integration: calibrate outlook heuristics and title/pay recommendations against historical campaign CPA and apply-rate outcomes.
