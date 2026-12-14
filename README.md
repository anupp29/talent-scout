# Talent Market Scout Agent

**Live App:** https://talent-scout-joveo.streamlit.app/ · **Agent Running Demo:** [agent_running_demo.mp4](https://github.com/anupp29/talent-scout/blob/main/docs/agent_running_demo.mp4)

https://github.com/user-attachments/assets/f2d28b8c-eb03-43d3-afb6-04df3984c766

A human-in-the-loop LangGraph AI agent that turns a hiring request into an evidence-backed talent market brief a Joveo Customer Success Manager (CSM) can hand directly to a client. It pauses for clarification when a request is ambiguous, gathers real job postings via bound LangChain tools, analyses demand, compensation, and skills in parallel `Send` batches, and computes all statistics deterministically so every number traces back to real postings.

## Graph Architecture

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

---

## Prerequisites & API Setup

- **Python 3.11+** (tested on Python 3.12.6)
- **LLM Keys:**
  - `GEMINI_API_KEY` (primary: `gemini:gemini-2.5-flash`) from [Google AI Studio](https://aistudio.google.com/)
  - `GROQ_API_KEY` (cross-provider fallback: `groq:qwen/qwen3.8-27b`) from [Groq Console](https://console.groq.com/)
- **Jobs Data Keys:**
  - `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` (free developer key at [Adzuna Developer Portal](https://developer.adzuna.com/))
  - Keyless public fallback (`Remotive` / `Arbeitnow`) and offline fixture replay (`--replay`) are built in for resilience when Adzuna quota is limited.

---

## Install & Configure `.env`

```bash
git clone <your-public-repo-url>
cd joveo-talent-scout
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies and configure environment variables:

```bash
pip install -r requirements.txt
cp .env.example .env   # On Windows PowerShell: copy .env.example .env
```

Fill in `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
ADZUNA_APP_ID=your_adzuna_app_id_here
ADZUNA_APP_KEY=your_adzuna_app_key_here
SCOUT_REPLAY_MODE=false
```

Verify everything passes locally in ~9 seconds:

```bash
pytest -v
```

---

## How to Run

### 1. Command Line (CLI)

Clear request (skips clarification pause):

```bash
python run_scout.py --role "Data Analyst" --location "Bangalore"
```

Ambiguous request (pauses with 1–3 targeted questions, then resumes on the same `thread_id`):

```bash
python run_scout.py --role "Engineer" --location "Texas"
```

Useful flags:
- `--replay` — run offline against saved JSON fixtures in `fixtures/` (zero Adzuna quota consumed)
- `--record` — save live Adzuna responses to `fixtures/`
- `--review-plan` — enable the optional second HITL pause to inspect/edit the `SearchPlan` before fetching
- `--currency USD` — override reporting currency (persisted per `--user-id` in LangGraph `Store`)
- `--target-postings 50` — adjust fetch target (`10`–`400`, default `200`)

### 2. Streamlit Web UI

- **Live Deployed App:** https://talent-scout-joveo.streamlit.app/
- **Run Locally:**

```bash
streamlit run app/streamlit_app.py
```

The Streamlit UI wraps `MemorySaver`, `InMemoryStore`, and the compiled `StateGraph` inside `@st.cache_resource` so browser form submissions and reruns never wipe active paused threads.

---

## How the Pause & Resume Works

1. **`assess_clarity`** uses structured output (`ClarityVerdict`) to decide whether role and location are specific enough to search without guessing.
2. When ambiguous, the conditional edge routes to **`ask_user`** — an isolated, side-effect-free node that calls LangGraph's `interrupt(payload)` with up to 3 questions and suggested options. Because LangGraph re-executes an interrupted node from the top upon resume, keeping `ask_user` pure guarantees zero duplicate LLM calls.
3. The CLI or Streamlit UI resumes the exact same `thread_id` via `Command(resume=answers)` backed by **`MemorySaver`**.
4. **`apply_answers`** merges the user's response into `resolved_request`. If an answer is vague (e.g. `"anything"`), it prompts once more with a narrower hint, then after round 2 logs an explicit assumption and proceeds cleanly.
5. An optional second pause (**`approve_plan`**, enabled via `--review-plan` or UI checkbox) lets the user approve, edit, or cancel the `SearchPlan` before `fetch_agent` runs.

---

## Output Files Explained

Each run writes four artifacts (see unedited examples in `samples/`):

| File | Purpose |
| --- | --- |
| `brief.json` | Schema-validated `MarketBrief` Pydantic object including metrics, insights, recommendations, outlook, and run notes |
| `brief.md` | Client-ready Markdown brief formatted directly from `MarketBrief` |
| `evidence.json` | Maps each insight ID (`demand_volume`, `compensation_band`, `top_skills`, etc.) to exact posting IDs, titles, companies, and URLs |
| `questions.md` | Written whenever a clarification pause occurred; logs round, question ID, prompt, and user answer |

---

## Key Design Decisions

- **Code computes, LLM interprets:** Medians, P25/P75 quartiles, Tukey `1.5*IQR` outlier filtering, deduplication, disclosure rates, per-posting skill counting, and outlook scoring run in pure Python (`src/scout/analysis/`). `write_brief` outputs named placeholders (`{relevant_count}`, `{salary_band_text}`) validated by `validate_brief` before rendering.
- **Excluding Adzuna predicted pay:** Live US recon (`Austin, TX`) revealed **80% (40/50)** of US Adzuna salaries carried `salary_is_predicted="1"`. Predicted salaries are strictly excluded so disclosure rates reflect employer-stated pay only.
- **Relevance before sufficiency + incremental `Send` caching:** `normalise_dedupe` fans out unextracted batches of 40 via LangGraph's `Send("extract_batch", ...)` API, merging into `extractions` by posting ID. `check_sufficiency` counts **relevant** postings (threshold `20`) and avoids re-extracting earlier postings across `broaden_search` retries.
- **Joveo CSM Campaign Readiness:** Recommendations surface title clustering (for programmatic publisher search matching), pay transparency impact on apply conversion/CPA, and top-3 employer concentration.
- **Long-term memory (`LangGraph Store`):** `InMemoryStore` (persisted to `.scout_store.json`) recalls per-user currency and work-mode preferences across runs.
- **Cross-provider LLM fallback:** `gemini:gemini-2.5-flash` primary with schema validation retries and automatic fallback to `groq:qwen/qwen3.8-27b` (proven live when Gemini returned `503 UNAVAILABLE` spikes).

---

## Evaluation & Measured Run Cost

All 56 unit and graph integration tests (`pytest -v`) and live/replay end-to-end cases pass:

| Case | Input / Setup | Expected Behaviour | Actual Outcome | Status |
| --- | --- | --- | --- | --- |
| Clear | `Data Analyst, Bangalore` | Skip pause; produce full brief | Skipped `ask_user`, 44 relevant postings, `Favourable`, all 3 artifacts written | **PASS** |
| Ambiguous | `Engineer, Texas` | Pause with 1–3 questions; resume on same thread | Paused with 2 questions (`role_discipline`, `city_scope`), resumed to `Software Engineer, Austin, TX`, `Competitive`, wrote `questions.md` | **PASS** |
| Vague answer | Answer `"anything"` twice | Narrower follow-up once, then log assumption | Re-prompted round 2, then proceeded with assumption logged in `run_notes` | **PASS** |
| Niche / zero relevant | Rare role (`Quantum Weaver`) | Broaden twice (`retry_count=2`), proceed safely | Broadened twice (`60d`, `90d`/region), produced zero-data brief (`Low` confidence) | **PASS** |
| Large (`>200` postings) | 250 postings | Batch via `Send` (`40`/batch) without overflow | Dispatched 7 parallel `Send` workers (`6x40 + 1x10`) and merged cleanly | **PASS** |
| Batch failure | Hard failure in 1 `Send` worker | Skip failed batch, record in `failed_batches` | Recorded `batch_6` failure without crashing remaining extractions | **PASS** |
| No salary | Postings with no stated pay | 0% disclosure, unavailable band, `Low` confidence | Returned `salary_median=None`, `Unavailable` band, `Low` confidence | **PASS** |
| API 429 / Timeout | Simulated HTTP 429 & timeout | Exponential backoff, structured error, no crash | Retried with backoff, returned structured error object cleanly | **PASS** |
| Malformed LLM | Primary raises validation/503 error | Retry with error, fall back to secondary model | Switched automatically from `gemini-2.5-flash` to `groq:qwen/qwen3.8-27b` | **PASS** |
| Duplicates | Known URL + suffix/city duplicates | Dedupe globally, compute duplicate rate | `4 -> 2` unique in unit test; `50 -> 44` (`12.0%` dupes) in live Bangalore fixture | **PASS** |
| Prompt injection | Embedded instructions inside snippet | Delimited as `<UNTRUSTED_POSTING_DATA>`, ignored | Output validated strictly against Pydantic + placeholder allowlist | **PASS** |
| Unsupported location | `Atlantis` | Ask for clarification or stop listing supported markets | Prompted twice, then stopped cleanly (`status="failed"`) listing supported markets | **PASS** |
| Replay mode | `--replay` with network disabled | Complete using `fixtures/` | Verified end-to-end offline for both `Data Analyst, Bangalore` and `Engineer, Texas` | **PASS** |

**Measured LLM Telemetry (from unedited `samples/` runs):**
- **Clear (`Data Analyst, Bangalore`):** `17,508` tokens (`12,754` in / `4,754` out), `7` LLM calls, **~$0.0157 USD**
- **Ambiguous (`Engineer, Texas` $\rightarrow$ `Software Engineer, Austin, TX`):** `19,076` tokens (`13,567` in / `5,509` out), `8` LLM calls, **~$0.0178 USD**

---

## Known Limitations (Honest)

1. **Postings $\neq$ net hiring demand:** Job ads reflect active posting volume, not candidate supply or filled hires; the Hiring Outlook is a demand + stringency heuristic.
2. **Truncated 500-char Adzuna snippets:** Skill counts are conservative lower bounds and can undercount full-JD requirements.
3. **Sparse & biased pay disclosure:** Only employers choosing to disclose salary enter pay bands; Adzuna-predicted salaries (`80%` in the US sample) are excluded.
4. **In-memory `MemorySaver`:** Paused threads do not survive server restarts (next step: `SqliteSaver` / `PostgresSaver`); `.scout_store.json` is ephemeral on hosted containers like Streamlit Community Cloud.
5. **Static FX table:** Currency overrides (`--currency`) use a dated static FX table (`FX_AS_OF = 2026-12-14`) marked approximate in `run_notes`.

---

## Project Structure

```text
.
├── app/streamlit_app.py        # Streamlit UI (@st.cache_resource HITL runtime)
├── docs/
│   ├── agent_running_demo.mp4  # End-to-end Playwright UI execution recording
│   ├── architecture_note.md    # Condensed topology & state explanation
│   ├── data_notes.md           # Empirical Adzuna, fallback & LLM recon findings
│   └── writeup.md              # 1-page technical write-up
├── fixtures/                   # Saved raw Adzuna responses for offline replay & tests
├── samples/                    # Two unedited sample runs (clear + ambiguous HITL)
├── src/scout/
│   ├── analysis/               # Pure-code normalise, salary, skills, demand, CSM, confidence, outlook
│   ├── graph/                  # 16-node StateGraph, conditional edges, Send fan-out
│   ├── nodes/                  # One module per LangGraph node + cross-provider LLM client
│   ├── prompts/                # Centralised system prompts & untrusted-data framing
│   ├── render/                 # JSON, Markdown, evidence.json, questions.md renderers
│   ├── schemas/                # Pydantic v2 models (LLM outputs, Metrics, MarketBrief)
│   ├── state/                  # Typed ScoutState schema & reducers
│   ├── tools/                  # Adzuna @tool, public fallback @tool, backoff retry
│   ├── cli.py                  # Interactive CLI runner
│   └── config.py               # Centralised thresholds, market bands, FX table
├── tests/                      # 56 unit & graph tests (schemas, analysis, tools, HITL, Send, Store)
├── run_scout.py                # Root CLI launcher
├── requirements.txt
└── .env.example
```
