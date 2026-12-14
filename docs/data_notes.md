# Data & Model Reconnaissance Notes (`T1`)

Verified empirically before building the full graph so thresholds, field mappings, and retry policies reflect live API reality.

## 1. Adzuna API (`fixtures/adzuna_in_data_analyst_bangalore.json`)
- **Country code & endpoint:** `GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}` — verified `in` (India) and confirmed supported codes (`us`, `gb`, `ca`, `au`, `de`, `fr`, `nl`, `sg`, `za`, `br`, `pl`).
- **Response keys & total match indicator:** Top-level keys `['count', 'results', 'mean', '__CLASS__']`. `count` (`639` for Data Analyst, Bangalore) gives raw `api_total_matches`. Per rules, `mean` is ignored and never used.
- **Page size:** `results_per_page=50` returns 50 results per call cleanly.
- **`salary_is_predicted` quirk:** Returned as a **string** (`"0"` or `"1"`), not an integer or boolean. Our parser checks `str(val).strip().lower() in ("1", "true", "yes")` and excludes predicted rows from salary stats.
- **India salary disclosure & period:** In the Bangalore Data Analyst sample (50 postings), **26/50 (52%)** carried stated non-predicted salaries (`salary_is_predicted == "0"`), quoted in **annual INR** (e.g., `800000–1000000`, `1200000–1600000`).
- **Description snippet length:** Truncated at **500 chars max** (`min=126`, `median=500`, `max=500`). This confirmed that skill extraction counts are conservative lower bounds and motivated calibrating `Hard to fill` snippet stringency to `>= 5` skills rather than `>= 10`.
- **Duplicate rate:** In the single 50-posting Bangalore sample, deterministic normalisation removed **6 duplicates (12%)**, leaving 44 unique postings.
- **US comparison (`fixtures/adzuna_us_software_engineer_austin_p1.json`):** `api_total_matches=1084`, 50 returned. Crucially, **40/50 (80%)** carried `salary_is_predicted: "1"` (algorithmic guesses like `140629.72`), and only **10/50 (20%)** were employer-stated (`"0"`). Search results also contained noisy keyword matches (`Mechanical Engineer`, `Product Manager`), empirically proving why `salary_is_predicted` exclusion and per-posting LLM relevance filtering before `check_sufficiency` are essential.
- **Rate limit / quota discipline:** Free evaluation credentials are treated conservatively (`10`-call recon budget; 2 calls used for IN & US recon fixtures, 8 reserved); replay mode (`fixtures/`) allows offline testing and reproducible demos without consuming quota.

## 2. Keyless Public Fallback Sources (`T1.3`)
- **Remotive (`https://remotive.com/api/remote-jobs`):** HTTP 200, clean JSON (`jobs`), remote-only listings, no `api_total_matches`, sparse/unstructured salary strings.
- **Arbeitnow (`https://www.arbeitnow.com/api/job-board-api`):** HTTP 200, clean JSON (`data`), Europe & remote heavy, no `api_total_matches` or structured salary bounds.
- **Decision (`D6`):** Worth keeping as a demo safety-net `@tool` (`search_public_jobs`) triggered only when Adzuna keys are missing, rate-limited, or fail—never merged with Adzuna postings and always explicitly labelled in `run_notes` and the brief.

## 3. LLM Verification (`T1.4`)
- **Primary (`gemini:gemini-2.5-flash`):** Verified live with `with_structured_output` and `bind_tools` (`temperature` omitted because `2.5-flash` uses fixed sampling defaults).
- **Cross-provider Fallback (`groq:qwen/qwen3.8-27b`):** Initially planned `gemini-2.5-pro`, which returned `404 NOT_FOUND` for new keys; replaced with Groq `qwen/qwen3.8-27b` (`ChatGroq` with `reasoning_format="hidden"`), verified live with both `with_structured_output` and `bind_tools`.
