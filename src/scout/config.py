"""Centralised configuration, thresholds, and market rules for Talent Market Scout.

Every magic number lives here with a short rationale so thresholds can be explained,
calibrated, and adjusted in one place without touching node or analysis logic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Project root & paths
ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env", override=True)

FIXTURES_DIR = ROOT_DIR / "fixtures"
OUTPUTS_DIR = ROOT_DIR / "outputs"
SAMPLES_DIR = ROOT_DIR / "samples"
STORE_PATH = ROOT_DIR / ".scout_store.json"

# ---------------------------------------------------------------------------
# LLM configuration (cross-provider: Gemini primary + Groq fallback)
# ---------------------------------------------------------------------------
PRIMARY_MODEL = os.getenv("SCOUT_PRIMARY_MODEL", "gemini:gemini-2.5-flash")  # Fast primary tier
FALLBACK_MODEL = os.getenv("SCOUT_FALLBACK_MODEL", "groq:qwen/qwen3.8-27b")  # Cross-provider fallback tier on error/malformed output
LLM_TEMPERATURE = 0.0  # Deterministic extraction and structured outputs
LLM_TIMEOUT_SECONDS = 45.0  # Guard against hung LLM API calls
LLM_SCHEMA_MAX_RETRIES = 2  # Validation-error rewrite retries before switching to fallback model

# Approximate public pricing (USD per 1M tokens) for run_notes cost telemetry.
# Marked as approximate in run_notes; updated easily here if pricing changes.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini:gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "groq:qwen/qwen3.8-27b": (0.20, 0.60),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "groq:llama-3.3-70b-versatile": (0.59, 0.79),
}

# ---------------------------------------------------------------------------
# Fetch & batching guardrails
# ---------------------------------------------------------------------------
DEFAULT_TARGET_POSTINGS = 200  # Meets >=120 relevant threshold for top demand outlook after relevance filtering
MAX_POSTINGS_CAP = 400  # Hard upper cap per run to bound latency and token spend
MAX_TOOL_CALLS_PER_ROUND = 8  # Prevents runaway tool-calling loops inside fetch_agent <-> ToolNode
ADZUNA_RESULTS_PER_PAGE = 50  # Verified max results per page on Adzuna API
ADZUNA_TIMEOUT_SECONDS = 10.0  # HTTP timeout per Adzuna API request
API_MAX_RETRIES = 3  # Exponential backoff retries on timeout, 429, and 5xx
EXTRACTION_BATCH_SIZE = 40  # Batch size per Send() worker; handles 200-400+ postings cleanly inside context window

# ---------------------------------------------------------------------------
# Graph routing & HITL caps
# ---------------------------------------------------------------------------
MAX_CLARIFICATION_ROUNDS = 2  # At most 2 clarification passes before logging an assumption and proceeding
MAX_BROADEN_RETRIES = 2  # Assessment requirement: broaden and re-fetch at most twice
SUFFICIENCY_MIN_RELEVANT = 20  # Twice the Medium confidence floor (10); catches thin markets without wasting retries

# ---------------------------------------------------------------------------
# Confidence tag thresholds (Section 9.2 of spec)
# 30 = conventional threshold for stable summary statistics; 10 = minimum directional sample.
# ---------------------------------------------------------------------------
HIGH_VOLUME_MIN = 30
MEDIUM_VOLUME_MIN = 10

HIGH_SALARY_DISCLOSED_MIN = 30
MEDIUM_SALARY_DISCLOSED_MIN = 10
HIGH_SALARY_DISCLOSURE_RATE_MIN = 0.30  # >=30% disclosure reduces selection bias in reported pay
MEDIUM_SALARY_DISCLOSURE_RATE_MIN = 0.10
HIGH_SALARY_SPREAD_MAX = 0.50  # IQR/median <= 0.50 indicates consistent pay evidence; wider caps at Medium

HIGH_SKILL_SHARE_MIN = 0.25  # Top skills appearing in >=25% of >=30 postings carry High confidence
MEDIUM_SKILL_SHARE_MIN = 0.10

# ---------------------------------------------------------------------------
# Hiring outlook heuristic bands (Section 8.8 of spec, calibrated for 500-char snippets)
# ---------------------------------------------------------------------------
DEMAND_MED_MIN_POSTINGS = 40
DEMAND_MED_MIN_EMPLOYERS = 10
DEMAND_HIGH_MIN_POSTINGS = 120
DEMAND_HIGH_MIN_EMPLOYERS = 18

STRINGENCY_LOW_MAX_SKILLS = 3.0  # Median extracted skills per ~500-char snippet
STRINGENCY_LOW_MAX_SENIOR_SHARE = 0.20
STRINGENCY_HIGH_MIN_SKILLS = 5.0  # Calibrated for truncated snippets rather than full multi-page JDs
STRINGENCY_HIGH_MIN_SENIOR_SHARE = 0.40

# ---------------------------------------------------------------------------
# Compensation normalization & outlier removal
# ---------------------------------------------------------------------------
SALARY_PERIOD_MULTIPLIERS: dict[str, int] = {
    "annual": 1,
    "monthly": 12,  # 12 months/year
    "weekly": 52,   # 52 weeks/year
    "daily": 260,   # 5 days * 52 weeks
    "hourly": 2080, # 40 hrs/week * 52 weeks (standard US full-time convention)
}
SALARY_IQR_OUTLIER_FACTOR = 1.5  # Standard Tukey 1.5*IQR fence to drop extreme parsing errors/outliers

# Plausibility bands per market currency for period classification from raw magnitude:
# (hourly_max, daily_max, weekly_max, monthly_max, annual_min, annual_max)
@dataclass(frozen=True)
class MarketConfig:
    country_code: str
    country_name: str
    currency: str
    hourly_max: float
    daily_max: float
    weekly_max: float
    monthly_max: float
    annual_min: float
    annual_max: float


MARKETS: dict[str, MarketConfig] = {
    "in": MarketConfig("in", "India", "INR", hourly_max=5_000, daily_max=20_000, weekly_max=45_000, monthly_max=250_000, annual_min=150_000, annual_max=30_000_000),
    "us": MarketConfig("us", "United States", "USD", hourly_max=250, daily_max=1_800, weekly_max=4_500, monthly_max=25_000, annual_min=25_001, annual_max=1_200_000),
    "gb": MarketConfig("gb", "United Kingdom", "GBP", hourly_max=200, daily_max=1_400, weekly_max=3_500, monthly_max=20_000, annual_min=20_001, annual_max=900_000),
    "ca": MarketConfig("ca", "Canada", "CAD", hourly_max=250, daily_max=1_800, weekly_max=4_500, monthly_max=25_000, annual_min=25_001, annual_max=1_200_000),
    "au": MarketConfig("au", "Australia", "AUD", hourly_max=280, daily_max=2_000, weekly_max=5_000, monthly_max=28_000, annual_min=28_001, annual_max=1_300_000),
    "de": MarketConfig("de", "Germany", "EUR", hourly_max=200, daily_max=1_400, weekly_max=3_500, monthly_max=20_000, annual_min=20_001, annual_max=900_000),
    "fr": MarketConfig("fr", "France", "EUR", hourly_max=200, daily_max=1_400, weekly_max=3_500, monthly_max=20_000, annual_min=20_001, annual_max=900_000),
    "nl": MarketConfig("nl", "Netherlands", "EUR", hourly_max=200, daily_max=1_400, weekly_max=3_500, monthly_max=20_000, annual_min=20_001, annual_max=900_000),
    "sg": MarketConfig("sg", "Singapore", "SGD", hourly_max=250, daily_max=1_800, weekly_max=4_500, monthly_max=25_000, annual_min=25_001, annual_max=1_200_000),
    "za": MarketConfig("za", "South Africa", "ZAR", hourly_max=1_500, daily_max=8_000, weekly_max=25_000, monthly_max=150_000, annual_min=150_001, annual_max=10_000_000),
    "br": MarketConfig("br", "Brazil", "BRL", hourly_max=500, daily_max=3_000, weekly_max=10_000, monthly_max=45_000, annual_min=45_001, annual_max=2_500_000),
    "pl": MarketConfig("pl", "Poland", "PLN", hourly_max=600, daily_max=3_500, weekly_max=12_000, monthly_max=50_000, annual_min=50_001, annual_max=2_000_000),
}

# Dated static FX rates relative to 1 USD (approximate, documented in run_notes when used)
FX_AS_OF = "2026-12-14"
FX_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 84.8,
    "GBP": 0.79,
    "EUR": 0.95,
    "CAD": 1.42,
    "AUD": 1.57,
    "SGD": 1.35,
    "ZAR": 17.8,
    "BRL": 6.0,
    "PLN": 4.05,
}

# Allowlisted alphanumeric tokens permitted in LLM narrative prose (not treated as ungrounded metrics)
ALLOWED_ALPHA_DIGIT_TOKENS: set[str] = {
    "B2B", "B2C", "SaaS", "Web3", "S3", "EC2", "ECS", "EKS", "IAM",
    "Python 3", "React 18", "Vue 3", "Angular 2", "ES6", "HTML5", "CSS3",
    "OAuth2", "OAuth 2.0", "HTTP/2", "HTTP2", "Tier-1", "Fortune 500",
    "Top 10", "ISO 27001", "SOC2", "SOC 2", "24/7", "401k", "L1", "L2", "L3",
    "GPT-4", "Gemini 2.5", "K8s", "C++", "C#", "F#",
}
