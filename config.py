"""Central configuration for Signal Desk: universe, models, limits, and thresholds."""

from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
BASE_DIR = Path(__file__).resolve().parent
DATA_CACHE_DIR = BASE_DIR / "data_cache"
LLM_CACHE_DIR = BASE_DIR / ".llm_cache"
EVALS_RESULTS_PATH = BASE_DIR / "evals" / "results.json"
FORECASTS_LOG_PATH = BASE_DIR / "forecasts.jsonl"
SHOCKS_PRESETS_PATH = BASE_DIR / "shocks" / "presets.json"

# ---------------------------------------------------------------------------
# Equity Universe & Sectors
# ---------------------------------------------------------------------------
BENCHMARK_TICKER = "^NSEI"
BENCHMARK_NAME = "NIFTY 50"

UNIVERSE: dict[str, str] = {
    "RELIANCE.NS": "Energy/Conglomerate",
    "TCS.NS": "IT",
    "INFY.NS": "IT",
    "HDFCBANK.NS": "Banks",
    "ICICIBANK.NS": "Banks",
    "SBIN.NS": "Banks",
    "ITC.NS": "FMCG",
    "BHARTIARTL.NS": "Telecom",
}

COMPANY_NAMES: dict[str, str] = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "TCS Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India SBI",
    "ITC.NS": "ITC Limited",
    "BHARTIARTL.NS": "Bharti Airtel",
}

SHORT_NAMES: dict[str, str] = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "TCS",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "SBI",
    "ITC.NS": "ITC",
    "BHARTIARTL.NS": "Bharti Airtel",
}

RATE_SENSITIVE_SECTORS: set[str] = {"Banks", "NBFC", "Realty", "Auto"}

# ---------------------------------------------------------------------------
# Current Model IDs (verified from Groq & Gemini official docs)
# ---------------------------------------------------------------------------
# Groq Production Models (https://console.groq.com/docs/models)
GROQ_FAST_MODEL = "openai/gpt-oss-20b"
GROQ_STRONG_MODEL = "openai/gpt-oss-120b"
GROQ_ALT_FAST_MODEL = "qwen/qwen3.8-27b"
GROQ_ALT_STRONG_MODEL = "qwen/qwen3.8-27b"

# Gemini Fallback Models (https://ai.google.dev/gemini-api/docs/models)
GEMINI_FAST_MODEL = "gemini-3.5-flash-lite"
GEMINI_STRONG_MODEL = "gemini-4-hydrogen"

# Approximate USD pricing per 1M tokens (input, output) for cost meter
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
    "qwen/qwen3.8-27b": (0.80, 4.00),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-4-hydrogen": (0.25, 1.00),
}
USD_TO_INR = 85.0

# ---------------------------------------------------------------------------
# Data Fetch & Cache Settings
# ---------------------------------------------------------------------------
QUOTE_TTL_SECONDS = 60
WINDOW_TTL_SECONDS = 900
HTTP_TIMEOUT_SECONDS = 12
LLM_TIMEOUT_SECONDS = 15
MAX_NEWS_PER_TICKER = 15
STALE_DOC_DAYS = 14

MACRO_QUERIES: list[str] = [
    "RBI repo rate",
    "Sensex Nifty today",
]

# ---------------------------------------------------------------------------
# Source Trust Tiers
# ---------------------------------------------------------------------------
TIER_1_DOMAINS: tuple[str, ...] = (
    "nseindia.com",
    "bseindia.com",
    "rbi.org.in",
    "sebi.gov.in",
)

TIER_1_REGULATOR_DOMAINS: tuple[str, ...] = (
    "rbi.org.in",
    "sebi.gov.in",
)

TIER_2_DOMAINS: tuple[str, ...] = (
    "reuters.com",
    "economictimes.indiatimes.com",
    "economictimes.com",
    "livemint.com",
    "business-standard.com",
    "moneycontrol.com",
    "thehindubusinessline.com",
    "ndtvprofit.com",
    "cnbctv18.com",
)

# ---------------------------------------------------------------------------
# Gatekeeper & Citation Thresholds
# ---------------------------------------------------------------------------
CORROBORATION_MIN_SOURCES = 2
CORROBORATION_WINDOW_HOURS = 72
COORDINATED_HYPE_MIN_DOCS = 3
COORDINATED_HYPE_WINDOW_HOURS = 24
COORDINATED_HYPE_SIMILARITY = 80

CITATION_FUZZY_THRESHOLD = 85

# ---------------------------------------------------------------------------
# Forecast & Portfolio Risk Limits
# ---------------------------------------------------------------------------
FORECAST_HORIZON_DAYS = 20  # ~4 trading weeks
PRIOR_MIN = 0.38
PRIOR_MAX = 0.62
JUDGE_MAX_ADJ_PP = 15.0
FINAL_P_MIN = 0.05
FINAL_P_MAX = 0.95
OUTPERFORM_THRESHOLD = 0.55
UNDERPERFORM_THRESHOLD = 0.45

INITIAL_PAPER_CAPITAL_INR = 1_000_000.0  # ₹10,00,000
VOL_SCALE_K = 0.45
MAX_POSITION_WEIGHT = 0.10
MAX_SECTOR_WEIGHT = 0.30
MAX_INVESTED_WEIGHT = 0.85
MIN_POSITION_WEIGHT = 0.02
DRAWDOWN_LIMIT = 0.15
STRESS_MAX_LOSS_LIMIT = 0.12

# ---------------------------------------------------------------------------
# Guardrails & Disclosures
# ---------------------------------------------------------------------------
DISCLAIMER_BANNER = (
    "Educational research tool — not investment advice. Not a SEBI-registered "
    "investment adviser. Paper trades only. Markets carry risk; past performance "
    "and probabilities do not guarantee outcomes."
)

BANNED_PHRASES: list[str] = [
    "guaranteed",
    "sure-shot",
    "sure shot",
    "assured returns",
    "risk-free",
    "risk free",
    "definitely will",
    "buy now",
    "must buy",
    "multibagger",
    "cannot lose",
    "100% safe",
]
