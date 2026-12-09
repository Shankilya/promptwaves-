"""Central configuration for Signal Desk."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_CACHE_DIR = BASE_DIR / "data_cache"
FORECAST_LOG_PATH = BASE_DIR / "forecasts.jsonl"
EVALS_OUTPUT_PATH = BASE_DIR / "evals" / "results.json"
PRESETS_PATH = BASE_DIR / "shocks" / "presets.json"
LLM_CACHE_DIR = BASE_DIR / ".cache" / "llm"

# Universe: 8 NIFTY 50 stocks with sectors and search names
UNIVERSE: dict[str, dict[str, str]] = {
    "RELIANCE.NS": {
        "name": "Reliance Industries",
        "sector": "Energy/Conglomerate",
        "news_query": "Reliance Industries",
    },
    "TCS.NS": {
        "name": "Tata Consultancy Services",
        "sector": "IT",
        "news_query": "TCS",
    },
    "INFY.NS": {
        "name": "Infosys",
        "sector": "IT",
        "news_query": "Infosys",
    },
    "HDFCBANK.NS": {
        "name": "HDFC Bank",
        "sector": "Banks",
        "news_query": "HDFC Bank",
    },
    "ICICIBANK.NS": {
        "name": "ICICI Bank",
        "sector": "Banks",
        "news_query": "ICICI Bank",
    },
    "SBIN.NS": {
        "name": "State Bank of India",
        "sector": "Banks",
        "news_query": "SBI State Bank of India",
    },
    "ITC.NS": {
        "name": "ITC Limited",
        "sector": "FMCG",
        "news_query": "ITC",
    },
    "BHARTIARTL.NS": {
        "name": "Bharti Airtel",
        "sector": "Telecom",
        "news_query": "Bharti Airtel",
    },
}

TICKERS: list[str] = list(UNIVERSE.keys())
SECTORS: dict[str, str] = {t: meta["sector"] for t, meta in UNIVERSE.items()}
COMPANY_NAMES: dict[str, str] = {t: meta["name"] for t, meta in UNIVERSE.items()}
NEWS_QUERIES: dict[str, str] = {t: meta["news_query"] for t, meta in UNIVERSE.items()}

BENCHMARK_TICKER = "^NSEI"
BENCHMARK_NAME = "NIFTY 50"
RATE_SENSITIVE_SECTORS = {"Banks", "NBFC", "Realty", "Auto"}

MACRO_NEWS_QUERIES: list[str] = [
    "RBI repo rate",
    "Sensex Nifty today",
]

# LLM Model IDs (single source of truth, verified against live provider endpoints)
GROQ_FAST_MODEL = "qwen/qwen3.8-27b"
GROQ_STRONG_MODEL = "openai/gpt-oss-120b"
GEMINI_FAST_MODEL = "gemini-3.5-flash-lite"
GEMINI_STRONG_MODEL = "gemini-3.5-flash"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_FAST_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
NVIDIA_STRONG_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

# Approximate token pricing (USD per 1M tokens) for cost estimation
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    GROQ_FAST_MODEL: (0.10, 0.20),
    GROQ_STRONG_MODEL: (0.15, 0.60),
    GEMINI_FAST_MODEL: (0.075, 0.30),
    GEMINI_STRONG_MODEL: (0.15, 0.60),
    NVIDIA_FAST_MODEL: (0.05, 0.10),
    NVIDIA_STRONG_MODEL: (0.15, 0.40),
}
USD_TO_INR = 85.0

# Timeouts & retries
HTTP_TIMEOUT_SECONDS = 8
LLM_TIMEOUT_SECONDS = 8
LLM_MAX_RETRIES = 1

# Cache TTLs
QUOTE_TTL_SECONDS = 60
WINDOW_TTL_SECONDS = 900  # 15 minutes
NEWS_TTL_SECONDS = 300    # 5 minutes

# Source trust domain mapping
TIER1_REGULATOR_DOMAINS: set[str] = {"rbi.org.in", "sebi.gov.in"}
TIER1_EXCHANGE_DOMAINS: set[str] = {"nseindia.com", "bseindia.com"}
TIER2_REPUTABLE_DOMAINS: set[str] = {
    "reuters.com",
    "economictimes.indiatimes.com",
    "economictimes.com",
    "livemint.com",
    "business-standard.com",
    "moneycontrol.com",
    "thehindubusinessline.com",
    "ndtvprofit.com",
    "cnbctv18.com",
}

# Reputable outlet display names -> domain hints (for Google News RSS publisher URLs / titles)
REPUTABLE_OUTLET_NAMES: dict[str, str] = {
    "reuters": "reuters.com",
    "the economic times": "economictimes.indiatimes.com",
    "economic times": "economictimes.indiatimes.com",
    "mint": "livemint.com",
    "livemint": "livemint.com",
    "business standard": "business-standard.com",
    "moneycontrol": "moneycontrol.com",
    "the hindu businessline": "thehindubusinessline.com",
    "businessline": "thehindubusinessline.com",
    "ndtv profit": "ndtvprofit.com",
    "cnbc-tv18": "cnbctv18.com",
    "cnbctv18": "cnbctv18.com",
}

# Gatekeeper thresholds
STALE_DAYS = 14
CORROBORATION_WINDOW_HOURS = 72
CORROBORATION_MIN_SOURCES = 2
COORDINATED_HYPE_WINDOW_HOURS = 24
COORDINATED_HYPE_MIN_DOCS = 3
COORDINATED_HYPE_SIMILARITY = 80
MAX_NEWS_PER_TICKER = 15

# Citation verification
CITATION_FUZZY_THRESHOLD = 85

# Forecast parameters
HORIZON_TRADING_DAYS = 20  # ~4 weeks
PRIOR_CLAMP_MIN = 0.38
PRIOR_CLAMP_MAX = 0.62
JUDGE_ADJ_MIN_PP = -15.0
JUDGE_ADJ_MAX_PP = 15.0
FINAL_P_CLAMP_MIN = 0.05
FINAL_P_CLAMP_MAX = 0.95
OUTPERFORM_THRESHOLD = 0.55
UNDERPERFORM_THRESHOLD = 0.45

# Risk & portfolio parameters
INITIAL_CAPITAL_INR = 1_000_000.0  # ₹10,00,000
SIZING_K = 0.25
MAX_POSITION_WEIGHT = 0.10
MAX_SECTOR_WEIGHT = 0.30
MAX_INVESTED_WEIGHT = 0.85  # >= 15% cash
MIN_POSITION_WEIGHT = 0.02
DRAWDOWN_LIMIT = 0.15
STRESS_WORST_CASE_LIMIT = 0.12
