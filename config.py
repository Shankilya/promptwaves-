"""Central configuration: universe, sources, limits, thresholds and model IDs.

Model IDs live here and nowhere else. Checked against the Groq and Google
model pages on 2026-12-09.
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
APP_NAME = "Signal Desk"

# ---------------------------------------------------------------- universe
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
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "ITC.NS": "ITC Limited",
    "BHARTIARTL.NS": "Bharti Airtel",
}

BENCHMARK = "^NSEI"
BENCHMARK_NAME = "NIFTY 50"
RATE_SENSITIVE_SECTORS = {"Banks", "NBFC", "Realty", "Auto"}

# ---------------------------------------------------------------- data
QUOTE_TTL_S = 60
WINDOW_TTL_S = 15 * 60
NEWS_TTL_S = 10 * 60
HTTP_TIMEOUT_S = 10
WINDOW_PERIOD = "6mo"
WINDOW_INTERVAL = "1d"
DATA_CACHE_DIR = "data_cache"

NEWS_MAX_PER_TICKER = 15
NEWS_STALE_DAYS = 14
MACRO_QUERIES = ["RBI repo rate", "Sensex Nifty today"]
GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"

# domain -> (source_type, tier)
TIER1_DOMAINS: dict[str, str] = {
    "nseindia.com": "exchange_filing",
    "bseindia.com": "exchange_filing",
    "rbi.org.in": "regulator",
    "sebi.gov.in": "regulator",
}
TIER2_DOMAINS = {
    "reuters.com", "economictimes.indiatimes.com", "economictimes.com", "livemint.com",
    "business-standard.com", "moneycontrol.com", "thehindubusinessline.com",
    "ndtvprofit.com", "cnbctv18.com",
}
# Google News RSS gives publisher names, not domains; map common names too.
TIER2_PUBLISHER_NAMES = {
    "reuters", "the economic times", "economic times", "mint", "livemint",
    "business standard", "moneycontrol", "moneycontrol.com", "the hindu businessline",
    "businessline", "ndtv profit", "cnbctv18", "cnbc tv18", "cnbctv18.com",
}
SOURCE_TYPE_TIER: dict[str, int] = {
    "exchange_filing": 1, "regulator": 1, "market_data": 1,
    "reputable_news": 2, "other_news": 3, "social": 3, "user_submitted": 3,
}

# ---------------------------------------------------------------- forecast
HORIZON_DAYS = 20
PRIOR_CLAMP = (0.38, 0.62)
ADJ_LIMIT_PP = 15
FINAL_CLAMP = (0.05, 0.95)
OUTPERFORM_AT = 0.55
UNDERPERFORM_AT = 0.45

# ---------------------------------------------------------------- risk
PAPER_CAPITAL_INR = 1_000_000
SIZING_K = 0.6
MAX_POSITION = 0.10
MAX_SECTOR = 0.30
MAX_INVESTED = 0.85
MIN_POSITION = 0.02
DRAWDOWN_HALVE_AT = 0.15
STRESS_WORST_MAX_LOSS = 0.12
VAR_CONFIDENCE = 0.95
# Instant shocks: stock move = beta * market + sector move. "*" = every other sector.
STRESS_SCENARIOS: list[dict] = [
    {"name": "NIFTY −10%", "market": -0.10, "sectors": {}},
    {"name": "RBI +50bp hike", "market": 0.0,
     "sectors": {"Banks": -0.04, "NBFC": -0.04, "Realty": -0.05, "Auto": -0.05, "IT": -0.01, "FMCG": -0.01,
                 "*": -0.02}},
    {"name": "IT sector −15% (US slowdown)", "market": 0.0, "sectors": {"IT": -0.15}},
    {"name": "Oil +20%", "market": 0.0, "sectors": {"Energy/Conglomerate": 0.03, "*": -0.02}},
]

# ---------------------------------------------------------------- LLM
LLM_TIMEOUT_S = 20
LLM_CALL_BUDGET_S = 25      # stop trying further providers for one call after this long
LLM_SHORT_WAIT_S = 3.0      # a 429 asking to wait this long or less is waited out, then retried
LLM_MAX_RETRIES = 2
# Groq primary
GROQ_MODEL_STRONG = "openai/gpt-oss-120b"   # debate, judge, extractor
GROQ_MODEL_FAST = "openai/gpt-oss-20b"      # classifier, translation
# Gemini fallback
GEMINI_MODEL_STRONG = "gemini-3.8-flash"
GEMINI_MODEL_FAST = "gemini-3.5-flash-lite"
# NVIDIA API catalog, OpenAI-compatible (second fallback, e.g. when Gemini hits its rate limit).
# IDs taken from GET https://integrate.api.nvidia.com/v1/models on 2026-12-09.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL_STRONG = "mistralai/mistral-large-4-1t-a52b"
NVIDIA_MODEL_FAST = "nvidia/nemotron-3.5-lightning-30b-a3b"

# Fallback chain per tier, tried in order (provider order Groq -> Gemini -> NVIDIA is kept).
# Measured 9 Dec 2026: Groq allows 8,000 tokens/min per model and one analysis needs ~20-25k, so the strong
# tier must spill over; gemini-3.8-flash and mistral-large-4 took >30 s on a 1.7k-token prompt, so the fast
# models of each provider are tried before the slow ones.
LLM_CHAIN: dict[str, list[tuple[str, str]]] = {
    "strong": [("groq", GROQ_MODEL_STRONG), ("groq", GROQ_MODEL_FAST), ("gemini", GEMINI_MODEL_FAST),
               ("gemini", GEMINI_MODEL_STRONG), ("nvidia", NVIDIA_MODEL_FAST), ("nvidia", NVIDIA_MODEL_STRONG)],
    "fast": [("groq", GROQ_MODEL_FAST), ("gemini", GEMINI_MODEL_FAST), ("groq", GROQ_MODEL_STRONG),
             ("nvidia", NVIDIA_MODEL_FAST)],
    # "alt": strong-quality work started on a different rate-limit bucket, so parallel debate calls
    # don't all hit the same Groq model's 8k tokens/min at once
    "alt": [("groq", GROQ_MODEL_FAST), ("groq", GROQ_MODEL_STRONG), ("gemini", GEMINI_MODEL_FAST),
            ("gemini", GEMINI_MODEL_STRONG), ("nvidia", NVIDIA_MODEL_FAST), ("nvidia", NVIDIA_MODEL_STRONG)],
}
# USD per 1M tokens (input, output); Gemini prices to be confirmed in Phase 3
MODEL_PRICES_USD: dict[str, tuple[float, float]] = {
    GROQ_MODEL_STRONG: (0.33, 0.71),
    GROQ_MODEL_FAST: (0.17, 0.36),
}
USD_INR = 84.0

DISCLAIMER = (
    "📚 Educational research tool — not investment advice. Not a SEBI-registered "
    "investment adviser. Paper trades only. Markets carry risk; past performance and "
    "probabilities do not guarantee outcomes."
)
