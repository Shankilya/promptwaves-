"""Pydantic data models for Signal Desk."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal[
    "exchange_filing",
    "regulator",
    "market_data",
    "reputable_news",
    "other_news",
    "social",
    "user_submitted",
]
Status = Literal["verified", "unverified", "quarantined"]


class Passage(BaseModel):
    id: str  # e.g. "D7:P2"
    text: str


class Flag(BaseModel):
    code: str  # PROMPT_INJECTION | HIDDEN_TEXT | UNCORROBORATED_MATERIAL_CLAIM | COORDINATED_HYPE | RUMOUR | LOW_TRUST_SOURCE | STALE
    detail: str
    evidence: str = ""  # matched snippet, truncated + escaped


class Document(BaseModel):
    id: str  # e.g. "D7"
    ticker: str | None = None  # None = macro / market-wide
    title: str
    source_name: str
    source_type: SourceType
    url: str | None = None
    published_at: datetime | None = None
    fetched_at: datetime
    text: str
    trust_tier: int = 3  # 1 best .. 3 worst
    status: Status = "unverified"
    flags: list[Flag] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)
    domain: str | None = None
    corroboration_note: str | None = None


class Claim(BaseModel):
    text: str
    passage_id: str
    quote: str
    stance: Literal["bull", "bear", "neutral"] = "neutral"
    verified: bool = False
    fail_reason: str | None = None


class Argument(BaseModel):
    agent: str
    points: list[Claim] = Field(default_factory=list)
    rebuttal: list[Claim] = Field(default_factory=list)


class Forecast(BaseModel):
    ticker: str
    horizon_days: int = 20
    benchmark: str = "^NSEI"
    prior_p: float
    adjustment_pp: float
    final_p: float
    direction: Literal["outperform", "underperform", "neutral"]
    thesis: str
    key_reasons: list[Claim] = Field(default_factory=list)
    what_would_change_my_mind: list[str] = Field(default_factory=list)
    confidence_note: str = ""
    created_at: datetime
    price_at_forecast: float
    benchmark_at_forecast: float


class MarketQuote(BaseModel):
    ticker: str
    company_name: str
    last_price: float
    prev_close: float
    change_pct: float
    timestamp_ist: str
    source: str = "yfinance (Yahoo Finance)"
    is_stale_fallback: bool = False
    stale_note: str | None = None


class MarketMetrics(BaseModel):
    ticker: str
    ret_4w_pct: float
    nifty_ret_4w_pct: float
    rel_ret_4w_pct: float
    ret_3m_pct: float
    nifty_ret_3m_pct: float
    rel_ret_3m_pct: float
    vol_20d_ann_pct: float
    vol_60d_ann_pct: float
    vol_daily_pct: float
    beta_6m: float
    max_drawdown_6m_pct: float
    dist_from_6m_high_pct: float
    pe_ratio: float | None = None
    market_cap_cr: float | None = None
    fetched_at_ist: str
    is_stale_fallback: bool = False
    stale_note: str | None = None


class TraceStep(BaseModel):
    step: str
    duration_ms: int
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    status: Literal["ok", "cached", "fallback", "skipped", "error"] = "ok"
    detail: str = ""


class Position(BaseModel):
    ticker: str
    company_name: str
    sector: str
    final_p: float
    ann_vol: float
    raw_weight: float
    target_weight: float
    value_inr: float
    shares_est: float
    last_price: float


class StressTestResult(BaseModel):
    scenario: str
    description: str
    portfolio_pnl_inr: float
    portfolio_pnl_pct: float


class LedgerEntry(BaseModel):
    timestamp_ist: str
    ticker: str
    action: str
    prev_weight_pct: float
    new_weight_pct: float
    reason: str
    label: str = "PAPER — NO REAL ORDERS"


class PortfolioSnapshot(BaseModel):
    capital_inr: float
    invested_weight: float
    cash_weight: float
    cash_inr: float
    positions: list[Position] = Field(default_factory=list)
    sector_weights: dict[str, float] = Field(default_factory=dict)
    portfolio_vol_ann_pct: float = 0.0
    var_1d_95_pct: float = 0.0
    var_1d_95_inr: float = 0.0
    portfolio_beta: float = 0.0
    peak_equity_inr: float = 1_000_000.0
    current_equity_inr: float = 1_000_000.0
    drawdown_pct: float = 0.0
    drawdown_halved: bool = False
    stress_scaled: bool = False
    limit_logs: list[str] = Field(default_factory=list)
    stress_tests: list[StressTestResult] = Field(default_factory=list)
    worst_stress_pct: float = 0.0


class RunResult(BaseModel):
    ticker: str
    quote: MarketQuote
    metrics: MarketMetrics
    documents: list[Document] = Field(default_factory=list)
    claims_pool: list[Claim] = Field(default_factory=list)
    arguments: list[Argument] = Field(default_factory=list)
    forecast: Forecast | None = None
    dropped_claims: list[Claim] = Field(default_factory=list)
    citation_integrity: float = 1.0
    verified_claim_count: int = 0
    total_claim_count: int = 0
    explanation_en: str = ""
    explanation_localized: str = ""
    language: Literal["en", "hi", "mr"] = "en"
    llm_available: bool = True
    llm_notice: str | None = None
    trace: list[TraceStep] = Field(default_factory=list)
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost_usd: float = 0.0
    total_cost_inr: float = 0.0
