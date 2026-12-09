"""Pydantic data models for Signal Desk."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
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
    """A citable 1-3 sentence passage within a document."""

    id: str  # e.g. "D7:P2"
    text: str


class Flag(BaseModel):
    """A Gatekeeper risk or manipulation flag attached to a document."""

    code: str
    detail: str
    evidence: str = ""


class Document(BaseModel):
    """A market, news, regulatory, or user-submitted document in the feed."""

    id: str  # e.g. "D7"
    ticker: str | None = None  # None = macro/market-wide
    title: str
    source_name: str
    source_type: SourceType
    url: str | None = None
    published_at: datetime | None = None
    fetched_at: datetime
    text: str
    trust_tier: int = Field(ge=1, le=3)
    status: Status = "unverified"
    flags: list[Flag] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)


class Quote(BaseModel):
    """Live market quote for an NSE equity or index."""

    ticker: str
    price: float
    prev_close: float | None = None
    change_pct: float
    currency: str = "INR"
    timestamp_ist: str
    source: str = "yfinance (Yahoo Finance)"
    is_stale_fallback: bool = False
    stale_note: str | None = None


class MarketMetrics(BaseModel):
    """Deterministic quantitative metrics computed from live price windows."""

    ticker: str
    as_of_ist: str
    last_price: float
    benchmark_price: float
    ret_4w_pct: float
    benchmark_ret_4w_pct: float
    rel_ret_4w_pct: float
    ret_3m_pct: float
    benchmark_ret_3m_pct: float
    rel_ret_3m_pct: float
    vol_20d_ann_pct: float
    vol_60d_ann_pct: float
    vol_daily_pct: float
    beta_6m: float
    max_drawdown_6m_pct: float
    dist_from_6m_high_pct: float
    pe_ratio: float | None = None
    market_cap_inr_cr: float | None = None
    is_stale_fallback: bool = False
    stale_note: str | None = None


class Claim(BaseModel):
    """An atomic factual or analytical claim tied to a specific passage."""

    text: str
    passage_id: str
    quote: str
    stance: Literal["bull", "bear", "neutral"] = "neutral"
    verified: bool = False
    fail_reason: str | None = None


class Argument(BaseModel):
    """Debate points and rebuttals produced by a single research agent."""

    agent: str
    points: list[Claim] = Field(default_factory=list)
    rebuttal: list[Claim] = Field(default_factory=list)


class Forecast(BaseModel):
    """Calibrated 4-week outperformance forecast vs NIFTY 50."""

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


class Position(BaseModel):
    """A paper portfolio allocation."""

    ticker: str
    sector: str
    weight: float
    value_inr: float
    final_p: float
    ann_vol_pct: float
    beta: float


class StressTestResult(BaseModel):
    """Portfolio impact under a single deterministic stress scenario."""

    scenario: str
    description: str
    pnl_inr: float
    pnl_pct: float


class LedgerEntry(BaseModel):
    """A paper rebalancing record (no real orders)."""

    timestamp_ist: str
    ticker: str
    prev_weight: float
    new_weight: float
    delta_weight: float
    reason: str
    label: str = "PAPER — NO REAL ORDERS"


class PortfolioState(BaseModel):
    """Complete risk-managed paper portfolio snapshot."""

    capital_inr: float
    invested_weight: float
    cash_weight: float
    cash_inr: float
    positions: list[Position] = Field(default_factory=list)
    sector_weights: dict[str, float] = Field(default_factory=dict)
    portfolio_ann_vol_pct: float = 0.0
    var_1d_95_pct: float = 0.0
    var_1d_95_inr: float = 0.0
    portfolio_beta: float = 0.0
    drawdown_from_peak_pct: float = 0.0
    drawdown_halved: bool = False
    stress_tests: list[StressTestResult] = Field(default_factory=list)
    worst_stress_pct: float = 0.0
    stress_scaled_down: bool = False
    limits_log: list[str] = Field(default_factory=list)
    ledger: list[LedgerEntry] = Field(default_factory=list)


class TraceStep(BaseModel):
    """Execution telemetry for one pipeline stage."""

    step: str
    duration_ms: float
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    status: str = "ok"
    detail: str = ""


class RunResult(BaseModel):
    """Output of a full Signal Desk analysis pipeline run for a ticker."""

    ticker: str
    quote: Quote
    metrics: MarketMetrics
    metric_doc_id: str
    documents: list[Document] = Field(default_factory=list)
    claims_pool: list[Claim] = Field(default_factory=list)
    arguments: list[Argument] = Field(default_factory=list)
    forecast: Forecast | None = None
    dropped_claims: list[Claim] = Field(default_factory=list)
    citation_integrity: float = 1.0
    verified_claim_count: int = 0
    total_claim_count: int = 0
    explanation: str = ""
    explanation_lang: str = "en"
    llm_available: bool = True
    llm_notice: str | None = None
    trace: list[TraceStep] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
