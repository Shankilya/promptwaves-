"""Pydantic data models shared across the app."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal["exchange_filing", "regulator", "market_data", "reputable_news",
                     "other_news", "social", "user_submitted"]
Status = Literal["verified", "unverified", "quarantined"]
Stance = Literal["bull", "bear", "neutral"]

STATUS_RANK: dict[str, int] = {"verified": 0, "unverified": 1, "quarantined": 2}


class Flag(BaseModel):
    code: str  # PROMPT_INJECTION | HIDDEN_TEXT | UNCORROBORATED_MATERIAL_CLAIM | ...
    detail: str
    evidence: str = ""


class Passage(BaseModel):
    id: str  # "D7:P2"
    text: str


class Document(BaseModel):
    id: str = ""  # "D7", assigned by FeedStore
    ticker: str | None = None  # None = macro / market-wide
    title: str
    source_name: str
    source_type: SourceType
    url: str | None = None
    source_domain: str | None = None  # publisher domain when url is a redirect (e.g. Google News)
    published_at: datetime | None = None
    fetched_at: datetime
    text: str
    trust_tier: int = 3
    status: Status = "unverified"
    flags: list[Flag] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)
    shock: bool = False  # added through the Shock Console (removed by "Reset feed to live")

    def downgrade(self, status: Status) -> None:
        """Status can only get worse."""
        if STATUS_RANK[status] > STATUS_RANK[self.status]:
            self.status = status


class Claim(BaseModel):
    text: str
    passage_id: str
    quote: str
    stance: Stance = "neutral"
    verified: bool = False
    fail_reason: str | None = None


class Argument(BaseModel):
    agent: str
    points: list[Claim] = Field(default_factory=list)
    rebuttal: list[Claim] = Field(default_factory=list)
    fallback: bool = False  # agent's LLM call failed: points are verified evidence-pool claims for this side


class Forecast(BaseModel):
    ticker: str
    horizon_days: int = 20
    benchmark: str = "^NSEI"
    prior_p: float
    adjustment_pp: float = 0.0
    final_p: float
    direction: Literal["outperform", "underperform", "neutral"] = "neutral"
    thesis: str = ""
    key_reasons: list[Claim] = Field(default_factory=list)
    what_would_change_my_mind: list[str] = Field(default_factory=list)
    created_at: datetime
    price_at_forecast: float | None = None
    benchmark_at_forecast: float | None = None


class TraceStep(BaseModel):
    step: str
    ms: int = 0
    status: str = "ok"  # ok | fallback | skipped | error
    model: str = ""
    provider: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    cached_calls: int = 0
    llm_calls: int = 0
    note: str = ""


class RunResult(BaseModel):
    ticker: str
    forecast: Forecast
    prior_detail: dict[str, float] = Field(default_factory=dict)
    claims: list[Claim] = Field(default_factory=list)          # verified claim pool
    arguments: dict[str, Argument] = Field(default_factory=dict)  # verified points only
    dropped: list[dict] = Field(default_factory=list)           # {"agent", "claim"}
    total_claims: int = 0
    kept_claims: int = 0
    citation_integrity: float = 1.0
    summary: str = ""
    what_could_go_wrong: list[str] = Field(default_factory=list)
    confidence_note: str = ""
    guardrail_rewrites: list[str] = Field(default_factory=list)
    gate_summary: dict[str, int] = Field(default_factory=dict)
    llm_available: bool = True
    notices: list[str] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    total_ms: int = 0
    created_at: datetime
    metrics: "Metrics | None" = None
    new_doc_ids: list[str] = Field(default_factory=list)
    what_changed: list[Claim] = Field(default_factory=list)  # judge's cited explanation of the new evidence


class Quote(BaseModel):
    ticker: str
    price: float
    change_pct: float
    as_of: datetime  # IST
    source: str = "yfinance (Yahoo Finance)"
    stale: bool = False  # served from last-good snapshot


class Metrics(BaseModel):
    ticker: str
    ret_4w: float
    ret_3m: float
    bench_ret_4w: float
    bench_ret_3m: float
    rel_ret_4w: float
    rel_ret_3m: float
    vol_20d: float  # annualised
    vol_60d: float  # annualised
    vol_daily: float  # 60d daily stdev
    beta_6m: float
    max_drawdown_6m: float
    dist_from_high_6m: float
    pe: float | None = None
    market_cap: float | None = None
    fetched_at: datetime
    stale: bool = False


RunResult.model_rebuild()
