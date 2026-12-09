"""Shared helpers for agents: context building and safe parsing of LLM output into Claims."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import config
from llm.client import CallMeta
from models import Claim, Document, Passage

MAX_PASSAGES = 60


@dataclass
class AgentContext:
    ticker: str
    company: str
    sector: str
    rate_note: str
    passages: list[tuple[Document, Passage]]          # verified only
    metric_passages: list[tuple[Document, Passage]]   # verified market_data only
    calls: list[CallMeta] = field(default_factory=list)

    @property
    def fmt(self) -> dict[str, str]:
        return {"ticker": self.ticker, "company": self.company, "sector": self.sector, "rate_note": self.rate_note}


def build_context(ticker: str, docs: list[Document]) -> AgentContext:
    """Agents only ever receive passages from verified docs for this ticker + verified macro docs."""
    sector = config.UNIVERSE.get(ticker, "Unknown")
    rate = sector in config.RATE_SENSITIVE_SECTORS
    verified = [d for d in docs if d.status == "verified" and (d.ticker == ticker or d.ticker is None)]
    metric = [(d, p) for d in verified if d.source_type == "market_data" and d.ticker == ticker for p in d.passages]
    # newest + most trusted first, capped
    news = sorted((d for d in verified if d.source_type != "market_data"),
                  key=lambda d: (d.trust_tier, -(d.published_at.timestamp() if d.published_at else 0)))
    news_p = [(d, p) for d in news for p in d.passages][: MAX_PASSAGES - len(metric)]
    return AgentContext(
        ticker=ticker, company=config.COMPANY_NAMES.get(ticker, ticker), sector=sector,
        rate_note=(f"the {sector} sector is rate-sensitive: RBI repo-rate changes matter more than usual"
                   if rate else f"the {sector} sector is not classed as rate-sensitive"),
        passages=metric + news_p, metric_passages=metric,
    )


def to_claims(items: Any, default_stance: str = "neutral", limit: int = 12) -> list[Claim]:
    out: list[Claim] = []
    if not isinstance(items, list):
        return out
    for it in items[:limit]:
        if not isinstance(it, dict):
            continue
        stance = it.get("stance", default_stance)
        if stance not in ("bull", "bear", "neutral"):
            stance = default_stance
        try:
            out.append(Claim(text=str(it.get("text", ""))[:400], passage_id=str(it.get("passage_id", "")).strip(),
                             quote=str(it.get("quote", ""))[:400], stance=stance))
        except Exception:  # noqa: BLE001
            continue
    return out
