"""Evidence extractor: verified passages -> atomic cited claims. Deterministic fallback from metrics."""
from __future__ import annotations

import re

from agents import prompts
from agents.common import AgentContext, to_claims
from llm.client import LLMClient
from models import Claim, Metrics


def extract(ctx: AgentContext, llm: LLMClient) -> list[Claim]:
    system = prompts.EXTRACTOR.format(**ctx.fmt)
    user = f"Ticker: {ctx.ticker}\n{prompts.evidence_block(ctx.passages)}"
    data, meta = llm.complete_json("extract", system, user, tier="strong", max_tokens=2500)
    ctx.calls.append(meta)
    return to_claims((data if isinstance(data, dict) else {}).get("claims"), limit=12)


_FIRST_SENTENCE = re.compile(r"^(.*?)\s*\(yfinance")


def metric_claims(ctx: AgentContext, m: Metrics | None) -> list[Claim]:
    """Deterministic claims straight from metric passages (used by Quant fallback when the LLM is down)."""
    out: list[Claim] = []
    if m is None:
        return out
    stance_by_prefix = {
        "4-week return": "bull" if m.rel_ret_4w > 0 else "bear",
        "3-month return": "bull" if m.rel_ret_3m > 0 else "bear",
        "Distance from 6-month high": "bull" if m.dist_from_high_6m > -0.05 else "bear",
    }
    for _, p in ctx.metric_passages:
        head = _FIRST_SENTENCE.match(p.text)
        quote = head.group(1) if head else p.text
        stance = next((s for k, s in stance_by_prefix.items() if p.text.startswith(k)), "neutral")
        out.append(Claim(text=quote.rstrip(";. "), passage_id=p.id, quote=quote, stance=stance))  # type: ignore[arg-type]
    return out
