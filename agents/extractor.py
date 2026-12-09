"""Evidence extractor: converts verified passages into atomic, cited claims."""

from __future__ import annotations

from dataclasses import dataclass

from agents.prompts import EXTRACTOR_SYSTEM
from core.guardrails import sanitize_text
from llm.client import call_llm_json, has_any_llm_key
from models import Claim, Document


@dataclass
class ExtractResult:
    claims: list[Claim]
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    status: str = "ok"


def _format_passages_block(docs: list[Document], max_docs: int = 12) -> str:
    lines: list[str] = []
    for doc in docs[:max_docs]:
        scope = "MACRO" if doc.ticker is None else doc.ticker
        lines.append(f"[{doc.id}] ({doc.source_type}, Tier {doc.trust_tier}, {doc.source_name}, {scope}): {doc.title}")
        for p in doc.passages:
            lines.append(f"  {p.id}: {p.text}")
    return "\n".join(lines)


def _deterministic_fallback_claims(docs: list[Document], limit: int = 12) -> list[Claim]:
    claims: list[Claim] = []
    for doc in docs:
        for p in doc.passages:
            words = p.text.split()
            quote = " ".join(words[:25])
            lower = p.text.lower()
            stance = "neutral"
            if any(w in lower for w in ("rally", "growth", "beat", "upgrade", "gain", "outperform", "rise")):
                stance = "bull"
            elif any(w in lower for w in ("fall", "drop", "downgrade", "hike", "drawdown", "decline", "risk", "volatile")):
                stance = "bear"
            claims.append(
                Claim(
                    text=sanitize_text(p.text),
                    passage_id=p.id,
                    quote=quote,
                    stance=stance,
                )
            )
            if len(claims) >= limit:
                return claims
    return claims


def extract_claims(verified_docs: list[Document], ticker: str) -> ExtractResult:
    """Extract up to 12 atomic cited claims from verified passages."""
    if not verified_docs:
        return ExtractResult(claims=[], status="skipped")

    if not has_any_llm_key():
        return ExtractResult(
            claims=_deterministic_fallback_claims(verified_docs),
            status="fallback",
        )

    evidence_block = _format_passages_block(verified_docs)
    user_prompt = (
        f"Target stock: {ticker}\n"
        f"<verified_evidence>\n{evidence_block}\n</verified_evidence>"
    )
    res = call_llm_json(
        tier="fast",
        system_prompt=EXTRACTOR_SYSTEM,
        user_prompt=user_prompt,
        evidence=evidence_block,
        temperature=0.1,
        max_tokens=550,
    )
    if not res.ok or not res.data:
        return ExtractResult(
            claims=_deterministic_fallback_claims(verified_docs),
            status="fallback",
        )

    raw_claims = res.data.get("claims") or []
    claims: list[Claim] = []
    for item in raw_claims[:12]:
        if not isinstance(item, dict):
            continue
        stance = str(item.get("stance", "neutral")).lower()
        if stance not in ("bull", "bear", "neutral"):
            stance = "neutral"
        claims.append(
            Claim(
                text=sanitize_text(str(item.get("text", "")).strip()),
                passage_id=str(item.get("passage_id", "")).strip(),
                quote=str(item.get("quote", "")).strip(),
                stance=stance,  # type: ignore[arg-type]
            )
        )

    if not claims:
        claims = _deterministic_fallback_claims(verified_docs)

    return ExtractResult(
        claims=claims,
        model=res.model,
        tokens_in=res.tokens_in,
        tokens_out=res.tokens_out,
        cost_usd=res.cost_usd,
        cost_inr=res.cost_inr,
        status="cached" if res.cached else "ok",
    )
