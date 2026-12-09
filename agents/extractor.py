"""Evidence extractor: converts verified document passages into atomic cited Claims."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agents.prompts import EXTRACTOR_SYSTEM_PROMPT
from llm.client import LLMUnavailableError, call_llm, has_any_llm_key
from models import Claim, Document


@dataclass
class AgentTelemetry:
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    llm_used: bool = False
    notice: str | None = None


def format_verified_evidence(docs: list[Document], *, only_market_data: bool = False) -> str:
    """Format verified passages into delimited <verified_evidence> blocks."""
    lines: list[str] = ["<verified_evidence>"]
    for doc in docs:
        if doc.status != "verified":
            continue
        if only_market_data and doc.source_type != "market_data":
            continue
        scope = "MACRO" if doc.ticker is None else doc.ticker
        lines.append(
            f"--- Document {doc.id} | source={doc.source_name} | source_type={doc.source_type} "
            f"| tier={doc.trust_tier} | scope={scope} | title={doc.title} ---"
        )
        for p in doc.passages:
            lines.append(f"[{p.id}] {p.text}")
    lines.append("</verified_evidence>")
    return "\n".join(lines)


def _claims_from_raw_list(raw_items: list[Any], default_stance: str = "neutral") -> list[Claim]:
    claims: list[Claim] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        pid = str(item.get("passage_id") or "").strip()
        quote = str(item.get("quote") or "").strip()
        stance = str(item.get("stance") or default_stance).lower()
        if stance not in ("bull", "bear", "neutral"):
            stance = default_stance
        if text and pid:
            claims.append(
                Claim(
                    text=text,
                    passage_id=pid,
                    quote=quote,
                    stance=stance,  # type: ignore[arg-type]
                )
            )
    return claims


def deterministic_fallback_claims(docs: list[Document], limit: int = 12) -> list[Claim]:
    """Build deterministic verbatim claims from verified passages when LLM is unavailable."""
    claims: list[Claim] = []
    # Prioritize market_data first, then Tier 1/2 news
    ordered = sorted(
        [d for d in docs if d.status == "verified"],
        key=lambda d: (0 if d.source_type == "market_data" else 1, d.trust_tier),
    )
    for doc in ordered:
        for p in doc.passages:
            if len(claims) >= limit:
                return claims
            snippet = " ".join(p.text.split()[:25])
            stance = "neutral"
            low = p.text.lower()
            if any(w in low for w in ("rally", "growth", "beat", "upgrade", "raises target", "breakout")):
                stance = "bull"
            elif any(w in low for w in ("fall", "falls", "downgrade", "cut", "drawdown", "hike", "concern")):
                stance = "bear"
            claims.append(
                Claim(
                    text=p.text,
                    passage_id=p.id,
                    quote=snippet,
                    stance=stance,  # type: ignore[arg-type]
                )
            )
    return claims


def extract_claims(ticker: str, docs: list[Document]) -> tuple[list[Claim], AgentTelemetry]:
    """Extract up to 12 atomic cited claims from verified documents."""
    verified_docs = [d for d in docs if d.status == "verified"]
    if not verified_docs:
        return [], AgentTelemetry(notice="No verified documents available for extraction.")

    if not has_any_llm_key():
        return (
            deterministic_fallback_claims(verified_docs),
            AgentTelemetry(llm_used=False, notice="LLM unavailable (no API key) — deterministic claim extraction used."),
        )

    evidence_block = format_verified_evidence(verified_docs)
    user_prompt = (
        f"Target equity: {ticker}\n"
        "Extract up to 12 atomic factual claims from the verified evidence below.\n\n"
        f"{evidence_block}"
    )

    try:
        resp = call_llm(
            EXTRACTOR_SYSTEM_PROMPT,
            user_prompt,
            tier="fast",
            json_mode=True,
            temperature=0.1,
            max_tokens=1800,
        )
        raw_claims = (resp.parsed_json or {}).get("claims") or []
        claims = _claims_from_raw_list(raw_claims)[:12]
        if not claims:
            claims = deterministic_fallback_claims(verified_docs)
        return claims, AgentTelemetry(
            model=resp.model,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            cost_usd=resp.cost_usd,
            cost_inr=resp.cost_inr,
            llm_used=True,
        )
    except LLMUnavailableError as exc:
        return (
            deterministic_fallback_claims(verified_docs),
            AgentTelemetry(llm_used=False, notice=f"LLM unavailable ({exc}) — deterministic claim extraction used."),
        )
    except Exception as exc:
        return (
            deterministic_fallback_claims(verified_docs),
            AgentTelemetry(llm_used=False, notice=f"Extractor fallback ({exc})."),
        )
