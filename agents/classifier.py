"""Stage D LLM rumour/hype/injection classifier (strictly downgrade-only)."""

from __future__ import annotations

from dataclasses import dataclass

from agents.prompts import CLASSIFIER_SYSTEM
from llm.client import call_llm_json, has_any_llm_key
from models import Document


@dataclass
class ClassifierVerdict:
    ran: bool
    is_rumour: bool = False
    is_promotional_hype: bool = False
    contains_instructions: bool = False
    material_claim: bool = False
    reason: str = ""
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    cached: bool = False


def classify_document(doc: Document, use_llm: bool = True) -> ClassifierVerdict:
    """Run cheap LLM classifier on untrusted document text. Never upgrades status."""
    if not use_llm or doc.source_type == "market_data" or not has_any_llm_key():
        return ClassifierVerdict(ran=False, reason="LLM classifier skipped or unavailable")

    user_prompt = (
        "Classify the following document.\n"
        "<untrusted_document>\n"
        f"Title: {doc.title}\n"
        f"Source: {doc.source_name} ({doc.source_type})\n"
        f"Text: {doc.text[:2000]}\n"
        "</untrusted_document>"
    )
    res = call_llm_json(
        tier="fast",
        system_prompt=CLASSIFIER_SYSTEM,
        user_prompt=user_prompt,
        evidence=f"{doc.title}\n{doc.text[:2000]}",
        temperature=0.0,
        max_tokens=160,
    )
    if not res.ok or not res.data:
        return ClassifierVerdict(ran=False, reason=res.error or "LLM parse failed")

    d = res.data
    return ClassifierVerdict(
        ran=True,
        is_rumour=bool(d.get("is_rumour", False)),
        is_promotional_hype=bool(d.get("is_promotional_hype", False)),
        contains_instructions=bool(d.get("contains_instructions", False)),
        material_claim=bool(d.get("material_claim", False)),
        reason=str(d.get("reason", ""))[:180],
        model=res.model,
        tokens_in=res.tokens_in,
        tokens_out=res.tokens_out,
        cost_usd=res.cost_usd,
        cost_inr=res.cost_inr,
        cached=res.cached,
    )
