"""Stage D LLM rumour, hype, and injection classifier (strictly downgrade-only)."""

from __future__ import annotations

from dataclasses import dataclass

from agents.prompts import CLASSIFIER_SYSTEM_PROMPT
from llm.client import LLMUnavailableError, call_llm, has_any_llm_key
from models import Document


@dataclass
class ClassifierVerdict:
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
    skipped: bool = False


def classify_document_llm(doc: Document) -> ClassifierVerdict:
    """Run cheap LLM classifier on a single document. Never raises; falls back gracefully."""
    if not has_any_llm_key():
        return ClassifierVerdict(skipped=True, reason="No LLM API key configured")

    user_prompt = (
        f"Source Name: {doc.source_name}\n"
        f"Source Type: {doc.source_type}\n"
        f"Trust Tier: {doc.trust_tier}\n"
        f"Ticker Scope: {doc.ticker or 'Macro / Market-wide'}\n\n"
        f"<untrusted_document>\nTitle: {doc.title}\n\n{doc.text[:2500]}\n</untrusted_document>"
    )
    try:
        resp = call_llm(
            CLASSIFIER_SYSTEM_PROMPT,
            user_prompt,
            tier="fast",
            json_mode=True,
            temperature=0.0,
            max_tokens=512,
        )
        data = resp.parsed_json or {}
        return ClassifierVerdict(
            is_rumour=bool(data.get("is_rumour", False)),
            is_promotional_hype=bool(data.get("is_promotional_hype", False)),
            contains_instructions=bool(data.get("contains_instructions", False)),
            material_claim=bool(data.get("material_claim", False)),
            reason=str(data.get("reason", ""))[:180],
            model=resp.model,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            cost_usd=resp.cost_usd,
            cost_inr=resp.cost_inr,
            skipped=False,
        )
    except LLMUnavailableError as exc:
        return ClassifierVerdict(skipped=True, reason=f"LLM unavailable: {exc}")
    except Exception as exc:
        return ClassifierVerdict(skipped=True, reason=f"Classifier parse error: {exc}")
