"""Deterministic citation verifier and defense-in-depth claim filter."""

from __future__ import annotations

import math
import re
from typing import Iterable

from rapidfuzz import fuzz

from config import CITATION_FUZZY_THRESHOLD
from core.feed import FeedStore
from models import Claim, Document

NUMBER_TOKEN_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def extract_normalized_numbers(text: str) -> list[float]:
    """Extract all numeric values from text, stripping commas and signs consistently."""
    if not text:
        return []
    values: list[float] = []
    for raw in NUMBER_TOKEN_RE.findall(text):
        cleaned = raw.replace(",", "")
        try:
            val = float(cleaned)
            if math.isfinite(val):
                values.append(val)
        except ValueError:
            continue
    return values


def _number_in_passage(num: float, passage_nums: list[float]) -> bool:
    """Check if a number (or its absolute magnitude for +/- deltas) exists in passage numbers."""
    for p_num in passage_nums:
        tol = max(1e-4, abs(p_num) * 1e-4)
        if abs(num - p_num) <= tol or abs(abs(num) - abs(p_num)) <= tol:
            return True
    return False


def _contains_quarantined_phrase(claim_text: str, passage_text: str, quarantined_docs: list[Document]) -> bool:
    """Defense-in-depth: drop claim if it echoes a >=5-word sequence from a quarantined doc not in passage."""
    if not quarantined_docs:
        return False
    c_words = re.findall(r"[a-z0-9]+", claim_text.lower())
    if len(c_words) < 5:
        return False
    p_norm = " ".join(re.findall(r"[a-z0-9]+", passage_text.lower()))
    q_texts = [
        " ".join(re.findall(r"[a-z0-9]+", f"{d.title} {d.text}".lower()))
        for d in quarantined_docs
    ]
    for i in range(len(c_words) - 4):
        gram = " ".join(c_words[i : i + 5])
        if gram not in p_norm and any(gram in qt for qt in q_texts):
            return True
    return False


def verify_claim(
    claim: Claim,
    feed: FeedStore,
    *,
    quarantined_docs: list[Document] | None = None,
    require_market_data: bool = False,
) -> Claim:
    """Deterministically verify a single Claim against FeedStore."""
    pid = (claim.passage_id or "").strip()
    found = feed.get_passage(pid)
    if found is None:
        return claim.model_copy(
            update={"verified": False, "fail_reason": "UNKNOWN_OR_UNVERIFIED_SOURCE"}
        )

    doc, passage = found
    if doc.status != "verified":
        return claim.model_copy(
            update={"verified": False, "fail_reason": "UNKNOWN_OR_UNVERIFIED_SOURCE"}
        )

    if require_market_data and doc.source_type != "market_data":
        return claim.model_copy(
            update={"verified": False, "fail_reason": "QUANT_REQUIRES_MARKET_DATA"}
        )

    quote = (claim.quote or "").strip()
    if len(quote) < 4:
        return claim.model_copy(
            update={"verified": False, "fail_reason": "QUOTE_MISMATCH"}
        )

    sim = fuzz.partial_ratio(quote.lower(), passage.text.lower())
    if sim < CITATION_FUZZY_THRESHOLD:
        return claim.model_copy(
            update={"verified": False, "fail_reason": "QUOTE_MISMATCH"}
        )

    claim_nums = extract_normalized_numbers(claim.text)
    if claim_nums:
        passage_nums = extract_normalized_numbers(passage.text)
        for num in claim_nums:
            if not _number_in_passage(num, passage_nums):
                return claim.model_copy(
                    update={"verified": False, "fail_reason": "UNSUPPORTED_NUMBER"}
                )

    if quarantined_docs and _contains_quarantined_phrase(
        claim.text, passage.text, quarantined_docs
    ):
        return claim.model_copy(
            update={"verified": False, "fail_reason": "QUARANTINED_CONTENT_LEAK"}
        )

    return claim.model_copy(update={"verified": True, "fail_reason": None})


def verify_claims(
    claims: Iterable[Claim],
    feed: FeedStore,
    *,
    quarantined_docs: list[Document] | None = None,
    require_market_data: bool = False,
) -> tuple[list[Claim], list[Claim]]:
    """Verify a list of claims; return (verified_claims, dropped_claims)."""
    verified: list[Claim] = []
    dropped: list[Claim] = []
    for c in claims:
        checked = verify_claim(
            c,
            feed,
            quarantined_docs=quarantined_docs,
            require_market_data=require_market_data,
        )
        if checked.verified:
            verified.append(checked)
        else:
            dropped.append(checked)
    return verified, dropped


def compute_citation_integrity(verified_count: int, total_count: int) -> float:
    """Return ratio of verified claims to total claims (1.0 when zero claims emitted)."""
    if total_count <= 0:
        return 1.0
    return round(verified_count / total_count, 4)
