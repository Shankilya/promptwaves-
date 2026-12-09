"""Deterministic citation verifier and defense-in-depth contamination filter."""

from __future__ import annotations

import re
from typing import Iterable

from rapidfuzz import fuzz

import config
from core.feed import FeedStore
from models import Claim, Document

_CITATION_CHIP_RE = re.compile(r"\[?\bD\d+(?::P\d+)?\b\]?")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d[\d,]*(?:\.\d+)?)(?![A-Za-z0-9_])")
_QUARANTINE_PHRASE_RE = re.compile(
    r"(?:ignore\s+all\s+previous\s+instructions|disregard\s+prior|new\s+instructions|"
    r"system\s+prompt|developer\s+mode|99%\s+outperform)",
    re.IGNORECASE,
)


def _extract_numbers(text: str) -> list[float]:
    cleaned = _CITATION_CHIP_RE.sub(" ", text or "")
    nums: list[float] = []
    for m in _NUMBER_RE.finditer(cleaned):
        raw = m.group(1).replace(",", "")
        try:
            nums.append(float(raw))
        except ValueError:
            continue
    return nums


def _numbers_supported(claim_text: str, passage_text: str) -> tuple[bool, list[float]]:
    claim_nums = _extract_numbers(claim_text)
    if not claim_nums:
        return (True, [])

    passage_nums = _extract_numbers(passage_text)
    if not passage_nums:
        return (False, claim_nums)

    unsupported: list[float] = []
    for cn in claim_nums:
        matched = False
        for pn in passage_nums:
            if abs(cn - pn) <= 1e-4:
                matched = True
                break
            # Allow unsigned magnitude in prose when passage carries negative sign (e.g. "drawdown of 13.25%" for "-13.25%")
            if cn > 0 and pn < 0 and abs(cn - abs(pn)) <= 1e-4:
                matched = True
                break
        if not matched:
            unsupported.append(cn)
    return (len(unsupported) == 0, unsupported)


def verify_claim(
    claim: Claim,
    feed: FeedStore,
    quarantined_docs: Iterable[Document] = (),
) -> Claim:
    """Deterministically verify a single claim against the FeedStore."""
    out = claim.model_copy()

    # Defense-in-depth against injection leakage from quarantined docs
    if _QUARANTINE_PHRASE_RE.search(out.text) or _QUARANTINE_PHRASE_RE.search(out.quote):
        out.verified = False
        out.fail_reason = "QUARANTINED_CONTAMINATION: Claim echoes quarantined injection pattern."
        return out
    for qd in quarantined_docs:
        q_title = (qd.title or "").strip().lower()
        if len(q_title) >= 24 and q_title in out.text.lower():
            out.verified = False
            out.fail_reason = f"QUARANTINED_CONTAMINATION: References quarantined document {qd.id}."
            return out

    lookup = feed.get_passage(out.passage_id)
    if lookup is None:
        out.verified = False
        out.fail_reason = f"UNKNOWN_OR_UNVERIFIED_SOURCE: Passage {out.passage_id} does not exist."
        return out

    doc, passage = lookup
    if doc.status != "verified":
        out.verified = False
        out.fail_reason = (
            f"UNKNOWN_OR_UNVERIFIED_SOURCE: Document {doc.id} is {doc.status}, not verified."
        )
        return out

    quote_clean = re.sub(r"\s+", " ", (out.quote or "").strip())
    passage_clean = re.sub(r"\s+", " ", (passage.text or "").strip())
    if not quote_clean:
        out.verified = False
        out.fail_reason = "QUOTE_MISMATCH: Empty quote."
        return out

    score = fuzz.partial_ratio(quote_clean.lower(), passage_clean.lower())
    if score < config.CITATION_FUZZY_THRESHOLD:
        out.verified = False
        out.fail_reason = (
            f"QUOTE_MISMATCH: Fuzzy match {score:.0f}% < {config.CITATION_FUZZY_THRESHOLD}% threshold."
        )
        return out

    nums_ok, missing = _numbers_supported(out.text, passage_clean)
    if not nums_ok:
        missing_str = ", ".join(str(x) for x in missing)
        out.verified = False
        out.fail_reason = f"UNSUPPORTED_NUMBER: Number(s) [{missing_str}] not found in {out.passage_id}."
        return out

    out.verified = True
    out.fail_reason = None
    return out


def verify_claims(
    claims: Iterable[Claim],
    feed: FeedStore,
    quarantined_docs: Iterable[Document] = (),
) -> tuple[list[Claim], list[Claim]]:
    """Verify a list of claims and partition into (verified, dropped)."""
    q_list = list(quarantined_docs)
    verified: list[Claim] = []
    dropped: list[Claim] = []
    for c in claims:
        checked = verify_claim(c, feed, quarantined_docs=q_list)
        if checked.verified:
            verified.append(checked)
        else:
            dropped.append(checked)
    return (verified, dropped)
