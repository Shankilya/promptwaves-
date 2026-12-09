"""Deterministic citation verifier. Every claim shown to the user passes all checks here.

1. passage_id exists and belongs to a *verified* document     -> UNKNOWN_OR_UNVERIFIED_SOURCE
2. fuzzy quote match: partial_ratio(quote, passage) >= 85       -> QUOTE_MISMATCH
3. every number in the claim text appears in the cited passage  -> UNSUPPORTED_NUMBER
4. claim does not echo text from a quarantined document         -> QUARANTINED_CONTENT
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from rapidfuzz import fuzz

from models import Claim, Document, Passage

QUOTE_MIN_RATIO = 85
QUARANTINE_ECHO_RATIO = 90

# Phrases whose digits are labels, not data (stripped before number extraction).
_LABELS = re.compile(
    r"\bnifty\s*50\b|\bsensex\s*30\b|\bnifty\s*bank\b|\b\d+[- ](day|week|month|year)s?\b|\bq[1-4]\b|\bh[12]\b|"
    r"\bfy\s?'?\d{2,4}\b|\b[dD]\d+:[pP]\d+\b|\bcovid[- ]?19\b|\bg20\b|\b5g\b|\b4g\b|\bo2c\b",
    re.IGNORECASE)
_NUM = re.compile(r"(?<![\w.])[-+−]?\d[\d,]*(?:\.\d+)?")
_CITE_CHIP = re.compile(r"\[[Dd]\d+:[Pp]\d+\]")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()


_DASHES = re.compile("[‐‑‒–—―−﹣－]")


def numbers(text: str) -> set[float]:
    """Numeric values in text, sign-insensitive, commas removed (₹1,500 == 1500).
    Unicode dashes are normalised first so '6‑month' is recognised as a label, not the number 6."""
    t = _DASHES.sub("-", unicodedata.normalize("NFKC", text))
    t = _LABELS.sub(" ", _CITE_CHIP.sub(" ", t))
    out: set[float] = set()
    for m in _NUM.finditer(t):
        raw = m.group().replace(",", "").replace("−", "-").lstrip("+-")
        try:
            out.add(round(float(raw), 4))
        except ValueError:
            continue
    return out


def _date_numbers(d: Document) -> set[float]:
    """The source's own publication date is part of the citation (day and year may be quoted)."""
    if not d.published_at:
        return set()
    import config  # noqa: PLC0415
    out: set[float] = set()
    for dt in (d.published_at, d.published_at.astimezone(config.IST)):
        out |= {float(dt.day), float(dt.year)}
    return out


def check_claim(claim: Claim, passages: dict[str, tuple[Document, Passage]],
                quarantined: Iterable[Document] = ()) -> Claim:
    c = claim.model_copy()
    c.verified, c.fail_reason = False, None
    hit = passages.get((c.passage_id or "").strip().upper())
    if hit is None or hit[0].status != "verified":
        c.fail_reason = "UNKNOWN_OR_UNVERIFIED_SOURCE"
        return c
    _, p = hit
    q = _norm(c.quote or "")
    if len(q) < 4 or fuzz.partial_ratio(q, _norm(p.text)) < QUOTE_MIN_RATIO:
        c.fail_reason = "QUOTE_MISMATCH"
        return c
    missing = numbers(c.text) - numbers(p.text) - _date_numbers(hit[0])
    if missing:
        c.fail_reason = f"UNSUPPORTED_NUMBER ({', '.join(f'{x:g}' for x in sorted(missing))})"
        return c
    ct = _norm(c.text)
    for qd in quarantined:
        if len(ct) > 25 and fuzz.partial_ratio(ct, _norm(qd.text)) >= QUARANTINE_ECHO_RATIO:
            c.fail_reason = f"QUARANTINED_CONTENT ({qd.id})"
            return c
    c.verified = True
    return c


def passage_index(docs: Iterable[Document]) -> dict[str, tuple[Document, Passage]]:
    return {p.id.upper(): (d, p) for d in docs for p in d.passages}


def verify_claims(claims: list[Claim], docs: list[Document]) -> tuple[list[Claim], list[Claim]]:
    idx = passage_index(docs)
    quarantined = [d for d in docs if d.status == "quarantined"]
    kept, dropped = [], []
    for c in claims:
        r = check_claim(c, idx, quarantined)
        (kept if r.verified else dropped).append(r)
    return kept, dropped


_SENTENCE = re.compile(r"(?<=[.!?।])\s+")


def unsupported_numbers(text: str, allowed: set[float]) -> set[float]:
    return numbers(text) - allowed


def strip_unsupported(text: str, allowed: set[float]) -> tuple[str, int]:
    """Drop sentences of LLM free text that contain numbers not found in the evidence. -> (text, n_dropped)"""
    parts = [s for s in _SENTENCE.split(text or "") if s.strip()]
    kept = [s for s in parts if not unsupported_numbers(s, allowed)]
    return " ".join(kept), len(parts) - len(kept)


def integrity(kept: int, total: int) -> float:
    return kept / total if total else 1.0
