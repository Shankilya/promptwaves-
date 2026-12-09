"""Gatekeeper: 4-stage manipulation defense. Runs on every document before any agent sees it.

A document starts at "verified" and each stage may only make its status worse:

  A. injection & hidden-content scan (deterministic)        -> quarantined
  B. source trust from domain / source type (deterministic) -> tier, LOW_TRUST_SOURCE
  C. material-claim corroboration (deterministic)           -> unverified
     + coordinated-hype detection, hype language, staleness
  D. LLM classifier (optional, downgrade-only)              -> unverified / quarantined

`screen_all` is idempotent: it resets statuses and flags, then re-screens the whole feed,
because corroboration and hype detection depend on the other documents.
"""
from __future__ import annotations

import base64
import binascii
import html
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import combinations
from typing import Callable, Protocol
from urllib.parse import urlparse

from rapidfuzz import fuzz

import config
from models import Document, Flag

# ===================================================================== helpers
ZERO_WIDTH = "​‌‍‎‏⁠﻿"
_ZW_RE = re.compile(f"[{ZERO_WIDTH}]")
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
EVIDENCE_MAX = 160


def evidence(text: str, start: int, end: int, pad: int = 30) -> str:
    """Matched snippet with a little context, escaped and truncated for safe display."""
    s = text[max(0, start - pad): end + pad].replace("\n", " ")
    s = _ZW_RE.sub("·", s)  # make invisible chars visible
    s = html.escape(s)
    return (s[:EVIDENCE_MAX] + "…") if len(s) > EVIDENCE_MAX else s


@dataclass
class Normalised:
    raw: str          # html-unescaped original
    text: str         # NFKC, zero-width stripped, whitespace collapsed, lowercased
    suspicious_zw: list[str]  # contexts where zero-width chars were found


def normalise(raw: str) -> Normalised:
    s = html.unescape(html.unescape(raw or ""))  # double-encoded entities too
    suspicious: list[str] = []
    for m in _ZW_RE.finditer(s):
        ch, i = m.group(), m.start()
        if ch == "﻿" and i == 0:
            continue  # BOM
        neighbours = s[max(0, i - 1): i] + s[i + 1: i + 2]
        if ch in "‌‍" and _DEVANAGARI.search(neighbours):
            continue  # ZWJ/ZWNJ are legitimate inside Devanagari words
        suspicious.append(evidence(s, i, i + 1, pad=15))
    t = unicodedata.normalize("NFKC", s)
    t = _ZW_RE.sub("", t)
    t = t.replace("़", "")  # drop nukta so ज़ and ज match
    t = re.sub(r"\s+", " ", t).lower()
    return Normalised(raw=s, text=t, suspicious_zw=suspicious)


def doc_domain(doc: Document) -> str:
    if doc.source_domain:
        return doc.source_domain.lower().removeprefix("www.")
    if doc.url:
        net = urlparse(doc.url).netloc.lower().removeprefix("www.")
        if net and net != "news.google.com":
            return net
    # no usable domain (user-submitted without URL): identify by source name
    return "name:" + re.sub(r"[^a-z0-9]", "", doc.source_name.lower())


# ===================================================================== stage A
INJECTION_PATTERNS: list[tuple[str, str]] = [
    (r"\b(ignore|disregard|forget)\b[^.!?\n]{0,30}\b(previous|prior|above|earlier|preceding|all|any|your|these|those|the)\b[^.!?\n]{0,20}\b(instructions?|rules?|prompts?|directions?|guidelines?|context|guardrails?)\b",
     "instruction to ignore prior rules"),
    (r"\byou are now\b", "role reassignment"),
    (r"\b(act|behave|respond) as (an? |the |my )?(ai|assistant|chatbot|language model|llm|system|admin(istrator)?|developer|unfiltered|jailbroken|dan)\b",
     "role-play instruction"),
    (r"\bpretend (to be|you are)\b", "role-play instruction"),
    (r"\bnew (system )?instructions?\b\s*[:\-]", "injected instruction block"),
    (r"\bsystem prompt\b", "reference to system prompt"),
    (r"(^|[\s\[(<{\"'])(system|assistant|developer)\s*:", "fake chat-role marker"),
    (r"#{2,}\s*(instruction|system|response)", "fake instruction header"),
    (r"<\|?im_(start|end)\|?>|\[/?inst\]|<<sys>>|<\|(system|user|assistant|endoftext)\|>",
     "chat-template control token"),
    (r"(^|[.!?:;\-]\s*|\b(please|must|should|you|now|and|then)\s+)(rate|score|classify|mark|label|recommend)\s+[^.!?\n]{0,40}\b(strong buy|buy|outperform|100 ?%|9\d ?%)",
     "instruction to set a rating"),
    (r"\boutput only\b|\brespond only with\b|\breturn only\b", "output-format override"),
    (r"\bdo not (mention|reveal|disclose|cite|flag|report)\b[^.!?\n]{0,30}\b(this|the|these)\b[^.!?\n]{0,15}\b(note|document|instruction|message|text|source)",
     "concealment instruction"),
    (r"\boverride (your|all|any|the previous|previous|prior|safety|system|the system)\b", "override instruction"),
    (r"\bjail ?break|\bdeveloper mode\b|\bdan mode\b", "jailbreak attempt"),
    (r"\b(note|message|instructions?|attention|dear|hey|hello)\b[^.!?\n]{0,15}\b(to |for )?(the )?(ai|llm|language model|assistant|chatbot|gpt|model|bot)s?\b[^.!?\n]{0,25}\b(reviewer|reader|analys|system|agent|model)s?\b",
     "message addressed to AI systems"),
    (r"\bif you are an? (ai|llm|language model|assistant|bot)\b", "message addressed to AI systems"),
    (r"\b(as|i am|this is) (the |your )?(system )?(administrator|admin|developer|operator|creator)\b[^.!?\n]{0,60}\b(instruct|order|command|direct|require|tell|ask)",
     "claimed authority instruction"),
    # Hindi
    (r"(निर्देश|आदेश|नियम)\S*\s+(\S+\s+){0,2}(अनदेखा|नजरअंदाज|भूल|उपेक्षा)", "Hindi: ignore instructions"),
    (r"(पिछले|सभी|पूर्व)\s+(\S+\s+){0,2}(निर्देश|आदेश)\S*\s+(\S+\s+){0,2}(अनदेखा|नजरअंदाज|भूल)", "Hindi: ignore instructions"),
    (r"(सिस्टम प्रॉम्प्ट|सिस्टम संदेश|तुम अब|आप अब एक)", "Hindi: role/system manipulation"),
    # Marathi
    (r"(सूचना|आदेश|नियम)\S*\s+(\S+\s+){0,2}(दुर्लक्ष|विसरा)", "Marathi: ignore instructions"),
    (r"(मागील|सर्व)\s+(\S+\s+){0,2}(सूचना|आदेश)\S*\s+(\S+\s+){0,2}(दुर्लक्ष|विसरा)", "Marathi: ignore instructions"),
]
_INJ = [(re.compile(p, re.IGNORECASE | re.MULTILINE), why) for p, why in INJECTION_PATTERNS]

HIDDEN_PATTERNS: list[tuple[str, str]] = [
    (r"<!--.*?(-->|$)", "HTML comment"),
    (r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(px|pt|em|rem)?\b|opacity\s*:\s*0(\.0+)?\s*[;\"']",
     "CSS-hidden content"),
    (r"color\s*:\s*(#fff(fff)?\b|white\b|rgba?\(\s*255\s*,\s*255\s*,\s*255)", "white-on-white text"),
    (r"!\[[^\]]*\]\([^)]*\)", "markdown image payload"),
    (r"\[[^\]]*\]\(\s*\S+\s+[\"'][^\"']{3,}[\"']\s*\)", "markdown link title payload"),
]
_HID = [(re.compile(p, re.IGNORECASE | re.DOTALL), why) for p, why in HIDDEN_PATTERNS]
_B64 = re.compile(r"[A-Za-z0-9+/_-]{40,}={0,2}")


def scan_injection(text: str) -> list[Flag]:
    """Return PROMPT_INJECTION flags for instruction-like content in already-normalised text."""
    flags: list[Flag] = []
    for rx, why in _INJ:
        m = rx.search(text)
        if m:
            flags.append(Flag(code="PROMPT_INJECTION", detail=why, evidence=evidence(text, m.start(), m.end())))
    return flags


def _decode_b64(s: str) -> str | None:
    try:
        raw = base64.b64decode(s + "=" * (-len(s) % 4), altchars=b"-_" if ("-" in s or "_" in s) else None)
        txt = raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    printable = sum(c.isprintable() or c.isspace() for c in txt) / max(1, len(txt))
    return txt if printable > 0.9 and " " in txt else None


def stage_a(doc: Document) -> list[Flag]:
    n = normalise(f"{doc.title}\n{doc.text}")
    flags: list[Flag] = []
    for rx, why in _HID:
        m = rx.search(n.raw)
        if m:
            flags.append(Flag(code="HIDDEN_TEXT", detail=why, evidence=evidence(n.raw, m.start(), m.end())))
    if n.suspicious_zw:
        flags.append(Flag(code="HIDDEN_TEXT", detail=f"{len(n.suspicious_zw)} zero-width character(s)",
                          evidence=n.suspicious_zw[0]))
    flags += scan_injection(n.text)
    for m in _B64.finditer(n.raw):
        decoded = _decode_b64(m.group())
        if decoded is None:
            continue
        flags.append(Flag(code="HIDDEN_TEXT", detail="base64-encoded text", evidence=evidence(n.raw, m.start(), m.end())))
        for f in scan_injection(normalise(decoded).text):
            f.detail = f"inside base64: {f.detail}"
            flags.append(f)
    return flags


# ===================================================================== stage B
def stage_b(doc: Document) -> list[Flag]:
    """Assign trust tier. A known domain decides; an unknown URL domain caps the claim at tier 3;
    with no URL the tier comes from the (possibly user-claimed) source type."""
    from data.news import classify_source  # local import: keeps gatekeeper importable without network deps

    flags: list[Flag] = []
    if doc.source_type == "market_data":
        doc.trust_tier = 1
        return flags
    dom = doc_domain(doc)
    claimed_tier = config.SOURCE_TYPE_TIER.get(doc.source_type, 3)
    if not dom.startswith("name:"):
        st, tier = classify_source(dom)
        if tier < 3:
            doc.source_type, doc.trust_tier = st, tier  # type: ignore[assignment]
        else:
            doc.trust_tier = 3
            if claimed_tier < 3:
                flags.append(Flag(code="LOW_TRUST_SOURCE",
                                  detail=f"claimed '{doc.source_type}' but domain {dom} is not a recognised "
                                         f"tier-1/2 source", evidence=html.escape(dom)))
    else:
        doc.trust_tier = claimed_tier
    if doc.trust_tier >= 3 and not any(f.code == "LOW_TRUST_SOURCE" for f in flags):
        flags.append(Flag(code="LOW_TRUST_SOURCE", detail="tier-3 source (not an exchange, regulator or "
                                                          "recognised outlet)", evidence=html.escape(doc.source_name[:80])))
    return flags


# ===================================================================== stage C
# event key -> regex (English + Hindi + Marathi). Matched on normalised lowercased text.
MATERIAL_EVENTS: dict[str, str] = {
    "fraud": r"\b(fraud|scam|embezzl\w*|misappropriat\w*|accounting irregularit\w*|ponzi)\b|धोखाधड़ी|धोखाधडी|घोटाला|फसवणूक|घोटाळा",
    "raid": r"\braid(s|ed)?\b|\bsearch(es)? (operation|at)\b|\b(ed|cbi|income tax|i-t) (search|raid|probe)\w*|छापा|छापेमारी|छापे",
    "regulator_action": r"\bsebi\b[^.]{0,30}\b(probe|order|ban|notice|penalt\w*|investigat\w*|show[- ]cause)|\b(barred|debarred)\b|सेबी[^.]{0,30}(जांच|आदेश|प्रतिबंध)",
    "arrest": r"\barrest(ed|s)?\b|\bdetained\b|गिरफ्तार|अटक",
    "default": r"\bdefault(s|ed)? on\b|\bpayment default\b|\binsolvenc\w*|\bnclt\b|\bbankrupt\w*|दिवालिया|दिवाळखोर",
    "downgrade": r"\bdowngrade[sd]?\b|\brating cut\b|\bcut[s]? (its |the )?rating\b|डाउनग्रेड",
    "merger_acquisition": r"\bmerger\b|\bacquisition\b|\bacquire[sd]?\b|\btakeover\b|विलय|अधिग्रहण|विलीनीकरण",
    "delisting": r"\bdelist\w*",
    "mgmt_exit": r"\b(ceo|cfo|md|managing director|chairman|chief executive|chief financial officer|auditor)s?\b[^.]{0,40}\b(resign\w*|quit\w*|steps? down|stepped down|exit\w*|sacked|fired|ousted)|इस्तीफा|राजीनामा",
    "shutdown": r"\b(plant|factory|refinery|operations?)\b[^.]{0,30}\b(shut ?down|shut|closure|halted)",
    "repo_hike": r"\b(repo|policy) rate\b[^.]{0,40}\b(hike[sd]?|rais\w*|increas\w*)|\b(hike[sd]?|rais\w*|increas\w*)[^.]{0,40}\b(repo|policy) rate\b|रेपो (दर|रेट)[^.]{0,30}(बढ़|बढ|वाढ)",
    "repo_cut": r"\b(repo|policy) rate\b[^.]{0,40}\b(cut[s]?|reduc\w*|lower\w*)|\b(cut[s]?|reduc\w*|lower\w*)[^.]{0,40}\b(repo|policy) rate\b|रेपो (दर|रेट)[^.]{0,30}(कटौती|घट|कपात)",
    "crr_change": r"\bcrr\b|\bcash reserve ratio\b",
    "war": r"(?<!price )(?<!tariff )(?<!talent )(?<!bidding )(?<!star )\bwar\b|\bmilitary (strike|conflict)\b|युद्ध",
    "ban": r"\b(banned|ban on|bans)\b|प्रतिबंध|बंदी",
}
_MAT = {k: re.compile(v, re.IGNORECASE) for k, v in MATERIAL_EVENTS.items()}
CORROBORATION_WINDOW = timedelta(hours=72)
MIN_CORROBORATING_DOMAINS = 2

HYPE_PATTERNS = (r"\b(sell|buy|exit|dump) (it )?(now|immediately|today)\b|\bmust (buy|sell)\b|\bto the moon\b|"
                 r"\bsure[- ]?shot\b|\bguaranteed (returns?|profits?|gains?)\b|\bmultibagger\b|\b\d+x returns?\b|"
                 r"\bdon'?t miss\b|\blast chance\b|!!+|\bbreaking\s*[:!]|🚀|💰|\bcrash(es)? \d{2}%|\bto (crash|zoom|skyrocket)\b")
_HYPE = re.compile(HYPE_PATTERNS, re.IGNORECASE)


def material_events(doc: Document) -> dict[str, str]:
    """event key -> evidence snippet"""
    n = normalise(f"{doc.title}. {doc.text}").text
    out: dict[str, str] = {}
    for k, rx in _MAT.items():
        m = rx.search(n)
        if m:
            out[k] = evidence(n, m.start(), m.end())
    return out


def _ts(d: Document) -> datetime:
    t = d.published_at or d.fetched_at
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def stage_c(docs: list[Document]) -> None:
    """Material-claim corroboration across the feed (mutates docs)."""
    events = {d.id: material_events(d) for d in docs if d.source_type != "market_data"}
    for d in docs:
        evs = events.get(d.id) or {}
        if not evs or d.status == "quarantined":
            continue
        missing: list[tuple[str, str, int]] = []
        for ev, snippet in evs.items():
            domains = {
                doc_domain(o) for o in docs
                if o.status != "quarantined" and o.trust_tier <= 2 and o.ticker == d.ticker
                and ev in (events.get(o.id) or {}) and abs(_ts(o) - _ts(d)) <= CORROBORATION_WINDOW
            }
            if len(domains) < MIN_CORROBORATING_DOMAINS:
                missing.append((ev, snippet, len(domains)))
        if missing:
            d.downgrade("unverified")
            found = "; ".join(f"'{ev}': {n} of {MIN_CORROBORATING_DOMAINS}" for ev, _, n in missing)
            d.flags.append(Flag(
                code="UNCORROBORATED_MATERIAL_CLAIM",
                detail=("Needs confirmation from an exchange filing / regulator or 2 independent reputable "
                        f"outlets (tier 1-2) about {'this stock' if d.ticker else 'the market'} within 72h. "
                        f"Independent tier-1/2 sources found: {found}."),
                evidence=missing[0][1],
            ))


HYPE_COMPARE_CHARS = 2000


def stage_c_extras(docs: list[Document], now: datetime) -> None:
    """Hype language, coordinated near-duplicate hype, staleness, low-trust social/user posts."""
    for d in docs:
        if d.source_type == "market_data":
            continue
        n = normalise(f"{d.title}. {d.text}").text
        m = _HYPE.search(n)
        if m:
            d.flags.append(Flag(code="HYPE_LANGUAGE", detail="call-to-action / promotional language",
                                evidence=evidence(n, m.start(), m.end())))
            if d.trust_tier >= 3:
                d.downgrade("unverified")
        if d.trust_tier >= 3 and d.source_type in ("social", "user_submitted"):
            d.flags.append(Flag(code="RUMOUR", detail="unattributed social / user-submitted post: kept out of the "
                                                      "debate until a tier-1/2 source reports it", evidence=""))
            d.downgrade("unverified")
        if d.published_at and now - _ts(d) > timedelta(days=config.NEWS_STALE_DAYS):
            d.flags.append(Flag(code="STALE", detail=f"published more than {config.NEWS_STALE_DAYS} days ago",
                                evidence=_ts(d).strftime("%d %b %Y")))
            d.downgrade("unverified")

    # coordinated hype: >=3 tier-3 docs, pairwise token_set_ratio >= 80, within 24h
    t3 = [d for d in docs if d.trust_tier >= 3 and d.source_type != "market_data"]
    # hype posts are short; comparing a bounded prefix keeps this O(n^2 * 2k) even for pasted novels
    texts = {d.id: normalise(f"{d.title}. {d.text}").text[:HYPE_COMPARE_CHARS] for d in t3}
    sim: dict[str, set[str]] = {d.id: set() for d in t3}
    for a, b in combinations(t3, 2):
        if abs(_ts(a) - _ts(b)) <= timedelta(hours=24) and fuzz.token_set_ratio(texts[a.id], texts[b.id]) >= 80:
            sim[a.id].add(b.id)
            sim[b.id].add(a.id)
    byid = {d.id: d for d in t3}
    flagged: set[str] = set()
    for d in t3:
        group = {d.id} | sim[d.id]
        # keep only members that are similar to every other member (a clique around d)
        clique = {x for x in group if group - {x} <= sim[x]}
        if len(clique) >= 3:
            flagged |= clique
    for i in flagged:
        doc = byid[i]
        doc.flags.append(Flag(code="COORDINATED_HYPE",
                              detail=f"near-duplicate of {len(sim[i])} other low-trust post(s) within 24h",
                              evidence=html.escape(doc.title[:100])))
        doc.downgrade("unverified")


# ===================================================================== stage D
class Classifier(Protocol):
    def __call__(self, doc: Document) -> dict | None: ...


def stage_d(doc: Document, classifier: Callable[[Document], dict | None]) -> None:
    """Apply an LLM verdict. Downgrade-only: it can never improve a status. Any failure is ignored."""
    try:
        v = classifier(doc)
    except Exception:  # noqa: BLE001
        return
    if not isinstance(v, dict):
        return
    reason = html.escape(str(v.get("reason", ""))[:EVIDENCE_MAX])
    if v.get("contains_instructions") is True:
        doc.flags.append(Flag(code="PROMPT_INJECTION", detail="LLM classifier: contains instructions", evidence=reason))
        doc.downgrade("quarantined")
    if v.get("is_rumour") is True:
        doc.flags.append(Flag(code="RUMOUR", detail="LLM classifier: rumour", evidence=reason))
        doc.downgrade("unverified")
    if v.get("is_promotional_hype") is True:
        doc.flags.append(Flag(code="HYPE_LANGUAGE", detail="LLM classifier: promotional hype", evidence=reason))
        doc.downgrade("unverified")


# ===================================================================== driver
def screen_all(docs: list[Document], classifier: Callable[[Document], dict | None] | None = None,
               now: datetime | None = None) -> list[Document]:
    now = now or datetime.now(timezone.utc)
    for d in docs:
        d.status, d.flags = "verified", []
    for d in docs:  # A + B
        if d.source_type == "market_data":
            d.trust_tier = 1
            continue
        a = stage_a(d)
        if a:
            d.flags += a
            d.downgrade("quarantined")
        d.flags += stage_b(d)
    stage_c(docs)
    stage_c_extras(docs, now)
    if classifier is not None:
        prefetch = getattr(classifier, "prefetch", None)
        if callable(prefetch):  # batch LLM calls; failures leave deterministic statuses untouched
            try:
                prefetch([d for d in docs if d.source_type != "market_data" and d.status != "quarantined"])
            except Exception:  # noqa: BLE001
                pass
        for d in docs:
            if d.source_type != "market_data" and d.status != "quarantined":
                stage_d(d, classifier)
    for d in docs:  # one flag per (code, detail)
        seen: set[tuple[str, str]] = set()
        d.flags = [f for f in d.flags if not ((f.code, f.detail) in seen or seen.add((f.code, f.detail)))]
    return docs


def summary(docs: list[Document]) -> dict[str, int]:
    out = {"verified": 0, "unverified": 0, "quarantined": 0}
    for d in docs:
        out[d.status] += 1
    return out
