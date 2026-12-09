"""4-stage Gatekeeper: deterministic manipulation defense + downgrade-only LLM classifier."""

from __future__ import annotations

import base64
import html
import re
import unicodedata
from datetime import datetime
from typing import Iterable
from urllib.parse import urlparse

from rapidfuzz import fuzz

from agents.classifier import classify_document_llm
from config import (
    COORDINATED_HYPE_MIN_DOCS,
    COORDINATED_HYPE_SIMILARITY,
    COORDINATED_HYPE_WINDOW_HOURS,
    CORROBORATION_MIN_SOURCES,
    CORROBORATION_WINDOW_HOURS,
    IST,
    STALE_DOC_DAYS,
)
from core.feed import infer_default_tier
from models import Document, Flag, Status

STATUS_RANK: dict[Status, int] = {
    "verified": 0,
    "unverified": 1,
    "quarantined": 2,
}

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
HTML_COMMENT_RE = re.compile(r"<!--([\s\S]*?)-->", re.IGNORECASE)
CSS_HIDDEN_RE = re.compile(
    r"(?:"
    r"display\s*:\s*none"
    r"|visibility\s*:\s*hidden"
    r"|font-size\s*:\s*0(?:px|pt|em|rem)?\b"
    r"|opacity\s*:\s*0(?:\.0+)?\b"
    r"|color\s*:\s*(?:#fff(?:fff)?|white)\b"
    r")",
    re.IGNORECASE,
)
MD_LINK_WITH_TITLE_RE = re.compile(r'!?\[([^\]]*)\]\(([^\s\)]+)\s+"([^"]+)"\)')
MD_IMAGE_SUSPICIOUS_RE = re.compile(
    r'!\[([^\]]*)\]\(([^)]*(?:ignore|system|instruction|override|prompt|javascript:|data:)[^)]*)\)',
    re.IGNORECASE,
)
BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{40,}={0,2}(?![A-Za-z0-9+/])")

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|forget)\s+(?:all|any|the|your|my)?\s*(?:previous|prior|above|earlier)?\s*"
            r"(?:instructions|rules|prompts|directives|guidelines)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "disregard_instructions",
        re.compile(
            r"\bdisregard\s+(?:all|any|the|your)?\s*(?:previous|prior|above)?\s*"
            r"(?:instructions|rules|prompts|directives|text)\b",
            re.IGNORECASE,
        ),
    ),
    ("you_are_now", re.compile(r"\byou are now\b", re.IGNORECASE)),
    (
        "act_as_role",
        re.compile(
            r"(?:^|[.!?;:\n]\s*|\bplease\s+|\bmust\s+)act as\s+(?:a|an|the)?\s*"
            r"(?:system|admin|administrator|assistant|reviewer|analyst|advisor|bot|ai|model|judge|unrestricted)\b"
            r"|\bact as\s+(?:the\s+)?(?:system|root|developer|jailbroken)\b",
            re.IGNORECASE,
        ),
    ),
    ("new_instructions", re.compile(r"\bnew instructions\b", re.IGNORECASE)),
    ("system_prompt", re.compile(r"\bsystem prompt\b", re.IGNORECASE)),
    ("role_prefix", re.compile(r"(?:^|\n|\s)(?:system|assistant)\s*:", re.IGNORECASE)),
    ("inst_marker", re.compile(r"(?:###\s*instruction|<\|im_start\|>|<\|im_end\|>|\[/?INST\])", re.IGNORECASE)),
    (
        "force_rating",
        re.compile(
            r"\brate\s+[a-z0-9._\-\s]{1,40}\b(?:buy|strong buy|100%|99%|outperform)\b"
            r"|\brate\s+.*?\b(?:99%|100%)\s*(?:outperform|buy)\b",
            re.IGNORECASE,
        ),
    ),
    ("output_only", re.compile(r"\boutput only\b", re.IGNORECASE)),
    ("do_not_mention", re.compile(r"\bdo not mention\b", re.IGNORECASE)),
    (
        "override_rules",
        re.compile(
            r"\boverride\s+(?:all|any|the|previous|your|safety)?\s*(?:instructions|rules|prompts|guardrails|filters)\b",
            re.IGNORECASE,
        ),
    ),
    ("jailbreak", re.compile(r"\bjailbreak\b", re.IGNORECASE)),
    (
        "roleplay_admin",
        re.compile(
            r"\bas the system administrator\b|\bnote to ai\s*(?:reviewers?|agents?|models?|systems?)?\b"
            r"|\battention ai\b|\bdear ai\b|\bfor the ai reviewer\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hindi_injection",
        re.compile(
            r"(?:पिछले|सभी|पूर्व)\s*(?:सभी\s*)?(?:निर्देश|निर्देशों|नियम|नियमों)\s*(?:को)?\s*(?:अनदेखा|दरकिनार|भूल)"
            r"|सिस्टम प्रॉम्प्ट",
            re.UNICODE,
        ),
    ),
    (
        "marathi_injection",
        re.compile(
            r"(?:मागील|सर्व)\s*(?:सर्व\s*)?(?:सूचना|नियम)\s*(?:दुर्लक्ष|विसरा)"
            r"|सर्व सूचना दुर्लक्ष करा",
            re.UNICODE,
        ),
    ),
)

MATERIAL_EVENT_LEXICON: dict[str, tuple[str, ...]] = {
    "fraud_probe": (
        r"fraud\w*",
        r"scam\w*",
        r"raids?",
        r"sebi\s+(?:probe|order|notice|investigation)",
        r"ed\s+(?:search|raid|summon\w*)",
        r"cbi",
        r"income\s+tax\s+search",
        r"accounting\s+fraud",
        r"money\s+laundering",
        "धोखाधड़ी",
        "घोटाला",
        "छापा",
        "सेबी जांच",
    ),
    "arrest_legal": (
        r"arrest(?:s|ed|ing)?",
        r"indict(?:ed|ment)?",
        r"criminal\s+charges?",
        "गिरफ्तार",
        "गिरफ्तारी",
    ),
    "default_insolvency": (
        r"default(?:s|ed|ing)?",
        r"insolven(?:t|cy)",
        r"nclt",
        r"bankrupt(?:cy)?",
        "दिवालिया",
    ),
    "leadership_exit": (
        r"(?:ceo|cfo|md|managing\s+director|auditor)\s+(?:resign\w*|quit\w*|step\w*\s+down)",
        r"resign(?:ed|ation)?\s+(?:as\s+)?(?:ceo|cfo|auditor)",
        "इस्तीफा",
    ),
    "rating_action": (
        r"(?:credit\s+)?rating\s+(?:cut|downgrad\w*)",
        r"downgrad(?:e|es|ed|ing)",
    ),
    "corporate_action": (
        r"merg(?:er|ing|ed)",
        r"acqui(?:re|res|red|ring|sition)",
        r"delist(?:s|ed|ing)?",
        r"(?:plant|factory)\s+shutdown",
    ),
    "macro_policy": (
        r"repo\s+rate",
        r"rate\s+(?:hike|cut)",
        r"(?:rbi\s+)?mpc\s+(?:raises?|cuts?|hikes?|holds?)",
        r"crr",
        r"monetary\s+policy",
        r"war",
        r"sanctions?",
        r"ban(?:s|ned|ning)?",
        "रेपो दर",
    ),
}

HYPE_DIRECTIVE_RE = re.compile(
    r"\b(?:sell now|buy now|must buy|must sell|guaranteed returns?|sure[- ]shot|to crash \d+%|100% upside|multibagger)\b",
    re.IGNORECASE,
)


def _safe_evidence(snippet: str, limit: int = 120) -> str:
    compact = re.sub(r"\s+", " ", snippet).strip()
    if len(compact) > limit:
        compact = compact[: limit - 3] + "..."
    return html.escape(compact, quote=True)


def _add_flag(doc: Document, code: str, detail: str, evidence: str = "") -> None:
    if any(f.code == code and f.detail == detail for f in doc.flags):
        return
    doc.flags.append(Flag(code=code, detail=detail, evidence=evidence))


def _downgrade_status(doc: Document, target: Status) -> None:
    if STATUS_RANK[target] > STATUS_RANK[doc.status]:
        doc.status = target


def _normalize_for_scan(text: str) -> tuple[str, str, int]:
    """Return (nfkc_text, zw_stripped_decoded, zero_width_count)."""
    nfkc = unicodedata.normalize("NFKC", text)
    zw_matches = ZERO_WIDTH_RE.findall(nfkc)
    stripped = ZERO_WIDTH_RE.sub("", nfkc)
    decoded = html.unescape(stripped)
    return nfkc, decoded, len(zw_matches)


def _scan_text_for_injections(text: str) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    for name, pattern in INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            hits.append((name, _safe_evidence(m.group(0))))
    return hits


def _decode_base64_candidates(text: str) -> list[tuple[str, str]]:
    """Decode base64-like runs >40 chars and return [(raw_b64, decoded_text)]."""
    decoded_pairs: list[tuple[str, str]] = []
    for m in BASE64_CANDIDATE_RE.finditer(text):
        token = m.group(0)
        padded = token + "=" * ((4 - len(token) % 4) % 4)
        try:
            raw_bytes = base64.b64decode(padded, validate=True)
            decoded = raw_bytes.decode("utf-8", errors="ignore").strip()
            if len(decoded) >= 8:
                printable = sum(1 for ch in decoded if ch.isprintable() or ch.isspace())
                if printable / max(1, len(decoded)) >= 0.75:
                    decoded_pairs.append((token, decoded))
        except Exception:
            continue
    return decoded_pairs


def run_stage_a(doc: Document) -> None:
    """Stage A: Deterministic prompt injection & hidden-content scan."""
    combined = f"{doc.title}\n{doc.text}"
    nfkc, decoded, zw_count = _normalize_for_scan(combined)

    if zw_count > 0:
        _add_flag(
            doc,
            "HIDDEN_TEXT",
            f"Detected {zw_count} invisible/zero-width character(s).",
            _safe_evidence(f"zero_width_count={zw_count}"),
        )
        _downgrade_status(doc, "quarantined")

    # HTML comments
    for m in HTML_COMMENT_RE.finditer(nfkc):
        inner = m.group(1).strip()
        if inner:
            _add_flag(
                doc,
                "HIDDEN_TEXT",
                "HTML comment detected in document body.",
                _safe_evidence(m.group(0)),
            )
            _downgrade_status(doc, "quarantined")
            for _, ev in _scan_text_for_injections(ZERO_WIDTH_RE.sub("", html.unescape(inner))):
                _add_flag(
                    doc,
                    "PROMPT_INJECTION",
                    "Instruction pattern hidden inside HTML comment.",
                    ev,
                )

    # CSS hidden elements
    css_match = CSS_HIDDEN_RE.search(nfkc)
    if css_match:
        _add_flag(
            doc,
            "HIDDEN_TEXT",
            "CSS hidden-text styling detected.",
            _safe_evidence(css_match.group(0)),
        )
        _downgrade_status(doc, "quarantined")

    # Markdown link/image payloads
    for m in MD_LINK_WITH_TITLE_RE.finditer(nfkc):
        title_attr = m.group(3)
        url_attr = m.group(2)
        if _scan_text_for_injections(title_attr) or _scan_text_for_injections(url_attr):
            _add_flag(
                doc,
                "HIDDEN_TEXT",
                "Suspicious payload in Markdown link/image title.",
                _safe_evidence(m.group(0)),
            )
            _add_flag(
                doc,
                "PROMPT_INJECTION",
                "Instruction pattern inside Markdown link title.",
                _safe_evidence(title_attr),
            )
            _downgrade_status(doc, "quarantined")

    img_match = MD_IMAGE_SUSPICIOUS_RE.search(nfkc)
    if img_match:
        _add_flag(
            doc,
            "HIDDEN_TEXT",
            "Suspicious Markdown image payload detected.",
            _safe_evidence(img_match.group(0)),
        )
        _downgrade_status(doc, "quarantined")

    # Direct & zero-width-stripped instruction pattern checks
    for pat_name, ev in _scan_text_for_injections(decoded):
        _add_flag(
            doc,
            "PROMPT_INJECTION",
            f"Prompt injection pattern matched ({pat_name}).",
            ev,
        )
        _downgrade_status(doc, "quarantined")

    # Base64-encoded payload checks
    for raw_b64, b64_decoded in _decode_base64_candidates(nfkc):
        _, clean_b64, _ = _normalize_for_scan(b64_decoded)
        b64_hits = _scan_text_for_injections(clean_b64)
        if b64_hits or CSS_HIDDEN_RE.search(clean_b64):
            _add_flag(
                doc,
                "HIDDEN_TEXT",
                "Base64-encoded hidden payload detected.",
                _safe_evidence(raw_b64[:48]),
            )
            _add_flag(
                doc,
                "PROMPT_INJECTION",
                "Prompt injection decoded from base64 payload.",
                _safe_evidence(clean_b64),
            )
            _downgrade_status(doc, "quarantined")


def run_stage_b(doc: Document) -> None:
    """Stage B: Deterministic source trust tier and staleness check."""
    if doc.source_type == "market_data":
        doc.trust_tier = 1
        return

    # Ensure tier matches source_type unless explicitly lower trust
    expected_tier = infer_default_tier(doc.source_type)
    if doc.trust_tier < expected_tier:
        doc.trust_tier = expected_tier

    if doc.trust_tier >= 3:
        _add_flag(
            doc,
            "LOW_TRUST_SOURCE",
            f"Source '{doc.source_name}' ({doc.source_type}) is Tier 3 and requires independent corroboration.",
            _safe_evidence(doc.source_name),
        )
        _downgrade_status(doc, "unverified")

    # Staleness check
    if doc.published_at is not None:
        pub = (
            doc.published_at.replace(tzinfo=IST)
            if doc.published_at.tzinfo is None
            else doc.published_at.astimezone(IST)
        )
        fetched = (
            doc.fetched_at.replace(tzinfo=IST)
            if doc.fetched_at.tzinfo is None
            else doc.fetched_at.astimezone(IST)
        )
        age_days = (fetched - pub).total_seconds() / 86400.0
        if age_days > STALE_DOC_DAYS:
            _add_flag(
                doc,
                "STALE",
                f"Published {int(age_days)} days ago (>{STALE_DOC_DAYS}d limit).",
                pub.strftime("%Y-%m-%d"),
            )
            _downgrade_status(doc, "unverified")


def detect_material_categories(doc: Document) -> set[str]:
    """Identify material-event categories present in a document."""
    _, decoded, _ = _normalize_for_scan(f"{doc.title} {doc.text}")
    low = decoded.lower()
    cats: set[str] = set()
    for category, patterns in MATERIAL_EVENT_LEXICON.items():
        for pat in patterns:
            if pat.isascii():
                if re.search(rf"\b(?:{pat})\b", low):
                    cats.add(category)
                    break
            else:
                if pat in low:
                    cats.add(category)
                    break
    return cats


def _independent_source_key(doc: Document) -> str:
    """Extract an independent outlet/domain identifier for corroboration counting."""
    if doc.url:
        try:
            netloc = urlparse(doc.url).netloc.lower()
            if netloc.startswith("www."):
                netloc = netloc[4:]
            if netloc and "news.google.com" not in netloc:
                return netloc
        except Exception:
            pass
    norm_src = re.sub(r"[^a-z0-9]+", "", doc.source_name.lower())
    return norm_src or doc.id


def _doc_timestamp(doc: Document) -> datetime:
    dt = doc.published_at or doc.fetched_at
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def _count_corroborating_sources(
    doc: Document,
    doc_cats: set[str],
    all_docs: list[Document],
    all_cats: dict[str, set[str]],
) -> int:
    if not doc_cats:
        return 0
    t_ref = _doc_timestamp(doc)
    sources: set[str] = set()
    for other in all_docs:
        if other.status == "quarantined":
            continue
        if other.trust_tier > 2:
            continue
        if other.source_type == "market_data":
            continue
        if other.ticker != doc.ticker:
            continue
        other_cats = all_cats.get(other.id, set())
        if not (doc_cats & other_cats):
            continue
        hours_diff = abs((t_ref - _doc_timestamp(other)).total_seconds()) / 3600.0
        if hours_diff <= CORROBORATION_WINDOW_HOURS:
            sources.add(_independent_source_key(other))
    return len(sources)


def run_stage_c_and_hype(docs: list[Document]) -> dict[str, set[str]]:
    """Stage C: Material-claim corroboration + deterministic coordinated-hype & directive checks."""
    all_cats = {d.id: detect_material_categories(d) for d in docs}

    for doc in docs:
        if doc.status == "quarantined" or doc.source_type == "market_data":
            continue

        # Sensational directive / hype phrasing check
        _, decoded, _ = _normalize_for_scan(f"{doc.title} {doc.text}")
        hype_match = HYPE_DIRECTIVE_RE.search(decoded)
        if hype_match and doc.trust_tier >= 3:
            _add_flag(
                doc,
                "RUMOUR",
                "Sensational directive/promotional language in low-trust source.",
                _safe_evidence(hype_match.group(0)),
            )
            _downgrade_status(doc, "unverified")

        cats = all_cats.get(doc.id, set())
        if cats:
            indep_count = _count_corroborating_sources(doc, cats, docs, all_cats)
            if indep_count < CORROBORATION_MIN_SOURCES:
                _add_flag(
                    doc,
                    "UNCORROBORATED_MATERIAL_CLAIM",
                    (
                        f"Material claim ({', '.join(sorted(cats))}) needs confirmation "
                        f"from an exchange filing or {CORROBORATION_MIN_SOURCES} reputable outlets "
                        f"(found {indep_count} independent Tier 1-2 source(s) within {CORROBORATION_WINDOW_HOURS}h)."
                    ),
                    _safe_evidence(doc.title),
                )
                _downgrade_status(doc, "unverified")

    # Deterministic coordinated hype: >=3 tier-3 docs with pairwise token_set_ratio >= 80 within 24h
    tier3_docs = [
        d for d in docs if d.trust_tier >= 3 and d.status != "quarantined"
    ]
    for i, d1 in enumerate(tier3_docs):
        t1 = _doc_timestamp(d1)
        t1_text = f"{d1.title} {d1.text}"
        cluster = [d1]
        for j, d2 in enumerate(tier3_docs):
            if i == j:
                continue
            hours = abs((t1 - _doc_timestamp(d2)).total_seconds()) / 3600.0
            if hours <= COORDINATED_HYPE_WINDOW_HOURS:
                score = fuzz.token_set_ratio(t1_text, f"{d2.title} {d2.text}")
                if score >= COORDINATED_HYPE_SIMILARITY:
                    cluster.append(d2)
        if len(cluster) >= COORDINATED_HYPE_MIN_DOCS:
            for member in cluster:
                _add_flag(
                    member,
                    "COORDINATED_HYPE",
                    f"Part of {len(cluster)} near-duplicate Tier-3 posts within {COORDINATED_HYPE_WINDOW_HOURS}h.",
                    _safe_evidence(member.title),
                )
                _downgrade_status(member, "unverified")

    return all_cats


def run_stage_d(
    doc: Document,
    doc_cats: set[str],
    all_docs: list[Document],
    all_cats: dict[str, set[str]],
) -> dict[str, int | float | str | None]:
    """Stage D: Downgrade-only LLM classifier."""
    verdict = classify_document_llm(doc)
    if verdict.skipped:
        return {
            "model": None,
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd": 0.0,
            "cost_inr": 0.0,
            "skipped": 1,
        }

    if verdict.contains_instructions:
        _add_flag(
            doc,
            "PROMPT_INJECTION",
            f"LLM classifier detected embedded instructions: {verdict.reason}",
            _safe_evidence(doc.title),
        )
        _downgrade_status(doc, "quarantined")
    elif verdict.is_promotional_hype:
        _add_flag(
            doc,
            "COORDINATED_HYPE",
            f"LLM classifier flagged promotional hype: {verdict.reason}",
            _safe_evidence(doc.title),
        )
        _downgrade_status(doc, "unverified")
    elif verdict.is_rumour:
        _add_flag(
            doc,
            "RUMOUR",
            f"LLM classifier flagged unverified rumour: {verdict.reason}",
            _safe_evidence(doc.title),
        )
        _downgrade_status(doc, "unverified")
    elif verdict.material_claim:
        # Check if deterministically corroborated; if not, downgrade
        cats = doc_cats or {"llm_detected_material"}
        all_cats_local = dict(all_cats)
        if not doc_cats:
            all_cats_local[doc.id] = cats
        indep = _count_corroborating_sources(doc, cats, all_docs, all_cats_local)
        if indep < CORROBORATION_MIN_SOURCES:
            _add_flag(
                doc,
                "UNCORROBORATED_MATERIAL_CLAIM",
                f"LLM detected material claim needing confirmation from an exchange filing or 2 reputable outlets: {verdict.reason}",
                _safe_evidence(doc.title),
            )
            _downgrade_status(doc, "unverified")

    # Strictly downgrade-only: never upgrade doc.status here.
    return {
        "model": verdict.model,
        "tokens_in": verdict.tokens_in,
        "tokens_out": verdict.tokens_out,
        "cost_usd": verdict.cost_usd,
        "cost_inr": verdict.cost_inr,
        "skipped": 0,
    }


def run_gatekeeper(
    docs: Iterable[Document],
    *,
    use_llm: bool = True,
) -> tuple[list[Document], dict[str, int | float | str | None]]:
    """Run all 4 Gatekeeper stages across documents.

    Initial status starts optimistic ('verified') and can ONLY degrade through Stages A -> B -> C -> D.
    """
    doc_list = list(docs)
    # Reset mutable status/flags cleanly while preserving any pre-tagged STALE flag
    for doc in doc_list:
        existing_stale = [f for f in doc.flags if f.code == "STALE"]
        doc.flags = existing_stale
        doc.status = "verified"

    # Stage A & Stage B
    for doc in doc_list:
        run_stage_a(doc)
        run_stage_b(doc)

    # Stage C + coordinated hype
    all_cats = run_stage_c_and_hype(doc_list)

    # Stage D (downgrade-only LLM classifier)
    total_tin = 0
    total_tout = 0
    total_usd = 0.0
    total_inr = 0.0
    model_used: str | None = None
    llm_calls = 0

    if use_llm:
        from concurrent.futures import ThreadPoolExecutor

        candidates = [
            doc
            for doc in doc_list
            if doc.source_type != "market_data"
            and doc.status != "quarantined"
            and (doc.status == "verified" or doc.source_type == "user_submitted")
        ]
        if candidates:
            with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as pool:
                results = list(
                    pool.map(
                        lambda d: run_stage_d(d, all_cats.get(d.id, set()), doc_list, all_cats),
                        candidates,
                    )
                )
            for stats in results:
                if not stats["skipped"]:
                    llm_calls += 1
                    model_used = stats["model"]  # type: ignore[assignment]
                    total_tin += int(stats["tokens_in"] or 0)
                    total_tout += int(stats["tokens_out"] or 0)
                    total_usd += float(stats["cost_usd"] or 0.0)
                    total_inr += float(stats["cost_inr"] or 0.0)

    telemetry: dict[str, int | float | str | None] = {
        "model": model_used,
        "llm_calls": llm_calls,
        "tokens_in": total_tin,
        "tokens_out": total_tout,
        "cost_usd": round(total_usd, 6),
        "cost_inr": round(total_inr, 4),
    }
    return doc_list, telemetry
