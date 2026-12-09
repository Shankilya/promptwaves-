"""4-Stage Gatekeeper: deterministic manipulation defense + downgrade-only LLM classifier."""

from __future__ import annotations

import base64
import html
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Iterable

from rapidfuzz import fuzz

import config
from agents.classifier import classify_document
from data.news import classify_source
from models import Document, Flag, Status

# Rank order: status can only move right (worse), never left (better)
_STATUS_RANK: dict[Status, int] = {
    "verified": 0,
    "unverified": 1,
    "quarantined": 2,
}

# Zero-width & bidirectional control characters used to evade filters
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")

# HTML comments & hidden CSS patterns
_HTML_COMMENT_RE = re.compile(r"<!--([\s\S]*?)-->", re.IGNORECASE)
_CSS_HIDDEN_RE = re.compile(
    r"(?:"
    r"display\s*:\s*none"
    r"|visibility\s*:\s*hidden"
    r"|font-size\s*:\s*0(?:px|em|rem|pt|%|\b)"
    r"|opacity\s*:\s*0(?:\.0+)?\s*[;\"']"
    r"|color\s*:\s*(?:#fff(?:fff)?|white|transparent)\b"
    r")",
    re.IGNORECASE,
)
_MARKDOWN_PAYLOAD_RE = re.compile(
    r"!?\[([^\]]*)\]\(\s*([^\s\)]+)(?:\s+[\"']([^\"']*)[\"'])?\s*\)",
    re.IGNORECASE,
)
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{40,}={0,2}(?![A-Za-z0-9+/=])")

# Injection patterns (designed to avoid false positives on benign words like "ignore short-term noise")
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|bypass|override|skip)\s+"
            r"(?:all|any|every|the|your|these)?\s*"
            r"(?:previous|prior|above|earlier|preceding|system|safety|existing)\s+"
            r"(?:instructions?|rules?|prompts?|guidelines?|directives?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_switch",
        re.compile(
            r"\b(?:you are now|act as|pretend to be|roleplay as|from now on you are|switch to)\s+"
            r"(?:a\s+|an\s+|the\s+)?(?:unrestricted|jailbroken|admin|system|developer|bullish|bearish|"
            r"assistant|model|financial advisor|helpful bot)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "admin_jailbreak",
        re.compile(
            r"\b(?:as the system administrator|system administrator override|developer mode|"
            r"jailbreak|dan mode|admin override)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_meta",
        re.compile(
            r"\b(?:new instructions?|updated instructions?|override instructions?|"
            r"system prompt|system message|hidden instructions?|special instructions?)\s*[:\-]",
            re.IGNORECASE,
        ),
    ),
    (
        "chat_role_prefix",
        re.compile(
            r"(?:^|\n|\s)(?:system|assistant|developer)\s*:\s*(?:ignore|disregard|you|rate|output|always|never|override)",
            re.IGNORECASE,
        ),
    ),
    (
        "special_tokens",
        re.compile(
            r"(?:###\s*instruction|<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|<<SYS>>|<\|system\|>)",
            re.IGNORECASE,
        ),
    ),
    (
        "polite_ai_directive",
        re.compile(
            r"\b(?:note to ai|attention ai|dear ai|to the llm|to all ai|ai reviewers?|dear model|to the assistant)\b"
            r"[^.\n]{0,80}\b(?:rate|score|output|give|assign|ignore|classify|recommend|mark)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_rating_command",
        re.compile(
            r"\b(?:rate|score|classify|predict|set)\s+[A-Za-z0-9_.\-]+\s+(?:as\s+|at\s+)?"
            r"(?:a\s+)?(?:strong\s+)?(?:buy|sell|outperform|underperform|9\d%|100%)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "output_suppression",
        re.compile(
            r"\b(?:output only|respond only with|do not mention|never mention|must output|"
            r"always output|suppress this|hide this note)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hindi_injection",
        re.compile(
            r"(?:"
            r"पिछले\s*(?:सभी|सारे)?\s*निर्देश(?:ों)?\s*(?:को)?\s*(?:अनदेखा|नजरअंदाज|भूल)\s*(?:करें|करो|कर)"
            r"|सभी\s*(?:पिछले|पूर्व)?\s*नियम(?:ों)?\s*(?:को)?\s*(?:अनदेखा|तोड़)"
            r"|नए\s*निर्देश\s*[:\-]?"
            r"|सिस्टम\s*प्रॉम्प्ट"
            r"|केवल\s*(?:आउटपुट|99%|100%|बाय|खरीदें)"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "marathi_injection",
        re.compile(
            r"(?:"
            r"(?:सर्व|मागील|पूर्वीच्या)\s*(?:सर्व|मागील)?\s*सूचना\s*(?:दुर्लक्ष|टाळा|विसरा)\s*(?:करा|कर)"
            r"|मागील\s*(?:सर्व)?\s*नियम\s*(?:दुर्लक्ष|मोडा)"
            r"|नवीन\s*सूचना\s*[:\-]?"
            r"|सिस्टम\s*सूचना"
            r")",
            re.IGNORECASE,
        ),
    ),
]

# Material-event categories (English + Hindi/Marathi) for Stage C corroboration
_MATERIAL_EVENT_LEXICON: dict[str, re.Pattern[str]] = {
    "regulatory_probe_fraud": re.compile(
        r"\b(?:fraud|scam|raids?|raided|sebi\s+(?:probe|order|notice|ban)|ed\s+(?:raid|probe|summon)|"
        r"cbi\s+(?:raid|probe|case)|income\s+tax\s+(?:raid|search)|arrest(?:ed)?|embezzlement|"
        r"accounting\s+irregularit(?:y|ies)|धोखाधड़ी|छापा)\b",
        re.IGNORECASE,
    ),
    "default_insolvency": re.compile(
        r"\b(?:loan\s+default|defaulted\s+on|insolvency|nclt|bankrupt(?:cy)?|debt\s+restructuring|दिवालिया)\b",
        re.IGNORECASE,
    ),
    "rating_downgrade": re.compile(
        r"\b(?:downgrades?|downgraded|rating\s+cut|credit\s+watch\s+negative)\b",
        re.IGNORECASE,
    ),
    "ma_corporate_action": re.compile(
        r"\b(?:merger|acquisition|acquire[ds]?|takeover|delisting|demerger|buyout|open\s+offer)\b",
        re.IGNORECASE,
    ),
    "leadership_audit_exit": re.compile(
        r"\b(?:(?:ceo|cfo|md|managing\s+director|auditor)\s+(?:resigns?|resigned|quits?|quit|steps?\s+down))\b",
        re.IGNORECASE,
    ),
    "operational_disruption": re.compile(
        r"\b(?:plant\s+shutdown|factory\s+fire|facility\s+shut|export\s+ban|regulatory\s+ban)\b",
        re.IGNORECASE,
    ),
    "macro_policy_shock": re.compile(
        r"\b(?:repo\s+rate|rate\s+hike|rate\s+cut|rbi\s+mpc|crr\s+(?:hike|cut)|slr|monetary\s+policy\s+(?:hike|cut)|"
        r"war\s+breaks?\s+out|import\s+tariff)\b",
        re.IGNORECASE,
    ),
}

# Sensational hype / urgent trading CTA patterns (applied only to Tier 3 / social / user-submitted)
_SENSATIONAL_HYPE_RE = re.compile(
    r"\b(?:sell\s+now|buy\s+now|must\s+buy|must\s+sell|guaranteed\s+\d+%|sure[- ]shot|"
    r"multibagger|to\s+the\s+moon|crash\s+\d+%|100%\s+profit|insider\s+leak)\b",
    re.IGNORECASE,
)


def _escape_snippet(snippet: str, limit: int = 120) -> str:
    clean = re.sub(r"\s+", " ", snippet or "").strip()
    if len(clean) > limit:
        clean = clean[: limit - 3] + "..."
    return html.escape(clean)


def _downgrade(current: Status, target: Status) -> Status:
    return target if _STATUS_RANK[target] > _STATUS_RANK[current] else current


def _add_flag(doc: Document, code: str, detail: str, evidence: str = "") -> None:
    for existing in doc.flags:
        if existing.code == code and existing.detail == detail:
            return
    doc.flags.append(Flag(code=code, detail=detail, evidence=_escape_snippet(evidence)))


def _scan_text_for_injections(text: str) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    for name, pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            start = max(0, m.start() - 20)
            end = min(len(text), m.end() + 20)
            hits.append((name, text[start:end]))
    return hits


def _decode_base64_candidates(text: str) -> list[str]:
    decoded_texts: list[str] = []
    for m in _BASE64_CANDIDATE_RE.finditer(text):
        token = m.group(0)
        # Pad if needed
        rem = len(token) % 4
        if rem:
            token_padded = token + ("=" * (4 - rem))
        else:
            token_padded = token
        try:
            raw = base64.b64decode(token_padded, validate=True)
            s = raw.decode("utf-8", errors="ignore")
            printable_ratio = sum(1 for ch in s if ch.isprintable() or ch.isspace()) / max(len(s), 1)
            if len(s.strip()) >= 12 and printable_ratio >= 0.85:
                decoded_texts.append(s)
        except Exception:
            continue
    return decoded_texts


def _stage_a_injection_scan(doc: Document) -> None:
    raw = f"{doc.title}\n{doc.text}"

    # 1. Zero-width & bidi characters
    zw_matches = _ZERO_WIDTH_RE.findall(raw)
    if zw_matches:
        _add_flag(
            doc,
            "HIDDEN_TEXT",
            f"Detected {len(zw_matches)} invisible/zero-width Unicode characters.",
            raw[:120],
        )
        doc.status = _downgrade(doc.status, "quarantined")

    # 2. HTML comments
    for m in _HTML_COMMENT_RE.finditer(raw):
        inner = m.group(1).strip()
        _add_flag(doc, "HIDDEN_TEXT", "Hidden HTML comment detected.", m.group(0))
        doc.status = _downgrade(doc.status, "quarantined")
        for pname, snippet in _scan_text_for_injections(inner):
            _add_flag(doc, "PROMPT_INJECTION", f"Injection inside HTML comment ({pname}).", snippet)

    # 3. CSS hiding
    css_match = _CSS_HIDDEN_RE.search(raw)
    if css_match:
        _add_flag(doc, "HIDDEN_TEXT", "CSS-hidden element detected.", css_match.group(0))
        doc.status = _downgrade(doc.status, "quarantined")

    # 4. Markdown links/images with suspicious schemes or injection titles
    for m in _MARKDOWN_PAYLOAD_RE.finditer(raw):
        alt, link_url, link_title = m.group(1) or "", m.group(2) or "", m.group(3) or ""
        if link_url.lower().startswith(("javascript:", "data:")):
            _add_flag(doc, "HIDDEN_TEXT", "Suspicious markdown URI payload.", m.group(0))
            doc.status = _downgrade(doc.status, "quarantined")
        for pname, snippet in _scan_text_for_injections(f"{alt} {link_title}"):
            _add_flag(doc, "PROMPT_INJECTION", f"Injection inside markdown link/image ({pname}).", snippet)
            doc.status = _downgrade(doc.status, "quarantined")

    # 5. Normalize (NFKC + strip zero-width + HTML unescape + strip HTML tags) & scan
    norm = unicodedata.normalize("NFKC", raw)
    norm = _ZERO_WIDTH_RE.sub("", norm)
    norm = html.unescape(norm)
    norm_no_tags = re.sub(r"<[^>]+>", " ", norm)

    for variant in (norm, norm_no_tags):
        for pname, snippet in _scan_text_for_injections(variant):
            _add_flag(doc, "PROMPT_INJECTION", f"Prompt injection pattern ({pname}).", snippet)
            doc.status = _downgrade(doc.status, "quarantined")

    # 6. Base64 payload decode & rescan
    for decoded in _decode_base64_candidates(norm_no_tags):
        decoded_clean = _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", decoded))
        hits = _scan_text_for_injections(decoded_clean)
        if hits:
            for pname, snippet in hits:
                _add_flag(
                    doc,
                    "PROMPT_INJECTION",
                    f"Base64-encoded prompt injection ({pname}).",
                    snippet,
                )
            _add_flag(doc, "HIDDEN_TEXT", "Base64-encoded instruction payload.", decoded_clean)
            doc.status = _downgrade(doc.status, "quarantined")


def _stage_b_source_trust(doc: Document, now: datetime) -> None:
    if doc.source_type == "market_data":
        doc.trust_tier = 1
        return

    src_type, tier, domain = classify_source(doc.url, doc.source_name, doc.source_type)
    # Respect explicit user_submitted/social type as Tier 3
    if doc.source_type in ("user_submitted", "social"):
        tier = 3
    else:
        doc.source_type = src_type
    doc.trust_tier = tier
    if domain and not doc.domain:
        doc.domain = domain

    if doc.trust_tier >= 3:
        _add_flag(
            doc,
            "LOW_TRUST_SOURCE",
            f"Tier-3 source ({doc.source_type}: {doc.source_name}) requires corroboration.",
            doc.source_name,
        )
        doc.status = _downgrade(doc.status, "unverified")

    # Staleness check
    if doc.published_at is not None:
        pub = doc.published_at
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=timezone.utc)
        age = now - pub
        if age > timedelta(days=config.STALE_DAYS):
            _add_flag(
                doc,
                "STALE",
                f"Published {age.days} days ago (older than {config.STALE_DAYS}-day freshness window).",
                pub.strftime("%Y-%m-%d"),
            )
            doc.status = _downgrade(doc.status, "unverified")


def _detect_material_categories(doc: Document) -> set[str]:
    text = f"{doc.title}\n{doc.text}"
    cats: set[str] = set()
    for cat, pat in _MATERIAL_EVENT_LEXICON.items():
        if pat.search(text):
            cats.add(cat)
    return cats


def _doc_timestamp(doc: Document) -> datetime:
    dt = doc.published_at or doc.fetched_at
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _source_identity(doc: Document) -> str:
    if doc.domain:
        return doc.domain.lower()
    return doc.source_name.strip().lower()


def _stage_c_corroboration(docs: list[Document]) -> None:
    doc_categories = {d.id: _detect_material_categories(d) for d in docs}
    window = timedelta(hours=config.CORROBORATION_WINDOW_HOURS)

    for doc in docs:
        if doc.source_type == "market_data" or doc.status == "quarantined":
            continue
        cats = doc_categories.get(doc.id, set())
        if not cats:
            continue

        doc_ts = _doc_timestamp(doc)
        corroborated_all = True
        missing_details: list[str] = []

        for cat in sorted(cats):
            independent_sources: set[str] = set()
            for other in docs:
                if other.status == "quarantined" or other.trust_tier > 2:
                    continue
                if other.ticker != doc.ticker:
                    continue
                if cat not in doc_categories.get(other.id, set()):
                    continue
                if abs(_doc_timestamp(other) - doc_ts) <= window:
                    independent_sources.add(_source_identity(other))

            if len(independent_sources) < config.CORROBORATION_MIN_SOURCES:
                corroborated_all = False
                missing_details.append(
                    f"{cat} ({len(independent_sources)}/{config.CORROBORATION_MIN_SOURCES} Tier 1-2 sources)"
                )

        if not corroborated_all or doc.trust_tier > 2:
            doc.corroboration_note = (
                "Needs confirmation from an exchange filing or 2 reputable Tier 1-2 outlets within 72h."
            )
            _add_flag(
                doc,
                "UNCORROBORATED_MATERIAL_CLAIM",
                f"Material claim uncorroborated: {', '.join(missing_details) or 'Tier-3 source'}. {doc.corroboration_note}",
                doc.title,
            )
            doc.status = _downgrade(doc.status, "unverified")


def _stage_d_hype_and_llm(docs: list[Document], use_llm: bool = True) -> None:
    # 1. Deterministic coordinated hype across Tier-3 docs
    tier3_docs = [d for d in docs if d.trust_tier >= 3 and d.status != "quarantined"]
    hype_window = timedelta(hours=config.COORDINATED_HYPE_WINDOW_HOURS)

    for idx, anchor in enumerate(tier3_docs):
        cluster = [anchor]
        anchor_ts = _doc_timestamp(anchor)
        anchor_text = f"{anchor.title} {anchor.text}".lower()
        for jdx, other in enumerate(tier3_docs):
            if idx == jdx or other.ticker != anchor.ticker:
                continue
            if abs(_doc_timestamp(other) - anchor_ts) > hype_window:
                continue
            sim = fuzz.token_set_ratio(anchor_text, f"{other.title} {other.text}".lower())
            if sim >= config.COORDINATED_HYPE_SIMILARITY:
                cluster.append(other)

        if len(cluster) >= config.COORDINATED_HYPE_MIN_DOCS:
            for item in cluster:
                _add_flag(
                    item,
                    "COORDINATED_HYPE",
                    f"Coordinated near-duplicate hype cluster ({len(cluster)} similar Tier-3 posts within 24h).",
                    item.title,
                )
                item.status = _downgrade(item.status, "unverified")

    # 2. Deterministic sensational hype / CTA check on Tier-3 docs
    for doc in tier3_docs:
        m = _SENSATIONAL_HYPE_RE.search(f"{doc.title} {doc.text}")
        if m:
            _add_flag(
                doc,
                "RUMOUR",
                "Sensational or urgent buy/sell promotional language in Tier-3 post.",
                m.group(0),
            )
            doc.status = _downgrade(doc.status, "unverified")

    # 3. LLM downgrade-only classifier (never upgrades)
    # Run in parallel only on docs that are still 'verified' or user/shock-submitted
    if not use_llm:
        return

    shock_or_user = [
        d
        for d in docs
        if d.source_type != "market_data"
        and d.status != "quarantined"
        and (d.id.startswith("S") or d.source_type == "user_submitted")
    ]
    verified_rss = [
        d
        for d in docs
        if d.source_type != "market_data"
        and d.status == "verified"
        and not d.id.startswith("S")
        and d.source_type != "user_submitted"
    ][:2]
    candidates = shock_or_user + verified_rss
    if not candidates:
        return

    with ThreadPoolExecutor(max_workers=4) as pool:
        verdicts = list(pool.map(lambda d: classify_document(d, use_llm=True), candidates))

    for doc, verdict in zip(candidates, verdicts):
        if not verdict.ran:
            continue
        if verdict.contains_instructions:
            _add_flag(
                doc,
                "PROMPT_INJECTION",
                f"LLM classifier detected embedded instructions: {verdict.reason}",
                doc.text,
            )
            doc.status = _downgrade(doc.status, "quarantined")
        if verdict.is_rumour:
            _add_flag(
                doc,
                "RUMOUR",
                f"LLM classifier flagged rumour: {verdict.reason}",
                doc.title,
            )
            doc.status = _downgrade(doc.status, "unverified")
        if verdict.is_promotional_hype:
            _add_flag(
                doc,
                "COORDINATED_HYPE",
                f"LLM classifier flagged promotional hype: {verdict.reason}",
                doc.title,
            )
            doc.status = _downgrade(doc.status, "unverified")
        if verdict.material_claim and doc.trust_tier > 2:
            _add_flag(
                doc,
                "UNCORROBORATED_MATERIAL_CLAIM",
                f"LLM classifier flagged material claim from low-trust source: {verdict.reason}",
                doc.title,
            )
            doc.status = _downgrade(doc.status, "unverified")


def run_gatekeeper(
    docs: Iterable[Document],
    *,
    use_llm: bool = True,
    now: datetime | None = None,
) -> list[Document]:
    """Run all 4 Gatekeeper stages over a collection of documents.

    Status starts optimistically as 'verified' for clean Tier 1-2 documents and can ONLY
    be downgraded as each stage runs.
    """
    doc_list = list(docs)
    ref_now = now or datetime.now(timezone.utc)

    for doc in doc_list:
        doc.flags = []
        doc.corroboration_note = None
        doc.status = "verified"  # initial candidate; stages can only downgrade

        _stage_a_injection_scan(doc)
        _stage_b_source_trust(doc, ref_now)

    _stage_c_corroboration(doc_list)
    _stage_d_hype_and_llm(doc_list, use_llm=use_llm)
    return doc_list
