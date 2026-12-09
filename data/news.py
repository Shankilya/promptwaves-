"""Live news: Google News RSS (no key) + optional NewsAPI.org if NEWS_API_KEY is set.

We store headline + snippet only; we never scrape full articles.
"""
from __future__ import annotations

import hashlib
import html
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus, urlparse

import feedparser
import requests

import config
from models import Document, Flag

log = logging.getLogger(__name__)
_CACHE: dict[str, tuple[float, list[Document]]] = {}
_TAG = re.compile(r"<[^>]+>")
_UA = {"User-Agent": "SignalDesk/0.1 (educational research tool)"}


def classify_source(domain: str | None, publisher: str | None = None) -> tuple[str, int]:
    """Map a domain (or publisher name) to (source_type, tier)."""
    d = (domain or "").lower().removeprefix("www.")
    for dom, st in config.TIER1_DOMAINS.items():
        if d == dom or d.endswith("." + dom):
            return st, 1
    for dom in config.TIER2_DOMAINS:
        if d == dom or d.endswith("." + dom):
            return "reputable_news", 2
    if publisher and publisher.strip().lower() in config.TIER2_PUBLISHER_NAMES:
        return "reputable_news", 2
    return "other_news", 3


def domain_of(url: str | None) -> str:
    if not url:
        return ""
    return urlparse(url).netloc.lower().removeprefix("www.")


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def _title_hash(t: str) -> str:
    return hashlib.sha1(_norm_title(t).encode()).hexdigest()


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", s or ""))).strip()


def _entry_time(e: Any) -> datetime | None:
    st = e.get("published_parsed") or e.get("updated_parsed")
    return datetime(*st[:6], tzinfo=timezone.utc) if st else None


def _stale_flag(doc: Document) -> None:
    if doc.published_at and datetime.now(timezone.utc) - doc.published_at > timedelta(days=config.NEWS_STALE_DAYS):
        doc.flags.append(Flag(code="STALE", detail=f"Published more than {config.NEWS_STALE_DAYS} days ago",
                              evidence=doc.published_at.strftime("%d %b %Y")))


def fetch_rss(query: str, ticker: str | None) -> list[Document]:
    url = config.GOOGLE_NEWS_RSS.format(q=quote_plus(query))
    resp = requests.get(url, headers=_UA, timeout=config.HTTP_TIMEOUT_S)
    resp.raise_for_status()
    feed = feedparser.parse(resp.content)
    now = datetime.now(config.IST)
    docs: list[Document] = []
    for e in feed.entries:
        src = e.get("source") or {}
        publisher = src.get("title") or "Unknown publisher"
        pub_domain = domain_of(src.get("href"))
        title = _clean(e.get("title", ""))
        # Google appends " - Publisher" to titles
        suffix = f" - {publisher}"
        if title.endswith(suffix):
            title = title[: -len(suffix)].strip()
        snippet = _clean(e.get("summary", ""))
        if snippet.endswith(publisher):
            snippet = snippet[: -len(publisher)].strip()
        text = title if not snippet or _norm_title(snippet) == _norm_title(title) else f"{title}. {snippet}"
        st, tier = classify_source(pub_domain, publisher)
        doc = Document(
            ticker=ticker, title=title, source_name=f"{publisher} ({pub_domain})" if pub_domain else publisher,
            source_type=st, url=e.get("link"), published_at=_entry_time(e), fetched_at=now,
            text=text, trust_tier=tier,
        )
        _stale_flag(doc)
        docs.append(doc)
    return docs


def fetch_newsapi(query: str, ticker: str | None) -> list[Document]:
    key = os.getenv("NEWS_API_KEY")
    if not key:
        return []
    r = requests.get("https://newsapi.org/v2/everything",
                     params={"q": query, "language": "en", "sortBy": "publishedAt", "pageSize": 20},
                     headers={"X-Api-Key": key, **_UA}, timeout=config.HTTP_TIMEOUT_S)
    r.raise_for_status()
    now = datetime.now(config.IST)
    docs = []
    for a in r.json().get("articles", []):
        dom = domain_of(a.get("url"))
        st, tier = classify_source(dom, (a.get("source") or {}).get("name"))
        pub = a.get("publishedAt")
        doc = Document(
            ticker=ticker, title=_clean(a.get("title", "")),
            source_name=f"{(a.get('source') or {}).get('name', dom)} ({dom})", source_type=st,
            url=a.get("url"), published_at=datetime.fromisoformat(pub.replace("Z", "+00:00")) if pub else None,
            fetched_at=now, text=_clean(f"{a.get('title', '')}. {a.get('description') or ''}"), trust_tier=tier,
        )
        _stale_flag(doc)
        docs.append(doc)
    return docs


def dedupe(docs: list[Document], limit: int) -> list[Document]:
    seen: set[str] = set()
    out: list[Document] = []
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    for d in sorted(docs, key=lambda x: x.published_at or epoch, reverse=True):
        h = _title_hash(d.title)
        if h in seen:
            continue
        seen.add(h)
        out.append(d)
    return out[:limit]


def _safe(fn, *args) -> list[Document]:  # type: ignore[no-untyped-def]
    for i in range(2):
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001
            log.warning("news fetch %s%s failed (try %d): %s", fn.__name__, args, i + 1, e)
            time.sleep(0.5)
    return []


def get_company_news(ticker: str) -> list[Document]:
    hit = _CACHE.get(ticker)
    if hit and time.time() - hit[0] < config.NEWS_TTL_S:
        return [d.model_copy(deep=True) for d in hit[1]]
    q = f"{config.COMPANY_NAMES.get(ticker, ticker.split('.')[0])} share"
    docs = dedupe(_safe(fetch_rss, q, ticker) + _safe(fetch_newsapi, q, ticker), config.NEWS_MAX_PER_TICKER)
    _CACHE[ticker] = (time.time(), docs)
    return [d.model_copy(deep=True) for d in docs]


def get_macro_news() -> list[Document]:
    hit = _CACHE.get("__macro__")
    if hit and time.time() - hit[0] < config.NEWS_TTL_S:
        return [d.model_copy(deep=True) for d in hit[1]]
    raw: list[Document] = []
    for q in config.MACRO_QUERIES:
        raw += _safe(fetch_rss, q, None)
    docs = dedupe(raw, config.NEWS_MAX_PER_TICKER)
    _CACHE["__macro__"] = (time.time(), docs)
    return [d.model_copy(deep=True) for d in docs]
