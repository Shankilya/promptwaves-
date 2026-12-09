"""Live Indian equities & macro news fetcher (Google News RSS + optional NewsAPI)."""

from __future__ import annotations

import hashlib
import html
import os
import re
import time
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus, urlparse

import feedparser
import requests

from config import (
    COMPANY_NAMES,
    HTTP_TIMEOUT_SECONDS,
    IST,
    MACRO_QUERIES,
    MAX_NEWS_PER_TICKER,
    TIER_1_DOMAINS,
    TIER_1_REGULATOR_DOMAINS,
    TIER_2_DOMAINS,
)
from core.feed import FeedStore
from models import Document, SourceType


def _get_secret(key: str) -> str | None:
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return None


def _clean_html_snippet(raw: str) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_title_hash(title: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def classify_domain(url: str | None, source_name: str = "") -> tuple[SourceType, int]:
    """Map publisher URL/source name to (source_type, trust_tier)."""
    candidates: list[str] = []
    if url:
        try:
            netloc = urlparse(url).netloc.lower()
            if netloc:
                candidates.append(netloc)
        except Exception:
            pass
        candidates.append(url.lower())
    if source_name:
        candidates.append(source_name.lower())

    haystack = " ".join(candidates)

    for reg in TIER_1_REGULATOR_DOMAINS:
        if reg in haystack:
            return "regulator", 1
    for dom in TIER_1_DOMAINS:
        if dom in haystack:
            return "exchange_filing", 1
    for dom in TIER_2_DOMAINS:
        stem = dom.split(".")[0]
        if dom in haystack or (len(stem) >= 6 and stem in haystack):
            return "reputable_news", 2

    # Also match clean display names Google News uses for Tier 2 Indian outlets
    tier2_names = (
        "reuters",
        "economic times",
        "the economic times",
        "livemint",
        "mint",
        "business standard",
        "moneycontrol",
        "businessline",
        "the hindu businessline",
        "ndtv profit",
        "cnbc-tv18",
        "cnbctv18",
    )
    src_low = source_name.lower()
    if any(name in src_low for name in tier2_names):
        return "reputable_news", 2

    return "other_news", 3


def _parse_pub_date(entry: Any) -> datetime | None:
    for attr in ("published", "updated"):
        raw = entry.get(attr)
        if raw:
            try:
                dt = parsedate_to_datetime(raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=IST)
                return dt.astimezone(IST)
            except Exception:
                pass
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        try:
            return datetime(*parsed[:6], tzinfo=IST)
        except Exception:
            pass
    return None


def _rss_cache_path(query: str) -> str:
    h = hashlib.sha1(query.encode("utf-8")).hexdigest()[:12]
    return f"news_{h}.json"


def _fetch_google_rss(query: str) -> list[dict[str, Any]]:
    from config import DATA_CACHE_DIR
    import json

    url = (
        f"https://news.google.com/rss/search?q={quote_plus(query)}"
        "&hl=en-IN&gl=IN&ceid=IN:en"
    )
    headers = {"User-Agent": "Mozilla/5.0 (SignalDesk Research; +https://github.com)"}
    cache_file = DATA_CACHE_DIR / _rss_cache_path(query)

    try:
        resp = requests.get(url, headers=headers, timeout=(4, 6))
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)
        items: list[dict[str, Any]] = []
        for entry in parsed.entries:
            raw_title = _clean_html_snippet(entry.get("title", ""))
            if not raw_title:
                continue
            src_obj = entry.get("source") or {}
            source_name = ""
            source_url = entry.get("link")
            if isinstance(src_obj, dict):
                source_name = str(src_obj.get("title") or "").strip()
                if src_obj.get("href"):
                    source_url = str(src_obj.get("href"))
            if not source_name and " - " in raw_title:
                title_part, maybe_src = raw_title.rsplit(" - ", 1)
                raw_title = title_part.strip()
                source_name = maybe_src.strip()
            elif source_name and raw_title.endswith(f" - {source_name}"):
                raw_title = raw_title[: -len(f" - {source_name}")].strip()

            summary = _clean_html_snippet(entry.get("summary", ""))
            if summary and raw_title.lower() not in summary.lower():
                body = f"{raw_title}. {summary}"
            else:
                body = f"{raw_title}. Reported by {source_name or 'news outlet'}."

            source_type, tier = classify_domain(source_url, source_name)
            pub_dt = _parse_pub_date(entry)
            items.append(
                {
                    "title": raw_title,
                    "text": body,
                    "source_name": source_name or "Google News RSS",
                    "source_type": source_type,
                    "trust_tier": tier,
                    "url": entry.get("link") or source_url,
                    "published_at": pub_dt,
                }
            )
        if items:
            try:
                DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                serializable = [
                    {
                        **it,
                        "published_at": it["published_at"].isoformat()
                        if it["published_at"]
                        else None,
                    }
                    for it in items
                ]
                cache_file.write_text(json.dumps(serializable), encoding="utf-8")
            except Exception:
                pass
        return items
    except Exception:
        try:
            if cache_file.exists():
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                for it in raw:
                    if it.get("published_at"):
                        it["published_at"] = datetime.fromisoformat(it["published_at"])
                return raw
        except Exception:
            pass
        return []


def _fetch_optional_newsapi(company_query: str) -> list[dict[str, Any]]:
    api_key = _get_secret("NEWS_API_KEY")
    if not api_key:
        return []
    try:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": f'"{company_query}" AND (NSE OR India OR share OR stock)',
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": 8,
                "apiKey": api_key,
            },
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
        articles = data.get("articles") or []
        results: list[dict[str, Any]] = []
        for art in articles:
            title = _clean_html_snippet(art.get("title") or "")
            desc = _clean_html_snippet(art.get("description") or "")
            if not title:
                continue
            # Verify Indian company relevance
            combined = f"{title} {desc}".lower()
            if not any(
                kw in combined
                for kw in ("india", "nse", "bse", "nifty", "sensex", "rupee", "rbi", "sebi", company_query.split()[0].lower())
            ):
                continue
            src_name = str((art.get("source") or {}).get("name") or "NewsAPI")
            url = art.get("url")
            source_type, tier = classify_domain(url, src_name)
            pub_dt = None
            if art.get("publishedAt"):
                try:
                    pub_dt = datetime.fromisoformat(
                        art["publishedAt"].replace("Z", "+00:00")
                    ).astimezone(IST)
                except Exception:
                    pass
            results.append(
                {
                    "title": title,
                    "text": f"{title}. {desc}".strip(),
                    "source_name": src_name,
                    "source_type": source_type,
                    "trust_tier": tier,
                    "url": url,
                    "published_at": pub_dt,
                }
            )
        return results
    except Exception:
        return []


def fetch_company_news(ticker: str, limit: int = MAX_NEWS_PER_TICKER) -> list[dict[str, Any]]:
    """Fetch, dedupe, and sort live news items for an NSE ticker."""
    company = COMPANY_NAMES.get(ticker, ticker.replace(".NS", ""))
    primary_name = company.split()[0] if ticker in ("TCS.NS", "SBIN.NS") else company
    query = f"{primary_name} share"

    raw_items = _fetch_google_rss(query)
    raw_items.extend(_fetch_optional_newsapi(primary_name))

    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in raw_items:
        h = _normalize_title_hash(item["title"])
        if h in seen:
            continue
        seen.add(h)
        deduped.append(item)

    deduped.sort(
        key=lambda x: x["published_at"] or datetime.min.replace(tzinfo=IST),
        reverse=True,
    )
    return deduped[:limit]


def fetch_macro_news(limit_per_query: int = 5) -> list[dict[str, Any]]:
    """Fetch India macro/market-wide news items (ticker=None) concurrently."""
    from concurrent.futures import ThreadPoolExecutor

    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(MACRO_QUERIES)) as pool:
        batches = list(pool.map(_fetch_google_rss, MACRO_QUERIES))

    for items in batches:
        for item in items[:limit_per_query]:
            h = _normalize_title_hash(item["title"])
            if h not in seen:
                seen.add(h)
                results.append(item)
    results.sort(
        key=lambda x: x["published_at"] or datetime.min.replace(tzinfo=IST),
        reverse=True,
    )
    return results


def populate_live_news_feed(ticker: str, feed: FeedStore) -> list[Document]:
    """Fetch company + macro news and insert them into the FeedStore."""
    added: list[Document] = []
    for item in fetch_company_news(ticker):
        doc = feed.add_document(
            title=item["title"],
            text=item["text"],
            source_name=item["source_name"],
            source_type=item["source_type"],
            ticker=ticker,
            url=item["url"],
            published_at=item["published_at"],
            trust_tier=item["trust_tier"],
            status="unverified",
        )
        added.append(doc)

    for item in fetch_macro_news():
        doc = feed.add_document(
            title=item["title"],
            text=item["text"],
            source_name=item["source_name"],
            source_type=item["source_type"],
            ticker=None,
            url=item["url"],
            published_at=item["published_at"],
            trust_tier=item["trust_tier"],
            status="unverified",
        )
        added.append(doc)

    return added
