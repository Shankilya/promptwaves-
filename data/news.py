"""Live news fetcher via Google News RSS (and optional keyed API) with domain trust mapping."""

from __future__ import annotations

import hashlib
import html
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus, urlparse

import feedparser
import requests

import config
from models import Document, SourceType

_NEWS_CACHE: dict[str, tuple[float, list[Document]]] = {}
_MACRO_CACHE: tuple[float, list[Document]] | None = None

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


def _strip_html(raw: str) -> str:
    text = html.unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _norm_title_hash(title: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", "", title.lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _extract_domain(url: str | None) -> str | None:
    if not url:
        return None
    try:
        netloc = urlparse(url).netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc or None
    except Exception:
        return None


def classify_source(
    url: str | None,
    source_name: str = "",
    explicit_type: SourceType | None = None,
) -> tuple[SourceType, int, str | None]:
    """Map publisher URL or outlet name to (source_type, trust_tier, domain)."""
    domain = _extract_domain(url)
    # Google News RSS puts the real publisher in source_name/source_href; fallback to outlet name map
    if (not domain or "news.google.com" in domain) and source_name:
        lower_name = source_name.strip().lower()
        for outlet_key, mapped_domain in config.REPUTABLE_OUTLET_NAMES.items():
            if outlet_key in lower_name:
                domain = mapped_domain
                break

    if domain:
        for reg_dom in config.TIER1_REGULATOR_DOMAINS:
            if domain == reg_dom or domain.endswith("." + reg_dom):
                return ("regulator", 1, domain)
        for ex_dom in config.TIER1_EXCHANGE_DOMAINS:
            if domain == ex_dom or domain.endswith("." + ex_dom):
                return ("exchange_filing", 1, domain)
        for rep_dom in config.TIER2_REPUTABLE_DOMAINS:
            if domain == rep_dom or domain.endswith("." + rep_dom):
                return ("reputable_news", 2, domain)

    if explicit_type == "market_data":
        return ("market_data", 1, domain)
    if explicit_type == "regulator":
        return ("regulator", 1, domain)
    if explicit_type == "exchange_filing":
        return ("exchange_filing", 1, domain)
    if explicit_type == "reputable_news":
        return ("reputable_news", 2, domain)
    if explicit_type in ("social", "user_submitted"):
        return (explicit_type, 3, domain)

    return ("other_news", 3, domain)


def _parse_pub_date(entry: Any) -> datetime | None:
    raw = entry.get("published") or entry.get("updated")
    if raw:
        try:
            dt = parsedate_to_datetime(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            pass
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        try:
            return datetime(*parsed[:6], tzinfo=timezone.utc)
        except Exception:
            pass
    return None


def fetch_google_news_rss(
    query: str,
    ticker: str | None,
    limit: int = config.MAX_NEWS_PER_TICKER,
) -> list[Document]:
    """Fetch Google News India RSS entries for a query."""
    url = (
        f"https://news.google.com/rss/search?"
        f"q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    )
    docs: list[Document] = []
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=config.HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)
    except Exception:
        return docs

    now = datetime.now(timezone.utc)
    seen_hashes: set[str] = set()

    for entry in parsed.entries:
        raw_title = _strip_html(entry.get("title", ""))
        if not raw_title:
            continue

        # Google News often appends " - Publisher Name" to title
        source_obj = entry.get("source") or {}
        publisher_name = ""
        publisher_url = None
        if isinstance(source_obj, dict):
            publisher_name = (source_obj.get("title") or "").strip()
            publisher_url = source_obj.get("href")
        else:
            publisher_name = getattr(source_obj, "title", "") or ""
            publisher_url = getattr(source_obj, "href", None)

        title = raw_title
        if publisher_name and raw_title.endswith(f" - {publisher_name}"):
            title = raw_title[: -(len(publisher_name) + 3)].strip()
        elif " - " in raw_title and not publisher_name:
            parts = raw_title.rsplit(" - ", 1)
            if len(parts[1]) <= 40:
                title, publisher_name = parts[0].strip(), parts[1].strip()

        h = _norm_title_hash(title)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        summary = _strip_html(entry.get("summary", ""))
        if not summary or summary.lower() == title.lower():
            doc_text = title
        elif title.lower() in summary.lower():
            doc_text = summary
        else:
            doc_text = f"{title}. {summary}"

        link = entry.get("link") or publisher_url
        pub_dt = _parse_pub_date(entry)
        src_type, tier, domain = classify_source(publisher_url or link, publisher_name)

        docs.append(
            Document(
                id="",  # assigned when added to FeedStore
                ticker=ticker,
                title=title,
                source_name=publisher_name or domain or "Google News RSS",
                source_type=src_type,
                url=link,
                published_at=pub_dt,
                fetched_at=now,
                text=doc_text,
                trust_tier=tier,
                status="unverified",
                domain=domain,
            )
        )
        if len(docs) >= limit:
            break

    return docs


def fetch_optional_newsapi(query: str, ticker: str | None, limit: int = 5) -> list[Document]:
    """Optional NewsAPI fetch if NEWS_API_KEY is configured and returns Indian company news."""
    api_key = os.getenv("NEWS_API_KEY", "").strip()
    if not api_key:
        return []
    try:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": query,
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": limit,
                "apiKey": api_key,
            },
            timeout=config.HTTP_TIMEOUT_SECONDS,
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
        articles = data.get("articles") or []
    except Exception:
        return []

    now = datetime.now(timezone.utc)
    docs: list[Document] = []
    for art in articles:
        title = _strip_html(art.get("title") or "")
        desc = _strip_html(art.get("description") or "")
        if not title:
            continue
        url = art.get("url")
        src_name = (art.get("source") or {}).get("name") or "NewsAPI"
        src_type, tier, domain = classify_source(url, src_name)
        pub_dt = None
        if art.get("publishedAt"):
            try:
                pub_dt = datetime.fromisoformat(art["publishedAt"].replace("Z", "+00:00"))
            except Exception:
                pub_dt = None
        text = f"{title}. {desc}" if desc else title
        docs.append(
            Document(
                id="",
                ticker=ticker,
                title=title,
                source_name=src_name,
                source_type=src_type,
                url=url,
                published_at=pub_dt,
                fetched_at=now,
                text=text,
                trust_tier=tier,
                status="unverified",
                domain=domain,
            )
        )
    return docs


def fetch_macro_news(force_refresh: bool = False) -> list[Document]:
    """Fetch macro RSS headlines once and share across all tickers."""
    global _MACRO_CACHE
    now_ts = time.time()
    if not force_refresh and _MACRO_CACHE is not None:
        ts, cached = _MACRO_CACHE
        if now_ts - ts < config.NEWS_TTL_SECONDS:
            return [d.model_copy(deep=True) for d in cached]

    with ThreadPoolExecutor(max_workers=len(config.MACRO_NEWS_QUERIES) or 2) as pool:
        results = list(pool.map(lambda mq: fetch_google_news_rss(mq, ticker=None, limit=5), config.MACRO_NEWS_QUERIES))
    macro_docs = [doc for sub in results for doc in sub]
    _MACRO_CACHE = (now_ts, macro_docs)
    return [d.model_copy(deep=True) for d in macro_docs]


def fetch_news_for_ticker(ticker: str, force_refresh: bool = False) -> list[Document]:
    """Fetch deduplicated company news + macro news for a ticker in parallel."""
    cache_key = f"news:{ticker}"
    now_ts = time.time()
    if not force_refresh and cache_key in _NEWS_CACHE:
        ts, cached = _NEWS_CACHE[cache_key]
        if now_ts - ts < config.NEWS_TTL_SECONDS:
            return [d.model_copy(deep=True) for d in cached]

    company_q = config.NEWS_QUERIES.get(ticker, ticker.replace(".NS", ""))
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_rss = pool.submit(fetch_google_news_rss, f"{company_q} share", ticker, config.MAX_NEWS_PER_TICKER)
        f_api = pool.submit(fetch_optional_newsapi, f"{company_q} India stock", ticker, 5)
        f_mac = pool.submit(fetch_macro_news, False)
        company_docs = f_rss.result() + f_api.result()
        macro_docs = f_mac.result()

    # Dedupe across combined results while preserving newest first
    seen: set[str] = set()
    combined: list[Document] = []

    def _sort_key(d: Document) -> float:
        dt = d.published_at or d.fetched_at
        return dt.timestamp() if dt else 0.0

    for d in sorted(company_docs, key=_sort_key, reverse=True):
        h = _norm_title_hash(d.title)
        if h not in seen:
            seen.add(h)
            combined.append(d)
        if len(combined) >= config.MAX_NEWS_PER_TICKER:
            break

    macro_added = 0
    for d in sorted(macro_docs, key=_sort_key, reverse=True):
        h = _norm_title_hash(d.title)
        if h not in seen:
            seen.add(h)
            combined.append(d)
            macro_added += 1
        if macro_added >= 6:
            break

    _NEWS_CACHE[cache_key] = (now_ts, combined)
    return [d.model_copy(deep=True) for d in combined]
