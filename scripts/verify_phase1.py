"""Phase 1 smoke test: live market data + news + FeedStore for RELIANCE.NS."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.feed import FeedStore
from data.market import build_metric_document, compute_metrics, get_live_quote
from data.news import fetch_news_for_ticker


def main() -> None:
    ticker = "RELIANCE.NS"
    print(f"Fetching live quote for {ticker}...")
    quote = get_live_quote(ticker, force_refresh=True)
    print("QUOTE:", quote.model_dump())

    print(f"\nComputing 6m metrics vs NIFTY 50 for {ticker}...")
    metrics, stock_df, nifty_df = compute_metrics(ticker, force_refresh=True)
    print("METRICS:", metrics.model_dump())
    print(f"Window rows: stock={len(stock_df)}, nifty={len(nifty_df)}")

    feed = FeedStore()
    metric_doc = build_metric_document(quote, metrics, doc_id="D1")
    feed.add_existing_document(metric_doc, lines_as_passages=True)

    print(f"\nFetching live Google News RSS for {ticker}...")
    news_docs = fetch_news_for_ticker(ticker, force_refresh=True)
    for nd in news_docs:
        feed.add_existing_document(nd)

    all_docs = feed.list_documents()
    print(f"\nFeedStore total documents: {len(all_docs)}")
    print("\nMetric Document Passages:")
    for p in metric_doc.passages:
        print(f"  [{p.id}] {p.text}")

    print("\nSample News Documents (first 5):")
    for d in all_docs[1:6]:
        scope = "MACRO" if d.ticker is None else d.ticker
        print(f"  [{d.id}] Tier {d.trust_tier} ({d.source_type}) | {d.source_name} | {scope} | {d.title}")


if __name__ == "__main__":
    main()
