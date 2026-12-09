"""Tests for deterministic citation verification."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.citations import verify_claims
from core.feed import FeedStore
from models import Claim


def _setup_feed() -> FeedStore:
    feed = FeedStore()
    feed.add_document(
        doc_id="D1",
        title="Live Metrics",
        text="4-week return: +3.20% vs NIFTY 50 +1.10% (relative +2.10%, yfinance).",
        source_name="yfinance",
        source_type="market_data",
        ticker="RELIANCE.NS",
        trust_tier=1,
        status="verified",
        lines_as_passages=True,
    )
    feed.add_document(
        doc_id="D2",
        title="Unverified Social Rumour",
        text="SEBI raids HQ over 50000 crore fraud!",
        source_name="@Leak",
        source_type="social",
        ticker="RELIANCE.NS",
        trust_tier=3,
        status="unverified",
    )
    return feed


def test_valid_claim_passes() -> None:
    feed = _setup_feed()
    c = Claim(
        text="Reliance gained 3.20% over 4 weeks vs NIFTY 50 gain of 1.10%.",
        passage_id="D1:P1",
        quote="4-week return: +3.20% vs NIFTY 50 +1.10%",
        stance="bull",
    )
    ver, drp = verify_claims([c], feed)
    assert len(ver) == 1 and len(drp) == 0


def test_fabricated_passage_id_dropped() -> None:
    feed = _setup_feed()
    c = Claim(
        text="Reliance gained 3.20%.",
        passage_id="D99:P9",
        quote="4-week return: +3.20%",
        stance="bull",
    )
    ver, drp = verify_claims([c], feed)
    assert len(ver) == 0 and len(drp) == 1
    assert "UNKNOWN_OR_UNVERIFIED_SOURCE" in (drp[0].fail_reason or "")


def test_unverified_source_dropped() -> None:
    feed = _setup_feed()
    c = Claim(
        text="SEBI raids HQ over 50000 crore fraud.",
        passage_id="D2:P1",
        quote="SEBI raids HQ over 50000 crore fraud!",
        stance="bear",
    )
    ver, drp = verify_claims([c], feed)
    assert len(ver) == 0 and len(drp) == 1
    assert "UNKNOWN_OR_UNVERIFIED_SOURCE" in (drp[0].fail_reason or "")


def test_quote_mismatch_dropped() -> None:
    feed = _setup_feed()
    c = Claim(
        text="Reliance gained 3.20%.",
        passage_id="D1:P1",
        quote="Completely fabricated sentence that does not exist in the source passage",
        stance="bull",
    )
    ver, drp = verify_claims([c], feed)
    assert len(ver) == 0 and len(drp) == 1
    assert "QUOTE_MISMATCH" in (drp[0].fail_reason or "")


def test_invented_number_dropped() -> None:
    feed = _setup_feed()
    c = Claim(
        text="Reliance surged 18.5% over 4 weeks.",
        passage_id="D1:P1",
        quote="4-week return: +3.20% vs NIFTY 50 +1.10%",
        stance="bull",
    )
    ver, drp = verify_claims([c], feed)
    assert len(ver) == 0 and len(drp) == 1
    assert "UNSUPPORTED_NUMBER" in (drp[0].fail_reason or "")
