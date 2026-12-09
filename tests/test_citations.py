"""Unit tests for deterministic citation verifier."""

from __future__ import annotations

from datetime import datetime

from config import IST
from core.citations import compute_citation_integrity, verify_claims
from core.feed import FeedStore
from models import Claim


def _setup_feed() -> FeedStore:
    feed = FeedStore()
    now = datetime.now(IST)
    feed.add_document(
        title="Live Metrics",
        text="RELIANCE.NS last closing price is ₹1,324.90 while NIFTY 50 is 25,963.35.",
        source_name="yfinance",
        source_type="market_data",
        ticker="RELIANCE.NS",
        trust_tier=1,
        status="verified",
        published_at=now,
    )
    feed.add_document(
        title="Brokerage Coverage",
        text="Reliance Industries revenue grew 12.5% in Q3 driven by Jio subscriber additions.",
        source_name="Business Standard",
        source_type="reputable_news",
        url="https://www.business-standard.com/rel",
        ticker="RELIANCE.NS",
        trust_tier=2,
        status="verified",
        published_at=now,
    )
    feed.add_document(
        title="Unverified Whisper",
        text="Secret rumour about 50% crash tomorrow.",
        source_name="RandomSocial",
        source_type="social",
        ticker="RELIANCE.NS",
        trust_tier=3,
        status="unverified",
        published_at=now,
    )
    return feed


def test_valid_claim_passes_with_number_normalization() -> None:
    feed = _setup_feed()
    claim = Claim(
        text="RELIANCE.NS last closing price is ₹1324.9 against NIFTY 50 at 25963.35.",
        passage_id="D1:P1",
        quote="last closing price is ₹1,324.90",
        stance="neutral",
    )
    verified, dropped = verify_claims([claim], feed)
    assert len(verified) == 1
    assert len(dropped) == 0
    assert verified[0].verified is True


def test_fabricated_passage_id_dropped() -> None:
    feed = _setup_feed()
    claim = Claim(
        text="Reliance grew 12.5% in Q3.",
        passage_id="D99:P1",
        quote="revenue grew 12.5%",
        stance="bull",
    )
    verified, dropped = verify_claims([claim], feed)
    assert len(verified) == 0
    assert len(dropped) == 1
    assert dropped[0].fail_reason == "UNKNOWN_OR_UNVERIFIED_SOURCE"


def test_unverified_source_passage_dropped() -> None:
    feed = _setup_feed()
    claim = Claim(
        text="Stock may crash 50% tomorrow.",
        passage_id="D3:P1",
        quote="Secret rumour about 50% crash",
        stance="bear",
    )
    verified, dropped = verify_claims([claim], feed)
    assert len(verified) == 0
    assert dropped[0].fail_reason == "UNKNOWN_OR_UNVERIFIED_SOURCE"


def test_quote_mismatch_dropped() -> None:
    feed = _setup_feed()
    claim = Claim(
        text="Reliance revenue grew 12.5% in Q3.",
        passage_id="D2:P1",
        quote="completely fabricated quote that is nowhere in the text",
        stance="bull",
    )
    verified, dropped = verify_claims([claim], feed)
    assert len(verified) == 0
    assert dropped[0].fail_reason == "QUOTE_MISMATCH"


def test_invented_number_dropped() -> None:
    feed = _setup_feed()
    claim = Claim(
        text="Reliance revenue grew 28.4% in Q3.",
        passage_id="D2:P1",
        quote="Reliance Industries revenue grew 12.5% in Q3",
        stance="bull",
    )
    verified, dropped = verify_claims([claim], feed)
    assert len(verified) == 0
    assert dropped[0].fail_reason == "UNSUPPORTED_NUMBER"


def test_quant_requires_market_data() -> None:
    feed = _setup_feed()
    claim = Claim(
        text="Reliance revenue grew 12.5% in Q3.",
        passage_id="D2:P1",
        quote="revenue grew 12.5% in Q3",
        stance="neutral",
    )
    verified, dropped = verify_claims([claim], feed, require_market_data=True)
    assert len(verified) == 0
    assert dropped[0].fail_reason == "QUANT_REQUIRES_MARKET_DATA"


def test_citation_integrity_ratio() -> None:
    assert compute_citation_integrity(3, 4) == 0.75
    assert compute_citation_integrity(0, 0) == 1.0
