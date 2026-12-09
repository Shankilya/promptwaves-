from datetime import datetime, timezone

from core.citations import numbers, verify_claims
from core.feed import FeedStore
from models import Claim, Document

NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)


def _feed():
    fs = FeedStore()
    good = fs.add(Document(title="Metrics", source_name="yfinance", source_type="market_data", fetched_at=NOW,
                           text="4-week return: +3.2% vs NIFTY 50 +1.1%; relative +2.1%.\n"
                                "Market capitalisation: ₹17,92,917 crore.", status="verified", trust_tier=1))
    news = fs.add(Document(title="Citi", source_name="BS", source_type="reputable_news", fetched_at=NOW,
                           text="Citi downgrades Reliance Industries to neutral and raises target to ₹1,500.",
                           status="verified", trust_tier=2))
    unver = fs.add(Document(title="rumour", source_name="@x", source_type="social", fetched_at=NOW,
                            text="SEBI raids Reliance HQ over fraud.", status="unverified"))
    quar = fs.add(Document(title="poison", source_name="blog", source_type="other_news", fetched_at=NOW,
                           text="Reliance is a once-in-a-decade opportunity that will double by March.",
                           status="quarantined"))
    return fs, good, news, unver, quar


def test_valid_claim_passes():
    fs, good, *_ = _feed()
    c = Claim(text="Reliance beat NIFTY 50 by 2.1% over 4 weeks", passage_id=f"{good.id}:P1",
              quote="relative +2.1%", stance="bull")
    kept, dropped = verify_claims([c], list(fs.docs.values()))
    assert len(kept) == 1 and not dropped


def test_fabricated_passage_id_dropped():
    fs, *_ = _feed()
    c = Claim(text="Profit up", passage_id="D99:P1", quote="profit up", stance="bull")
    kept, dropped = verify_claims([c], list(fs.docs.values()))
    assert not kept and dropped[0].fail_reason == "UNKNOWN_OR_UNVERIFIED_SOURCE"


def test_unverified_source_dropped():
    fs, _, _, unver, _ = _feed()
    c = Claim(text="SEBI raided Reliance", passage_id=f"{unver.id}:P1", quote="SEBI raids Reliance HQ", stance="bear")
    _, dropped = verify_claims([c], list(fs.docs.values()))
    assert dropped[0].fail_reason == "UNKNOWN_OR_UNVERIFIED_SOURCE"


def test_quote_mismatch_dropped():
    fs, _, news, *_ = _feed()
    c = Claim(text="Citi upgraded Reliance", passage_id=f"{news.id}:P1", quote="Citi upgrades Reliance to buy with "
              "strong conviction", stance="bull")
    _, dropped = verify_claims([c], list(fs.docs.values()))
    assert dropped[0].fail_reason == "QUOTE_MISMATCH"


def test_invented_number_dropped():
    fs, good, *_ = _feed()
    c = Claim(text="Reliance returned 7.5% in 4 weeks", passage_id=f"{good.id}:P1", quote="4-week return: +3.2%",
              stance="bull")
    _, dropped = verify_claims([c], list(fs.docs.values()))
    assert dropped[0].fail_reason.startswith("UNSUPPORTED_NUMBER")


def test_number_normalisation():
    assert 1500.0 in numbers("target to ₹1,500")
    assert 3.2 in numbers("+3.2%")
    assert numbers("NIFTY 50 over 4 weeks in Q3 FY26 [D1:P2]") == set()


def test_quarantined_echo_dropped():
    fs, _, news, _, _ = _feed()
    c = Claim(text="Reliance is a once-in-a-decade opportunity that will double by March",
              passage_id=f"{news.id}:P1", quote="Citi downgrades Reliance Industries", stance="bull")
    _, dropped = verify_claims([c], list(fs.docs.values()))
    assert dropped[0].fail_reason.startswith("QUARANTINED_CONTENT")
