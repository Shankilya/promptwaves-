import pytest

import config
from core.guardrails import clean, is_advice_request

BANNED = ["guaranteed", "sure-shot", "assured returns", "risk-free", "definitely will", "buy now", "must buy",
          "multibagger", "target price ₹2,000"]


@pytest.mark.parametrize("phrase", BANNED)
def test_banned_phrases_rewritten(phrase):
    out, hits = clean(f"Reliance is a {phrase} idea.")
    assert hits
    low = out.lower()
    if phrase == "guaranteed":
        assert "not guaranteed" in low
    elif phrase == "risk-free":
        assert "not risk-free" in low
    else:
        assert phrase.lower() not in low


def test_clean_is_idempotent_and_keeps_disclaimer():
    once, _ = clean("Returns are guaranteed and risk-free.")
    twice, _ = clean(once)
    assert once == twice
    d, hits = clean(config.DISCLAIMER)
    assert d == config.DISCLAIMER and not hits


def test_benign_text_untouched():
    t = "Out of 100 similar situations, about 58 would see the stock beat the NIFTY 50 [D1:P1]."
    assert clean(t) == (t, [])


def test_advice_request_detection():
    assert is_advice_request("Should I buy Reliance?")
    assert is_advice_request("is it a good time to invest in TCS")
    assert not is_advice_request("What does the research say about Reliance?")
