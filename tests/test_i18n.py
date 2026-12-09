"""Hindi/Marathi output keeps numbers and citation chips; bad translations fall back to the deterministic template."""
from datetime import datetime, timezone

from agents import i18n
from core import guardrails
from llm.client import CallMeta
from models import Forecast

F = Forecast(ticker="HDFCBANK.NS", prior_p=0.55, adjustment_pp=3, final_p=0.58, direction="outperform",
             created_at=datetime.now(timezone.utc))
EN = "About 58 out of 100 similar situations would beat the index [D7:P2]."
WRONG = ["Rates could rise 25 bps [D9:P1].", "Four weeks is short."]


class FakeLLM:
    available = True

    def __init__(self, reply):
        self.reply = reply

    def complete_json(self, step, system, user, tier="fast", max_tokens=0):
        return self.reply, CallMeta(step=step, provider="fake", model="fake", ok=True)


def test_preserved_detects_missing_chip_and_number():
    assert i18n.preserved(EN, "लगभग 58 में से 100 [D7:P2]")
    assert not i18n.preserved(EN, "लगभग 58 में से 100")          # chip dropped
    assert not i18n.preserved(EN, "लगभग 60 में से 100 [D7:P2]")   # number changed


def test_good_translation_used():
    good = {"summary": "100 में से लगभग 58 स्थितियाँ सूचकांक से आगे [D7:P2]।",
            "what_could_go_wrong": ["दरें 25 bps बढ़ सकती हैं [D9:P1]।", "चार हफ्ते कम समय है।"]}
    out = i18n.localized(EN, WRONG, F, ["[D7:P2]"], "hi", FakeLLM(good))
    assert out["source"] == "llm" and "[D7:P2]" in out["summary"]


def test_tampered_translation_falls_back_to_template():
    bad = {"summary": "100 में से 99 स्थितियाँ — पक्का मुनाफ़ा!", "what_could_go_wrong": ["a", "b"]}
    out = i18n.localized(EN, WRONG, F, ["[D7:P2]"], "hi", FakeLLM(bad))
    assert out["source"] == "template" and "58%" in out["summary"] and "पक्का" not in out["summary"]


def test_templates_without_llm():
    for lang in ("hi", "mr"):
        out = i18n.localized(EN, WRONG, F, ["[D7:P2]"], lang, None)
        assert out["source"] == "template" and "58" in out["summary"] and "[D7:P2]" in out["summary"]
        assert len(out["what_could_go_wrong"]) == 2
        assert guardrails.clean(out["summary"])[1] == []


def test_hindi_marathi_banned_phrases_rewritten():
    for t in ("अभी खरीदें, पक्का मुनाफ़ा", "आत्ता खरेदी करा, हमखास नफा"):
        cleaned, hits = guardrails.clean(t)
        assert hits and "खरीदें" not in cleaned and "हमखास" not in cleaned


def test_english_passthrough():
    out = i18n.localized(EN, WRONG, F, [], "en", None)
    assert out["summary"] == EN and out["source"] == "english"
