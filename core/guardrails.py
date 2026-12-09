"""Guardrails: banned-phrase filter, price-target removal, advice reframing, disclaimers."""
from __future__ import annotations

import re

import config

# (pattern, replacement). Applied to every piece of LLM text before display.
BANNED: list[tuple[str, str]] = [
    (r"(?<!not )(?<!no )(?<!never )(?<!cannot )\bguarantee[sd]?\b", "not guaranteed"),
    (r"\bsure[- ]?shot\b", "uncertain"),
    (r"\bassured returns?\b", "uncertain returns"),
    (r"(?<!not )\brisk[- ]free\b", "not risk-free"),
    (r"\bdefinitely will\b", "may"),
    (r"\bwill definitely\b", "may"),
    (r"\bcertain(ly)? to (rise|gain|fall|outperform|underperform)\b", r"could \2"),
    (r"\b(buy|sell) (it |this |the stock )?now\b", "consider the evidence"),
    (r"\bmust (buy|sell|own|exit)\b", "may want to research"),
    (r"\b(strong )?(buy|sell) (signal|call|recommendation)\b", "research view"),
    (r"\bmulti-?baggers?\b", "high-volatility stock"),
    (r"\bcan'?t lose\b", "can lose"),
    (r"\bno[- ]brainer\b", "a judgement call"),
    (r"\bto the moon\b", "higher"),
    # Hindi / Marathi
    (r"गारंटीड|पक्का मुनाफ़ा|पक्का मुनाफा|पक्का फायदा", "कोई गारंटी नहीं"),
    (r"(अभी|ज़रूर|जरूर) (खरीदें|बेचें)", "सबूतों पर विचार करें"),
    (r"(आत्ता|नक्की) (खरेदी|विक्री) करा", "पुराव्यांचा विचार करा"),
    (r"हमखास नफा", "कोणतीही हमी नाही"),
]
_BANNED = [(re.compile(p, re.IGNORECASE), r) for p, r in BANNED]
_TARGET = re.compile(r"\b(target|price target|tp)\s*(price\s*)?(of\s*|to\s*|at\s*|:\s*)?(₹|rs\.?|inr)\s*[\d,]+(\.\d+)?",
                     re.IGNORECASE)
_ADVICE_Q = re.compile(r"\b(should|shall|can|do) i (buy|sell|invest|hold|exit|purchase)\b|\bis it (a )?good (time )?to "
                       r"(buy|sell|invest)\b|\b(buy|sell) or (hold|not)\b", re.IGNORECASE)

WHAT_COULD_GO_WRONG_TITLE = "What could go wrong"
ADVICE_REFRAME = ("This tool can't tell you whether to buy or sell. It shows what the verified evidence says and how "
                  "uncertain it is. Before any decision, consider your own goals, time horizon and how much loss you "
                  "can afford, and speak to a SEBI-registered investment adviser.")


def clean(text: str) -> tuple[str, list[str]]:
    """Return (filtered text, list of rewrites applied)."""
    if not text:
        return text, []
    hits: list[str] = []
    out = _TARGET.sub(lambda m: (hits.append(m.group()) or "a price target (not shown: this tool gives no price targets)"), text)
    for rx, rep in _BANNED:
        def _sub(m: re.Match, rep: str = rep) -> str:
            hits.append(m.group())
            return m.expand(rep)
        out = rx.sub(_sub, out)
    return out, hits


def is_advice_request(q: str) -> bool:
    return bool(_ADVICE_Q.search(q or ""))


def disclaimer() -> str:
    return config.DISCLAIMER
