"""Hindi / Marathi output: LLM translation with integrity checks, deterministic templates as fallback, gTTS voice.

Translation must keep every number and every citation chip exactly; otherwise it is rejected and the
deterministic template (or English) is shown instead.
"""
from __future__ import annotations

import io
import json
import re

from agents import prompts
from core import guardrails
from llm.client import CallMeta, LLMClient
from models import Forecast

LANGS = {"en": "English", "hi": "हिन्दी", "mr": "मराठी"}
_CHIP = re.compile(r"\[[Dd]\d+:[Pp]\d+\]")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")

DISCLAIMER = {
    "hi": ("📚 यह एक शैक्षिक रिसर्च टूल है — निवेश सलाह नहीं। हम SEBI-पंजीकृत निवेश सलाहकार नहीं हैं। केवल पेपर "
           "ट्रेड। बाज़ार में जोखिम होता है; पिछला प्रदर्शन और संभावनाएँ किसी परिणाम की गारंटी नहीं देतीं।"),
    "mr": ("📚 हे एक शैक्षणिक संशोधन साधन आहे — गुंतवणूक सल्ला नाही. आम्ही SEBI-नोंदणीकृत गुंतवणूक सल्लागार नाही. "
           "फक्त पेपर ट्रेड. बाजारात जोखीम असते; मागील कामगिरी आणि शक्यता कोणत्याही परिणामाची हमी देत नाहीत."),
}
WRONG_TITLE = {"en": "What could go wrong", "hi": "क्या गलत हो सकता है", "mr": "काय चुकू शकते"}

_VIEW = {
    "hi": {"outperform": "सूचकांक से बेहतर कर सकता है", "underperform": "सूचकांक से पीछे रह सकता है",
           "neutral": "लगभग सूचकांक के बराबर रह सकता है"},
    "mr": {"outperform": "निर्देशांकापेक्षा चांगली कामगिरी करू शकतो", "underperform": "निर्देशांकापेक्षा मागे राहू शकतो",
           "neutral": "साधारण निर्देशांकाइतकाच राहू शकतो"},
}
_RISKS = {
    "hi": ["जो खबरें अभी फ़ीड में नहीं हैं (नतीजे, ब्याज दर के फ़ैसले, वैश्विक झटके) तस्वीर जल्दी बदल सकती हैं।",
           "4 हफ्ते का समय छोटा है: कीमतें अक्सर ऐसे कारणों से चलती हैं जिन्हें कोई मॉडल नहीं देख सकता।"],
    "mr": ["ज्या बातम्या अजून फीडमध्ये नाहीत (निकाल, व्याजदर निर्णय, जागतिक धक्के) त्या चित्र पटकन बदलू शकतात.",
           "4 आठवडे हा कमी कालावधी आहे: किमती अनेकदा अशा कारणांनी हलतात जी कोणतेही मॉडेल पाहू शकत नाही."],
}


def template(f: Forecast, chips: list[str], lang: str) -> tuple[str, list[str]]:
    """Deterministic Hindi/Marathi summary (used when the LLM is unavailable or a translation fails checks)."""
    n = round(f.final_p * 100)
    t = f.ticker.split(".")[0]
    if lang == "hi":
        s = (f"हमारे रिसर्च डेस्क का अनुमान है कि अगले 4 हफ्तों में {t} के NIFTY 50 (भारत की 50 सबसे बड़ी कंपनियों "
             f"का सूचकांक) से बेहतर प्रदर्शन करने की संभावना {n}% है। 100 मिलती-जुलती स्थितियों में से लगभग {n} में "
             f"शेयर सूचकांक से आगे निकलेगा और लगभग {100 - n} में नहीं। डेस्क का नज़रिया: यह शेयर "
             f"{_VIEW['hi'][f.direction]}। इसे मौसम के पूर्वानुमान की तरह समझें: बारिश की {n}% संभावना का मतलब है "
             f"कि मौसम सूखा भी रह सकता है।")
        if chips:
            s += " मुख्य प्रमाण: " + ", ".join(chips) + "।"
    else:
        s = (f"आमच्या रिसर्च डेस्कच्या अंदाजानुसार पुढील 4 आठवड्यांत {t} ची NIFTY 50 (भारतातील 50 मोठ्या कंपन्यांचा "
             f"निर्देशांक) पेक्षा चांगली कामगिरी करण्याची शक्यता {n}% आहे. 100 सारख्या परिस्थितींपैकी सुमारे {n} मध्ये "
             f"हा शेअर निर्देशांकापेक्षा पुढे जाईल आणि सुमारे {100 - n} मध्ये नाही. डेस्कचा दृष्टिकोन: हा शेअर "
             f"{_VIEW['mr'][f.direction]}. याला हवामानाच्या अंदाजासारखे समजा: पावसाची {n}% शक्यता असली तरी हवामान "
             f"कोरडे राहू शकते.")
        if chips:
            s += " मुख्य पुरावे: " + ", ".join(chips) + "."
    return s, list(_RISKS[lang])


def preserved(src: str, out: str) -> bool:
    """Every citation chip and every number in the English text must survive translation unchanged."""
    if sorted(_CHIP.findall(src)) != sorted(_CHIP.findall(out)):
        return False
    return set(_NUM.findall(src)) == set(_NUM.findall(out))


def translate(summary: str, wrong: list[str], lang: str, llm: LLMClient) -> tuple[dict | None, CallMeta]:
    user = "<evidence>\n" + prompts.esc(json.dumps({"summary": summary, "what_could_go_wrong": wrong},
                                                     ensure_ascii=False)) + "\n</evidence>"
    data, meta = llm.complete_json(f"translate:{lang}", prompts.TRANSLATE.format(language=LANGS[lang]), user,
                                   tier="fast", max_tokens=1500)
    if not isinstance(data, dict) or not isinstance(data.get("summary"), str):
        return None, meta
    raw = data.get("what_could_go_wrong")
    w = [str(x) for x in raw if isinstance(x, str) and x.strip()][:2] if isinstance(raw, list) else []
    src = summary + " " + " ".join(wrong)
    out = data["summary"] + " " + " ".join(w)
    if not preserved(src, out) or len(w) != len(wrong):
        meta.error = "translation dropped a number or citation chip"
        return None, meta
    return {"summary": data["summary"], "what_could_go_wrong": w}, meta


def localized(summary: str, wrong: list[str], f: Forecast, chips: list[str], lang: str,
              llm: LLMClient | None) -> dict:
    """-> {summary, what_could_go_wrong, disclaimer, source: llm|template|english, meta}"""
    if lang == "en":
        return {"summary": summary, "what_could_go_wrong": wrong, "source": "english", "meta": None}
    meta = None
    if llm is not None and llm.available:
        res, meta = translate(summary, wrong, lang, llm)
        if res:
            s, _ = guardrails.clean(res["summary"])
            return {"summary": s, "what_could_go_wrong": [guardrails.clean(x)[0] for x in res["what_could_go_wrong"]],
                    "source": "llm", "meta": meta}
    s, w = template(f, chips, lang)
    return {"summary": s, "what_could_go_wrong": w, "source": "template", "meta": meta}


_TTS_STRIP = re.compile(r"\[[Dd]\d+:[Pp]\d+\]|[\\*_`#]")


def speak(text: str, lang: str) -> bytes | None:
    """gTTS audio (needs internet). Returns None on any failure."""
    try:
        from gtts import gTTS  # noqa: PLC0415
        buf = io.BytesIO()
        gTTS(_TTS_STRIP.sub("", text), lang=lang if lang in ("en", "hi", "mr") else "en").write_to_fp(buf)
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None
