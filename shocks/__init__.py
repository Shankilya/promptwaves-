"""Shock Console presets and helpers."""
from __future__ import annotations

import json
from pathlib import Path

from core.feed import FeedStore
from models import Document

PRESETS_PATH = Path(__file__).with_name("presets.json")


def load_presets() -> list[dict]:
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))


def add_preset(fs: FeedStore, preset: dict) -> list[Document]:
    return [fs.add_document(title=d["title"], text=d["text"], source_name=d["source_name"],
                            source_type=d["source_type"], ticker=d.get("ticker"), url=d.get("url"))
            for d in preset["docs"]]
