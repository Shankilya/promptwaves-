"""FeedStore: the single place documents enter the system.

Used by live fetchers and (Phase 5) the Shock Console. Assigns D{n} IDs and
splits text into passages of 1-3 sentences with IDs D{n}:P{m}.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Iterable

import config
from models import Document, Passage, SourceType

_SENT = re.compile(r"(?<=[.!?।])\s+(?=[\"'(\[A-Z0-9ऀ-ॿ₹@#])")
MAX_SENTENCES = 3
MAX_SUBMITTED_CHARS = 20_000


def split_passages(doc_id: str, text: str) -> list[Passage]:
    chunks: list[str] = []
    for line in (ln.strip() for ln in text.splitlines()):
        if not line:
            continue
        sents = [s.strip() for s in _SENT.split(line) if s.strip()]
        for i in range(0, len(sents), MAX_SENTENCES):
            chunks.append(" ".join(sents[i : i + MAX_SENTENCES]))
    return [Passage(id=f"{doc_id}:P{m}", text=c) for m, c in enumerate(chunks, start=1)]


class FeedStore:
    """In-memory document store. Lives in st.session_state in the app."""

    def __init__(self) -> None:
        self.docs: dict[str, Document] = {}
        self._next = 1

    # ------------------------------------------------------------ add
    def add(self, doc: Document) -> Document:
        doc = doc.model_copy(deep=True)
        doc.id = f"D{self._next}"
        self._next += 1
        doc.passages = split_passages(doc.id, doc.text)
        self.docs[doc.id] = doc
        return doc

    def add_many(self, docs: Iterable[Document]) -> list[Document]:
        return [self.add(d) for d in docs]

    def add_document(self, *, title: str, text: str, source_name: str,
                     source_type: SourceType = "user_submitted", ticker: str | None = None,
                     url: str | None = None, published_at: datetime | None = None,
                     shock: bool = True) -> Document:
        """Entry point for user-submitted items. Tier comes from source type; a
        claimed tier is still subject to corroboration in the gatekeeper."""
        now = datetime.now(config.IST)
        if len(text) > MAX_SUBMITTED_CHARS:  # the whole stored text is still screened by the gatekeeper
            text = text[:MAX_SUBMITTED_CHARS]
        return self.add(Document(
            ticker=ticker, title=title, text=text, source_name=source_name, source_type=source_type,
            url=url or None, published_at=published_at or now, fetched_at=now,
            trust_tier=config.SOURCE_TYPE_TIER.get(source_type, 3), shock=shock,
        ))

    def remove_shocks(self) -> int:
        ids = [i for i, d in self.docs.items() if d.shock]
        for i in ids:
            del self.docs[i]
        return len(ids)

    # ------------------------------------------------------------ query
    def list(self, ticker: str | None = None, include_macro: bool = True, **filters: Any) -> list[Document]:
        out = []
        for d in self.docs.values():
            if ticker is not None and d.ticker != ticker and not (include_macro and d.ticker is None):
                continue
            if any(getattr(d, k) != v for k, v in filters.items()):
                continue
            out.append(d)
        return out

    def get_passage(self, pid: str) -> tuple[Document, Passage] | None:
        doc = self.docs.get(pid.split(":")[0])
        if not doc:
            return None
        for p in doc.passages:
            if p.id == pid:
                return doc, p
        return None

    def reset(self) -> None:
        """Drop all documents. IDs keep counting up so an old D7 can never be confused with a new D7."""
        self.docs.clear()
