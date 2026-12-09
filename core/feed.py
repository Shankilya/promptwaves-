"""In-memory document feed store with deterministic passage splitting."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Iterable

from models import Document, Flag, Passage, SourceType, Status

IST_OFFSET_HOURS = 5
IST_OFFSET_MINUTES = 30


def split_into_passages(
    doc_id: str,
    text: str,
    lines_as_passages: bool = False,
) -> list[Passage]:
    """Split document text into 1-3 sentence passages (or line-per-passage for metrics)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return [Passage(id=f"{doc_id}:P1", text="")]

    if lines_as_passages:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if not lines:
            return [Passage(id=f"{doc_id}:P1", text=cleaned)]
        return [Passage(id=f"{doc_id}:P{idx}", text=line) for idx, line in enumerate(lines, start=1)]

    # Split on sentence boundaries while keeping abbreviations reasonable
    raw_sentences = re.split(r"(?<=[.!?।])\s+|\n+", cleaned)
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    if not sentences:
        return [Passage(id=f"{doc_id}:P1", text=cleaned)]

    passages: list[Passage] = []
    chunk: list[str] = []
    for sent in sentences:
        chunk.append(sent)
        joined = " ".join(chunk)
        if len(chunk) >= 2 and (len(chunk) >= 3 or len(joined) >= 240):
            passages.append(Passage(id=f"{doc_id}:P{len(passages) + 1}", text=joined))
            chunk = []
    if chunk:
        passages.append(Passage(id=f"{doc_id}:P{len(passages) + 1}", text=" ".join(chunk)))

    return passages


class FeedStore:
    """Holds live and shock-injected documents with deterministic IDs and passage lookup."""

    def __init__(self) -> None:
        self._docs: list[Document] = []
        self._counter: int = 0
        self._passage_index: dict[str, tuple[Document, Passage]] = {}

    def clear(self) -> None:
        self._docs.clear()
        self._counter = 0
        self._passage_index.clear()

    def reset_user_docs(self) -> None:
        """Remove user-submitted / shock documents while keeping live fetched docs."""
        kept = [d for d in self._docs if d.source_type != "user_submitted" and not d.id.startswith("S")]
        self._docs = kept
        self._rebuild_index()

    def _next_id(self, prefix: str = "D") -> str:
        self._counter += 1
        return f"{prefix}{self._counter}"

    def _rebuild_index(self) -> None:
        self._passage_index.clear()
        for doc in self._docs:
            for p in doc.passages:
                self._passage_index[p.id] = (doc, p)

    def add_document(
        self,
        *,
        title: str,
        text: str,
        source_name: str,
        source_type: SourceType = "user_submitted",
        ticker: str | None = None,
        url: str | None = None,
        published_at: datetime | None = None,
        fetched_at: datetime | None = None,
        trust_tier: int = 3,
        status: Status = "unverified",
        flags: list[Flag] | None = None,
        domain: str | None = None,
        lines_as_passages: bool = False,
        doc_id: str | None = None,
    ) -> Document:
        assigned_id = doc_id or self._next_id("D")
        now = fetched_at or datetime.now(timezone.utc)
        passages = split_into_passages(assigned_id, text, lines_as_passages=lines_as_passages)
        doc = Document(
            id=assigned_id,
            ticker=ticker,
            title=title.strip(),
            source_name=source_name.strip(),
            source_type=source_type,
            url=url,
            published_at=published_at,
            fetched_at=now,
            text=text.strip(),
            trust_tier=trust_tier,
            status=status,
            flags=list(flags or []),
            passages=passages,
            domain=domain,
        )
        self._docs.append(doc)
        for p in doc.passages:
            self._passage_index[p.id] = (doc, p)
        return doc

    def add_existing_document(self, doc: Document, lines_as_passages: bool = False) -> Document:
        existing_ids = {d.id for d in self._docs}
        if not doc.id or doc.id in existing_ids:
            doc.id = self._next_id("D")
            doc.passages = []
        else:
            m = re.fullmatch(r"D(\d+)", doc.id)
            if m:
                self._counter = max(self._counter, int(m.group(1)))
        if not doc.passages:
            doc.passages = split_into_passages(doc.id, doc.text, lines_as_passages=lines_as_passages)
        self._docs.append(doc)
        for p in doc.passages:
            self._passage_index[p.id] = (doc, p)
        return doc

    def extend_documents(self, docs: Iterable[Document]) -> list[Document]:
        added: list[Document] = []
        for d in docs:
            added.append(self.add_existing_document(d))
        return added

    def list_documents(self, ticker: str | None = None, include_macro: bool = True) -> list[Document]:
        if ticker is None:
            return list(self._docs)
        return [
            d
            for d in self._docs
            if d.ticker == ticker or (include_macro and d.ticker is None)
        ]

    def get_document(self, doc_id: str) -> Document | None:
        for d in self._docs:
            if d.id == doc_id:
                return d
        return None

    def get_passage(self, passage_id: str) -> tuple[Document, Passage] | None:
        return self._passage_index.get(passage_id)

    def count_by_status(self, ticker: str | None = None) -> dict[str, int]:
        docs = self.list_documents(ticker=ticker) if ticker else self._docs
        counts = {"verified": 0, "unverified": 0, "quarantined": 0}
        for d in docs:
            counts[d.status] = counts.get(d.status, 0) + 1
        return counts
