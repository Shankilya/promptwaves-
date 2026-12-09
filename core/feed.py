"""In-memory FeedStore managing Documents, passage splitting, and IDs."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Iterable

from config import IST, STALE_DOC_DAYS
from models import Document, Flag, Passage, SourceType, Status


def split_into_passages(
    doc_id: str,
    text: str,
    explicit_lines: bool = False,
    max_sentences: int = 3,
    max_chars: int = 480,
) -> list[Passage]:
    """Split document text into 1-3 sentence passages with deterministic IDs D{n}:P{m}."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if explicit_lines:
        raw_chunks = [line.strip() for line in cleaned.splitlines() if line.strip()]
        return [
            Passage(id=f"{doc_id}:P{idx}", text=chunk)
            for idx, chunk in enumerate(raw_chunks, start=1)
        ]

    # Split into sentences while keeping abbreviations/decimals mostly intact.
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\u0900-\u097F])", para)
        for part in parts:
            s = part.strip()
            if s:
                sentences.append(s)

    if not sentences:
        return [Passage(id=f"{doc_id}:P1", text=cleaned)]

    passages: list[Passage] = []
    buf: list[str] = []
    buf_len = 0
    for sent in sentences:
        if buf and (len(buf) >= max_sentences or buf_len + len(sent) + 1 > max_chars):
            passages.append(
                Passage(id=f"{doc_id}:P{len(passages) + 1}", text=" ".join(buf))
            )
            buf = [sent]
            buf_len = len(sent)
        else:
            buf.append(sent)
            buf_len += len(sent) + (1 if buf_len else 0)

    if buf:
        passages.append(
            Passage(id=f"{doc_id}:P{len(passages) + 1}", text=" ".join(buf))
        )

    return passages


def infer_default_tier(source_type: SourceType) -> int:
    """Default trust tier (1 best .. 3 worst) for a given source type."""
    if source_type in ("exchange_filing", "regulator", "market_data"):
        return 1
    if source_type == "reputable_news":
        return 2
    return 3


class FeedStore:
    """Session-scoped document feed supporting add, list, lookup, and reset."""

    def __init__(self) -> None:
        self._docs: list[Document] = []
        self._counter: int = 0
        self._passage_index: dict[str, tuple[Document, Passage]] = {}

    def reset(self) -> None:
        """Clear all documents and reset the ID sequence."""
        self._docs.clear()
        self._counter = 0
        self._passage_index.clear()

    def clear_ticker(self, ticker: str, include_macro: bool = False) -> None:
        """Remove existing documents for a ticker before refreshing live feed."""
        self._docs = [
            d
            for d in self._docs
            if not (d.ticker == ticker or (include_macro and d.ticker is None))
        ]
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._passage_index.clear()
        for doc in self._docs:
            for p in doc.passages:
                self._passage_index[p.id] = (doc, p)

    def next_doc_id(self) -> str:
        self._counter += 1
        return f"D{self._counter}"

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
        trust_tier: int | None = None,
        status: Status = "unverified",
        flags: list[Flag] | None = None,
        explicit_line_passages: bool = False,
    ) -> Document:
        """Create, passage-split, and store a new Document."""
        doc_id = self.next_doc_id()
        now = fetched_at or datetime.now(IST)
        tier = trust_tier if trust_tier is not None else infer_default_tier(source_type)
        passages = split_into_passages(
            doc_id, text, explicit_lines=explicit_line_passages
        )
        doc_flags = list(flags) if flags else []

        if published_at is not None:
            pub_aware = (
                published_at.replace(tzinfo=IST)
                if published_at.tzinfo is None
                else published_at.astimezone(IST)
            )
            age_days = (now.astimezone(IST) - pub_aware).total_seconds() / 86400.0
            if age_days > STALE_DOC_DAYS and not any(
                f.code == "STALE" for f in doc_flags
            ):
                doc_flags.append(
                    Flag(
                        code="STALE",
                        detail=f"Published {int(age_days)} days ago (>{STALE_DOC_DAYS}d limit).",
                        evidence=pub_aware.strftime("%Y-%m-%d"),
                    )
                )

        doc = Document(
            id=doc_id,
            ticker=ticker,
            title=title.strip() or "(Untitled)",
            source_name=source_name.strip() or "Unknown",
            source_type=source_type,
            url=url,
            published_at=published_at,
            fetched_at=now,
            text=text,
            trust_tier=tier,
            status=status,
            flags=doc_flags,
            passages=passages,
        )
        self._docs.append(doc)
        for p in doc.passages:
            self._passage_index[p.id] = (doc, p)
        return doc

    def add_many(self, docs_kwargs: Iterable[dict]) -> list[Document]:
        """Add multiple documents from keyword dicts."""
        return [self.add_document(**kw) for kw in docs_kwargs]

    def list_documents(
        self,
        ticker: str | None = None,
        include_macro: bool = True,
        status: Status | None = None,
    ) -> list[Document]:
        """List documents filtered by ticker (optionally including macro) and status."""
        results: list[Document] = []
        for d in self._docs:
            if ticker is not None:
                if d.ticker != ticker and not (include_macro and d.ticker is None):
                    continue
            if status is not None and d.status != status:
                continue
            results.append(d)
        return results

    def get_document(self, doc_id: str) -> Document | None:
        for d in self._docs:
            if d.id == doc_id:
                return d
        return None

    def get_passage(self, passage_id: str) -> tuple[Document, Passage] | None:
        return self._passage_index.get(passage_id)


_FALLBACK_STORE = FeedStore()


def get_feed_store() -> FeedStore:
    """Return the FeedStore bound to Streamlit session_state, or a process fallback."""
    import sys

    if "streamlit" in sys.modules:
        try:
            import streamlit as st

            if st.runtime.exists():
                if "feed_store" not in st.session_state:
                    st.session_state["feed_store"] = FeedStore()
                return st.session_state["feed_store"]
        except Exception:
            pass
    return _FALLBACK_STORE
