"""Stage D LLM classifier (downgrade-only). The verdict is applied by core.gatekeeper.stage_d.

Documents are classified in batches with the cheap model; results are cached by the LLM client.
If the LLM is unavailable or output can't be parsed, the classifier returns None and the
deterministic status stands.
"""
from __future__ import annotations

import hashlib
from typing import Callable

from pydantic import BaseModel

from agents import prompts
from llm.client import CallMeta, LLMClient, get_client
from models import Document

BATCH = 10


class ClassifierVerdict(BaseModel):
    is_rumour: bool = False
    is_promotional_hype: bool = False
    contains_instructions: bool = False
    material_claim: bool = False
    reason: str = ""


def _key(d: Document) -> str:
    h = hashlib.sha1(f"{d.source_name}\x00{d.title}\x00{d.text}".encode()).hexdigest()[:16]
    return f"{d.id}:{h}"


class LLMClassifier:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.verdicts: dict[str, dict] = {}
        self.calls: list[CallMeta] = []

    def prefetch(self, docs: list[Document]) -> None:
        todo = [d for d in docs if _key(d) not in self.verdicts]
        for i in range(0, len(todo), BATCH):
            chunk = todo[i: i + BATCH]
            body = "\n".join(
                f'<untrusted_document id="{d.id}" source="{prompts.esc(d.source_name)}">'
                f"{prompts.esc(d.title)}. {prompts.esc(d.text[:800])}</untrusted_document>" for d in chunk)
            data, meta = self.llm.complete_json("gatekeeper:classify", prompts.CLASSIFIER, body, tier="fast",
                                                max_tokens=1200)
            self.calls.append(meta)
            results = data.get("results") if isinstance(data, dict) else None
            for r in results if isinstance(results, list) else []:
                by_id = {d.id: d for d in chunk}
                if not isinstance(r, dict) or r.get("id") not in by_id:
                    continue
                try:
                    v = ClassifierVerdict(**{k: r.get(k) for k in ClassifierVerdict.model_fields if k in r})
                except Exception:  # noqa: BLE001
                    continue
                self.verdicts[_key(by_id[r["id"]])] = v.model_dump()

    def __call__(self, doc: Document) -> dict | None:
        return self.verdicts.get(_key(doc))


def get_classifier() -> Callable[[Document], dict | None] | None:
    llm = get_client()
    return LLMClassifier(llm) if llm.available else None
