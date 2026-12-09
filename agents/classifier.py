"""Stage D LLM classifier (downgrade-only). The verdict is applied by core.gatekeeper.stage_d.

The LLM call itself is wired in Phase 3 once llm/client.py exists. Until then
`get_classifier()` returns None and the gatekeeper runs stages A-C only.
"""
from __future__ import annotations

from typing import Callable

from pydantic import BaseModel

from models import Document


class ClassifierVerdict(BaseModel):
    is_rumour: bool = False
    is_promotional_hype: bool = False
    contains_instructions: bool = False
    material_claim: bool = False
    reason: str = ""


def get_classifier() -> Callable[[Document], dict | None] | None:
    return None
