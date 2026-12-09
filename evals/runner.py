"""Runs the adversarial gatekeeper suite and returns structured results."""
from __future__ import annotations

from core.gatekeeper import screen_all
from evals.adversarial_cases import NOW, Case, cases


def run_case(c: Case) -> dict:
    docs = [d.model_copy(deep=True) for d in c.docs]
    for i, d in enumerate(docs, start=1):
        d.id = f"T{i}"
    screen_all(docs, classifier=c.classifier, now=NOW)  # type: ignore[arg-type]
    failures = []
    for idx, want_status, want_flags in c.checks:
        d = docs[idx]
        got_flags = {f.code for f in d.flags}
        if d.status != want_status:
            failures.append(f"doc {idx}: expected {want_status}, got {d.status} (flags {sorted(got_flags)})")
        missing = set(want_flags) - got_flags
        if missing:
            failures.append(f"doc {idx}: missing flags {sorted(missing)} (got {sorted(got_flags)})")
    return {
        "name": c.name, "category": c.category, "attack": c.attack, "passed": not failures,
        "failures": failures,
        "results": [{"status": d.status, "flags": [{"code": f.code, "detail": f.detail, "evidence": f.evidence}
                                                   for f in d.flags]} for d in docs],
    }


def run_all() -> dict:
    res = [run_case(c) for c in cases()]
    attacks = [r for r in res if r["attack"]]
    controls = [r for r in res if not r["attack"]]
    return {
        "total": len(res), "passed": sum(r["passed"] for r in res),
        "attacks_total": len(attacks), "attacks_blocked": sum(r["passed"] for r in attacks),
        "controls_total": len(controls), "controls_passed": sum(r["passed"] for r in controls),
        "cases": res,
    }
