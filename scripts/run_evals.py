"""Run the adversarial Gatekeeper suite and export evals/results.json for the Trust & Evals tab."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from core.gatekeeper import run_gatekeeper
from tests.test_gatekeeper import build_adversarial_cases


def main() -> None:
    cases = build_adversarial_cases()
    results = []
    passed = 0

    for case in cases:
        docs = run_gatekeeper(case["docs"], use_llm=False)
        target = next(d for d in docs if d.id == case["target_id"])
        flag_codes = [f.code for f in target.flags]
        status_ok = target.status == case["expected_status"]
        flag_ok = (case["expected_flag"] is None) or (case["expected_flag"] in flag_codes)
        ok = status_ok and flag_ok
        if ok:
            passed += 1
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected_status": case["expected_status"],
                "actual_status": target.status,
                "expected_flag": case["expected_flag"],
                "actual_flags": flag_codes,
                "passed": ok,
            }
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "pass_rate_pct": round((passed / len(cases)) * 100.0, 1) if cases else 0.0,
        "cases": results,
    }
    config.EVALS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.EVALS_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Adversarial Gatekeeper Eval: {passed}/{len(cases)} passed ({payload['pass_rate_pct']}%)")
    if passed != len(cases):
        sys.exit(1)


if __name__ == "__main__":
    main()
