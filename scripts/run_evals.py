"""Run the adversarial gatekeeper suite and write evals/results.json (rendered in the Trust & Evals tab).

Usage: python scripts/run_evals.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from evals.runner import run_all  # noqa: E402


def main() -> int:
    res = run_all()
    res["generated_at"] = datetime.now(config.IST).isoformat(timespec="seconds")
    out = ROOT / "evals" / "results.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Gatekeeper suite: {res['passed']}/{res['total']} passed | attacks blocked "
          f"{res['attacks_blocked']}/{res['attacks_total']} | benign controls passed "
          f"{res['controls_passed']}/{res['controls_total']}")
    for c in res["cases"]:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  [{c['category']:12s}] {c['name']}")
        for f in c["failures"]:
            print(f"        {f}")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0 if res["passed"] == res["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
