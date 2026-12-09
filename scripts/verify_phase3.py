"""Phase 3 end-to-end pipeline verification on RELIANCE.NS."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from core.pipeline import run_analysis


def main() -> None:
    res = run_analysis(
        "RELIANCE.NS",
        refresh_live=True,
        language="en",
        log_to_disk=False,
        progress_cb=lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True),
    )
    fc = res.forecast
    assert fc is not None
    print(f"Ticker: {res.ticker} | Price: INR {res.quote.last_price:.2f} ({res.quote.timestamp_ist})")
    print(f"LLM Available: {res.llm_available}")
    if res.llm_notice:
        print(f"Notice: {res.llm_notice}")
    print(
        f"Forecast: prior={fc.prior_p*100:.2f}%, adj={fc.adjustment_pp:+.2f}pp, "
        f"final={fc.final_p*100:.2f}%, dir={fc.direction}"
    )
    print(f"Citation integrity: {res.citation_integrity*100:.1f}% ({res.verified_claim_count}/{res.total_claim_count})")
    print(f"Dropped claims: {len(res.dropped_claims)}")
    for arg in res.arguments:
        print(f"  {arg.agent}: {len(arg.points)} R1 points, {len(arg.rebuttal)} R2 rebuttals")
    print("\nTrace:")
    for step in res.trace:
        print(f"  - {step.step}: {step.duration_ms}ms [{step.status}] {step.detail}")
    print("\nSummary (EN):")
    print(res.explanation_en)


if __name__ == "__main__":
    main()
