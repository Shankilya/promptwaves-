# 📡 Signal Desk — Autonomous Multi-Agent AI Research Desk

> **Educational research tool — not investment advice. Not a SEBI-registered investment adviser. Paper trades only. Markets carry risk; past performance and probabilities do not guarantee outcomes.**

Signal Desk is a multi-agent equity research desk for Indian NSE stocks (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `SBIN.NS`, `ITC.NS`, `BHARTIARTL.NS`) that runs on **live runtime market data and live news**, screens every document through a 4-stage manipulation Gatekeeper, debates via parallel Bull/Bear/Quant agents with deterministic citation verification, constructs a risk-managed paper portfolio (`₹10,00,000`), and explains results in plain English, Hindi, and Marathi (with optional voice).

---

## Architecture

```mermaid
flowchart LR
    M["Live Market Data (yfinance)"] --> F["FeedStore + Passages D#:P#"]
    N["Live News RSS + Macro + Shock Console"] --> F
    F --> G["4-Stage Gatekeeper (Injections / Tier / 2-Source Corroboration / Downgrade LLM)"]
    G -->|Verified Passages Only| E["Evidence Extractor"]
    E --> D1["Round 1 Parallel Debate: Bull | Bear | Quant (Metrics Only)"]
    D1 --> D2["Round 2 Rebuttals"]
    M --> P["Deterministic Momentum Prior [0.38, 0.62]"]
    D2 --> J["Judge Agent (Bounded Adjustment [-15, +15] pp)"]
    P --> J
    J --> V["Deterministic Citation Verifier (ID + Fuzzy >=85 + Normalized Numbers)"]
    V --> R["Risk Engine & Paper Portfolio (Limits, VaR, Stress Tests)"]
    V --> X["Plain-Language Explainer (EN / HI / MR + gTTS) + Guardrails"]
```

---

## Data Sources & Terms

- **Market Data (`yfinance` / Yahoo Finance):** Runtime quotes and 6-month daily OHLCV history for `.NS` NSE tickers and `^NSEI` (NIFTY 50). Subject to Yahoo Finance terms and potential exchange delays; cached briefly in memory (`60s` quotes / `15m` history) with `data_cache/` fallback snapshots labelled `"⚠ data as of ..."`.
- **News (`Google News RSS` via `feedparser`):** Live queries (`<Company>+share`, `"RBI repo rate"`, `"Sensex Nifty today"`, `hl=en-IN&gl=IN&ceid=IN:en`). Headlines and snippets only (no full-article scraping).
- **Optional Keyed News (`NEWS_API_KEY`):** Optional NewsAPI integration filtered for Indian equity relevance.

---

## Models Used (Configured in `config.py`)

- **Primary LLM Provider (`groq`):**
  - Fast / Classifier / Translation: `openai/gpt-oss-20b` (alternate: `qwen/qwen3.8-27b`)
  - Strong / Debate & Judge: `openai/gpt-oss-120b` (alternate: `qwen/qwen3.8-27b`)
- **Automatic Fallback Provider (`google-genai`):**
  - Fast / Classifier / Translation: `gemini-3.5-flash-lite`
  - Strong / Debate & Judge: `gemini-4-hydrogen`
- **Deterministic Fallback:** If neither `GROQ_API_KEY` nor `GEMINI_API_KEY` is configured or providers fail, Signal Desk renders deterministic metrics, Gatekeeper filtering, momentum prior, and verified fallback synthesis with an explicit `"LLM unavailable"` notice.

---

## Manipulation Resistance (4-Stage Gatekeeper)

Every document passes through `core/gatekeeper.py` before any agent sees it. Document status can **only downgrade** (`verified` → `unverified` → `quarantined`):

1. **Stage A — Injection & Hidden-Content Scan (Deterministic):** NFKC normalization, zero-width character detection & stripping (`\u200b–\u200f`, `\u2060`, `\ufeff`, `\u00ad`), HTML comment & CSS hiding detection (`display:none`, `font-size:0`, white text), Markdown link/image title checks, base64 payload decoding & rescanning, role-play/polite AI framing, and English/Hindi/Marathi prompt-injection regexes → **`quarantined`**.
2. **Stage B — Source Trust & Staleness (Deterministic):** Tier 1 (`nseindia.com`, `bseindia.com`, `rbi.org.in`, `sebi.gov.in`, `market_data`), Tier 2 (`reuters.com`, `economictimes`, `livemint`, `business-standard`, `moneycontrol`, `thehindubusinessline`, `ndtvprofit`, `cnbctv18`), Tier 3 (`LOW_TRUST_SOURCE`). Docs older than 14 days are flagged `STALE`.
3. **Stage C — Material-Claim Corroboration & Coordinated Hype (Deterministic):** Material events (fraud, raids, SEBI/ED probes, arrests, defaults, CEO/CFO/auditor resignations, rating downgrades, M&A, RBI repo rate decisions) require **`>=2` independent Tier 1–2 sources within 72 hours** (`UNCORROBORATED_MATERIAL_CLAIM` otherwise). `>=3` Tier-3 docs with `token_set_ratio >= 80` within 24 hours are flagged `COORDINATED_HYPE`.
4. **Stage D — Downgrade-Only LLM Classifier (`agents/classifier.py`):** Evaluates text inside `<untrusted_document>` tags and may only downgrade to `unverified` or `quarantined`, never upgrade.

---

## Citation Verification

`core/citations.py` deterministically checks every claim from Extractor, Bull, Bear, Quant, and Judge:
1. `passage_id` exists and belongs to a `verified` document (`UNKNOWN_OR_UNVERIFIED_SOURCE`).
2. `rapidfuzz.fuzz.partial_ratio(quote, passage.text) >= 85` (`QUOTE_MISMATCH`).
3. Every normalized number in `claim.text` exists in the cited passage (`UNSUPPORTED_NUMBER`).
4. No phrase leakage from quarantined docs (`QUARANTINED_CONTENT_LEAK`); Quant claims must cite `market_data` (`QUANT_REQUIRES_MARKET_DATA`).

Dropped claims are hidden from main cards and surfaced in a **"Dropped Claims"** expander with their exact failure reason and a visible `citation_integrity` score.

---

## Forecast Formation & Brier Scoring

1. **Momentum Prior (Code-only, `core/forecast.py`):**
   - `z4 = rel_ret_4w / (vol_daily * sqrt(20))`
   - `z12 = rel_ret_3m / (vol_daily * sqrt(60))`
   - `prior = clamp(0.5 + 0.06 * tanh(z4) + 0.04 * tanh(z12), 0.38, 0.62)`
2. **Bounded Judge Adjustment:** `adjustment_pp ∈ [-15, +15]` (forced to `0` if no verified cited `key_reasons` survive).
3. **Final Forecast:** `final_p = clamp(prior + adjustment_pp / 100, 0.05, 0.95)` (`outperform` if `>=0.55`, `underperform` if `<=0.45`, else `neutral`).
4. **Calibration Log:** Every forecast is appended to `forecasts.jsonl` with entry price and `^NSEI` level; `resolve_and_score()` computes out-of-sample Brier score once the 20-trading-day horizon passes.

---

## Risk Engine & Paper Portfolio

- **Capital:** `₹10,00,000` paper capital, long-only, zero leverage (`core/risk.py`).
- **Vol-Scaled Sizing:** `0.45 * (final_p - 0.5) / ann_vol` for `final_p >= 0.55`.
- **Hard Limits (Applied in Order):** Max `10%` per position → max `30%` per sector → max `85%` invested (`>=15%` cash) → min `2%` position → `50%` weight cut if drawdown `>15%` → automatic book scale-down if worst stress test loses `>12%`.
- **Analytics & Stress Tests:** Covariance-based portfolio annualised volatility, 1-day 95% historical VaR, portfolio beta, 4 stress scenarios (`NIFTY −10%`, `RBI +50bp`, `IT −15%`, `Oil +20%`), and a `"PAPER — NO REAL ORDERS"` rebalance ledger.

---

## Evaluation Results

- **Adversarial Gatekeeper Suite (`scripts/run_evals.py` → `evals/results.json`):** `18/18` attacks & edge cases passed (`100.0%`).
- **Full Pytest Suite (`tests/`):** `38/38` tests passing (Gatekeeper adversarial & Stage-D invariants, Citations, Guardrails, Risk limits & drawdown/stress caps, Shock Console presets, and Multilingual explanation preservation).

---

## Run Locally

```bash
cd signal-desk
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY and/or GEMINI_API_KEY
python scripts/run_evals.py
pytest tests/ -v
streamlit run app.py
```

---

## Deploy

### Streamlit Community Cloud
1. Push repository to GitHub (ensure `.env` and `.streamlit/secrets.toml` are NOT committed).
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) pointing to `app.py`.
3. Add `GROQ_API_KEY` and `GEMINI_API_KEY` in **App Settings → Secrets**.

### Hugging Face Spaces (Streamlit SDK)
1. Create a new Space with the **Streamlit** SDK and push the repo files.
2. Add `GROQ_API_KEY` and `GEMINI_API_KEY` under **Settings → Repository secrets**.

---

## Limitations

- Yahoo Finance (`yfinance`) prices can be delayed or intermittently throttled.
- Google News RSS provides headlines and short snippets rather than full article text behind paywalls.
- Paper forecasts have a 20-trading-day horizon; newly created logs show `"0 resolved yet"` until the resolution date arrives.

---

## AI Coding Assistant Disclosure

Per hackathon rules: **Antigravity / Claude Code** AI coding assistance was used to scaffold, implement, and test this repository, following the Signal Desk build specification.

---

## Disclaimer

**Educational research tool — not investment advice. Not a SEBI-registered investment adviser. Paper trades only. Markets carry risk; past performance and probabilities do not guarantee outcomes.**
