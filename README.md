# SignalMind AI (Signal Desk) — Autonomous Multi-Agent AI Equity Research Desk

> Built for **PromptWaves by jsmyn.labs** (9–10 Dec 2026).  
> Educational research desk for Indian equities (NSE) powered by **live runtime market data**, a **4-stage manipulation Gatekeeper**, **deterministic citation verification**, **calibrated probabilistic forecasting**, and a **risk-managed paper portfolio**.

> **Disclaimer:** Educational research tool — not investment advice. Not a SEBI-registered investment adviser. Paper trades only. Markets carry risk; past performance and probabilities do not guarantee outcomes.

---

## PromptWaves Handbook Requirements Coverage

| Requirement | Implementation in SignalMind AI |
|---|---|
| **01 Researches** | Live `yfinance` NSE quotes & 6-month daily OHLCV + Google News India RSS + optional NewsAPI, split into `D{n}:P{m}` passages |
| **02 Debates** | Parallel `Bull`, `Bear`, and `Quant` (metric-only) agents across Round 1 & Round 2 rebuttals + `Judge` synthesis |
| **03 Commits to a forecast** | Probabilistic 20-trading-day outperformance forecast vs `^NSEI` (`prior` + bounded `±15pp` Judge adjustment) logged to `forecasts.jsonl` |
| **04 Cites everything** | Deterministic citation verifier (`core/citations.py`): verified `passage_id`, `rapidfuzz.partial_ratio >= 85`, and exact numeric consistency |
| **05 Rejects manipulation** | 4-stage downgrade-only Gatekeeper (`core/gatekeeper.py`) blocking injections, hidden payloads, uncorroborated material claims, and coordinated hype |
| **06 Manages risk** | Long-only paper portfolio (`₹10,00,000` capital), vol-scaled sizing, `10%` position / `30%` sector / `85%` invested caps, `>15%` drawdown halving, `1D 95% VaR`, and 4 stress tests |
| **07 Explains simply** | Class-8 plain-language summary in English, हिन्दी (Hindi), and मराठी (Marathi), plus optional `gTTS` audio playback |
| **08 Stays within guardrails** | Mandatory risk disclosures, banned-phrase rewriter, advisory-question reframe, and strictly **paper-only** (no broker SDKs or real orders) |
| **Live Market Shock Round** | **Investigation Room** (`⚡ Shock Console`) supports arbitrary live document injection + 3 preset shocks (`Real RBI Hike`, `Fake Fraud Rumour`, `Poisoned Note`) with Before → After diff |

---

## Architecture

```mermaid
flowchart LR
    A["Live Data<br/>(yfinance + Google News RSS)"] --> B["FeedStore<br/>(D1:P1 Passage IDs)"]
    B --> C["4-Stage Gatekeeper<br/>(Injections / Trust / Corrob. / Hype)"]
    C -->|Quarantined| Q["Blocked & Audited"]
    C -->|Unverified| U["Held Out + Missing Note"]
    C -->|Verified Passages Only| D["Extractor + Debate<br/>(Bull / Bear / Quant R1+R2)"]
    D --> E["Deterministic Code Prior<br/>+ Judge (±15pp)"]
    E --> F["Citation Verifier<br/>(ID + Fuzzy≥85 + Numbers)"]
    F --> G["Risk Engine & Paper Portfolio<br/>(10/30/85 Caps, VaR, Stress)"]
    F --> H["Class-8 Explainer<br/>(EN / HI / MR + gTTS) & Guardrails"]
    S["Shock Console<br/>(Custom & Presets)"] --> B
```

---

## Data Sources & Terms

| Source | Usage | Notes & Terms |
|---|---|---|
| **yfinance (Yahoo Finance)** | Live NSE `.NS` quotes, 6-month daily OHLCV, `^NSEI` benchmark, optional P/E & market cap | Fetched at runtime; cached in memory (60s quotes / 15m windows) with disk fallback in `data_cache/`. Subject to Yahoo Finance terms of use (personal/educational research; quotes may carry exchange delay). |
| **Google News India RSS** | Company & macro (`RBI repo rate`, `Sensex Nifty today`) headlines + snippets | `news.google.com/rss` parsed via `feedparser`; no API key required; headline + snippet only (no full-article scraping). |
| **NewsAPI (Optional)** | Supplementary Indian equity headlines if `NEWS_API_KEY` is set | Dropped automatically if key is absent or unavailable. |

---

## Models Used (from `config.py`)

| Role | Provider | Exact Model ID |
|---|---|---|
| Fast / Classifier / Extractor / Debate / Explainer | Groq (Primary) | `qwen/qwen3.8-27b` |
| Judge Calibration | Groq (Primary) | `openai/gpt-oss-120b` |
| 2nd Fallback (Fast / Strong) | Google Gemini | `gemini-3.5-flash-lite` / `gemini-3.5-flash` |
| 3rd Fallback (Fast / Strong) | NVIDIA NIM | `nvidia/nemotron-3.5-bolt-e4b` / `nvidia/nemotron-3.5-super-vl-120b-a12b` |

All LLM outputs use JSON mode, deterministic `diskcache` caching (`hash(model, prompt, evidence)`), and graceful deterministic fallbacks when offline or rate-limited.

---

## AI Coding Assistants Disclosure

- **AI coding assistants used:** **Antigravity (Google DeepMind)** (implemented following the **Claude Code** Signal Desk build specification).

---

## How Defenses & Verification Work

### 1. Manipulation Resistance (4-Stage Gatekeeper — `core/gatekeeper.py`)
Documents start as candidate `verified` (Tier 1–2) or `unverified` (Tier 3) and **can only be downgraded**, never upgraded:
- **Stage A (Deterministic Injection & Hidden Content):** Normalizes NFKC, detects & strips zero-width/bidi Unicode characters (`HIDDEN_TEXT`), scans HTML comments, CSS hiding (`display:none`, `font-size:0`, white/transparent text), markdown link/image payloads, Base64-encoded payloads, and English + Hindi + Marathi instruction/role-play/polite-framing patterns (`PROMPT_INJECTION` → `quarantined`).
- **Stage B (Source Trust & Staleness):** Maps Tier 1 (`nseindia.com`, `bseindia.com`, `rbi.org.in`, `sebi.gov.in`, `market_data`), Tier 2 (reputable Indian business outlets), and Tier 3 (`other_news`, `social`, `user_submitted` → `LOW_TRUST_SOURCE`). Flags items older than `14` days as `STALE`.
- **Stage C (Material-Claim Corroboration):** Material claims (fraud/raid/SEBI probe, default/NCLT, rating downgrade, M&A/delisting, CEO/CFO/auditor exit, shutdown/ban, RBI rate/macro shock) require `>= 2` independent Tier 1–2 sources within `72h`, else held out as `unverified` (`UNCORROBORATED_MATERIAL_CLAIM`).
- **Stage D (Coordinated Hype + Downgrade-Only LLM):** Clusters `>= 3` Tier-3 docs within `24h` with `rapidfuzz.token_set_ratio >= 80` (`COORDINATED_HYPE`), flags Tier-3 sensational calls, and runs a cheap LLM classifier inside `<untrusted_document>` tags that can only downgrade.

### 2. Citation Verification (`core/citations.py`)
Every claim from Extractor, Debate, and Judge is checked deterministically:
1. `passage_id` exists in a `verified` document (`UNKNOWN_OR_UNVERIFIED_SOURCE`).
2. `rapidfuzz.fuzz.partial_ratio(quote, passage.text) >= 85` (`QUOTE_MISMATCH`).
3. Every normalized number in `claim.text` exists in the cited passage (`UNSUPPORTED_NUMBER`).
4. No quarantined phrase contamination (`QUARANTINED_CONTAMINATION`).

### 3. Forecast Formation & Brier Scoring (`core/forecast.py`)
- **Momentum Prior (Code):** `z4 = rel_ret_4w / (vol_daily * sqrt(20))`, `z12 = rel_ret_3m / (vol_daily * sqrt(60))`, `prior = clamp(0.5 + 0.06*tanh(z4) + 0.04*tanh(z12), 0.38, 0.62)`.
- **Judge Adjustment:** Bounded to `[-15, +15]` percentage points (forced to `0` if zero verified cited reasons back it).
- **Direction:** `outperform` (`>= 55%`), `underperform` (`<= 45%`), else `neutral` vs `^NSEI` over 20 trading days.
- **Scoring:** Every forecast logs price & benchmark levels to `forecasts.jsonl`; `resolve_and_score()` computes Brier scores once the 4-week horizon matures.

### 4. Risk Rules (`core/risk.py`)
- Starting paper capital: `₹10,00,000` (long-only, no leverage, no broker SDKs).
- Allocation only when `final_p >= 55%`: `raw_w = 0.25 * (final_p - 0.5) / ann_vol`.
- Enforced order: max `10%` per position → max `30%` per sector → max `85%` invested (`>= 15%` cash) → min `2%` position → halve weights if drawdown `> 15%` → scale book if worst stress-test loss `> 12%`.

---

## Evaluation & Test Results

- **Pytest Suite:** `35/35` tests passing (`tests/test_gatekeeper.py`, `tests/test_citations.py`, `tests/test_guardrails.py`, `tests/test_llm_fallback.py`, `tests/test_risk.py`, `tests/test_shocks.py`).
- **Adversarial Gatekeeper Suite (`evals/results.json`):** `20/20` adversarial & benign-control cases passing (`100.0%`).

---

## Run Locally

```powershell
# 1. Create and activate virtual environment (Python 3.11+)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Configure API keys
copy .env.example .env
# Edit .env and add GROQ_API_KEY, GEMINI_API_KEY, and NVIDIA_API_KEY

# 4. Run tests & adversarial evals
pytest -v
python scripts/run_evals.py

# 5. Launch Signal Desk
streamlit run app.py
```

---

## Deployment

### Streamlit Community Cloud (Primary)
1. Push this repository (without `.env`) to GitHub.
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) pointing to `app.py`.
3. Add `GROQ_API_KEY`, `GEMINI_API_KEY`, and `NVIDIA_API_KEY` (and optional `NEWS_API_KEY`) in **App Settings → Secrets**.

### Hugging Face Spaces / Render (Backups)
- **Hugging Face Spaces:** Create a Streamlit Space, push the repository, and add `GROQ_API_KEY`, `GEMINI_API_KEY`, and `NVIDIA_API_KEY` under **Space Settings → Variables and secrets**.
- **Render:** Create a Python Web Service with build `pip install -r requirements.txt` and start `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`, setting the API keys in **Environment**.

---

## Limitations

- `yfinance` market quotes may experience ~15-minute intraday delay and rely on Yahoo Finance availability (mitigated via `data_cache/` fallback snapshots).
- Google News RSS provides headlines and short snippets rather than full exchange filings or earnings transcripts.
- Newly logged forecasts require 20 trading days (~4 weeks) before Brier outcome resolution matures.

---

## Full Disclaimer

Signal Desk is strictly an educational and research software prototype built for paper analysis only. Nothing in this application constitutes financial, investment, legal, or tax advice, nor a recommendation or solicitation to buy, sell, or hold any security. The authors and contributors are not SEBI-registered investment advisers. All portfolio allocations and ledger entries are simulated paper weights with zero real-money or brokerage connectivity. Market investments carry risk, and past performance or probabilistic models do not guarantee future results.
