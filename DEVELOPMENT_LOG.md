# Development Log

Build date: 2026-12-10. Environment: Python 3.13, 4 CPUs, no Docker daemon, no LLM API key, no GitHub credentials.

## Phase reports

### Phases 1–2 · Requirements, business problem, architecture
* **Built:** project structure, configuration from environment, logging, SQLAlchemy models (16 tables incl. approvals
  and schema version), SQLite default with PostgreSQL support.
* **Decisions:** pure-Python domain layer with UI/API/AI as thin layers; LLM outside the calculation path; manual
  tool-use loop to keep human approval under our control.

### Phase 3 · Synthetic data
* **Built:** seeded generator – 500 SKUs, 11 categories, 14 demand patterns, 3 warehouses, 24 suppliers, 30 months
  daily, legacy (s, Q) replenishment simulation with stochastic lead times, supplier disruption, supplier on hold,
  injected data defects. ≈ 1.17m demand rows and 30k POs in ≈ 4 s.
* **Verified:** stockout rate ≈ 4%; Easter dates correct; annual seasonality detectable in all seasonal patterns.
* **Fixed:** MOQ formula produced unrealistic values for expensive items; a garbage line in the Easter function.

### Phase 4 · Data validation
* **Built:** table contracts, type coercion, duplicates, missing values, negatives, FK integrity, business rules,
  DQ issue log, censored-demand reconstruction (past data only).

### Phase 5 · Forecasting
* **Built:** metrics, SBC profiling, 10 models, rolling-origin backtest (parallel), selection with parsimony and bias
  guard, 90-day forecasts with backtest-calibrated intervals, warehouse disaggregation, category roll-up.
* **Issues found and fixed:**
  * Pipeline 3.4× slower than expected → BLAS thread oversubscription in worker processes; pinned threads to 1.
  * Naive (forecast = 0) selected for intermittent items with WAPE 100% → added |bias| ≤ 30% guard; switched ADI/CV²
    from weekly to daily data (weekly sums hid intermittency).
  * SES slow on long series → fitted on last 365 days.
* **Result:** accuracy 66.7% vs 54.5% naive, FVA 27%.

### Phase 6 · Inventory optimisation & replenishment
* **Built:** ABC-XYZ, 9 segment policies, vectorised planner, supplier lead-time statistics from PO history,
  replenishment with supplier choice, MOQ/pack/shelf life, capacity constraint, rationale text, FIFO ageing.
* **Fixed:** infinite days-of-cover for zero-demand items; legacy safety stock column overwritten by the new one.
* **Learned:** the new policy *raises* safety stock (€1.52m → €2.65m), almost all on overseas suppliers – kept and
  documented rather than tuned away.

### Phase 7 · Scenarios, AI, business impact, API
* **Built:** scenario engine (presets + custom + service-level curve); 11 AI tools; Claude loop; deterministic
  router/fallback; grounding check; approval workflow; ROI module; FastAPI with 16 endpoints.
* **Fixed:** supplier on-time rate ≈ 47% for everyone (no grace period) → 2-day grace; ROI hid the extra holding cost
  and double-counted the safety-stock benefit → rewritten; grounding check flagged SKU digits → regex rework;
  FastAPI rejected `horizon=7` as a Literal string → int + explicit validation.

### Phase 8 · User interface
* **Built:** 10 Streamlit pages; custom theme; Plotly template following an accessible palette (status colours with
  icons, no dual axes, legends).
* **Verified in headless Chromium:** all pages render with zero exceptions; chat and approval proposal work.
* **Fixed after visual review:** legacy `pages/` auto-discovery on direct URLs (folder renamed to `views/`);
  right-censored lead-time trend; a caption contradicting its own table; measured-vs-modelled mismatch in ROI;
  date and negative-currency formatting; legend/title overlap; truncated metric cards; partial-week dips.

### Phase 9 · Testing
* **118 tests pass** (unit, integration on a temp DB, API, AI with fake client). Defects found: unbounded scenario
  assumption reporting in the AI tool, missing `fatal` flag in the upload API, numerical warnings on all-zero SES.
* PostgreSQL 16 verified with a local server.

### Phase 10 · Documentation
* README, 12 required documents plus module guide, learning guide, case study, deployment guide, 40 interview Q&As.

### Phase 11 · Docker & deployment
* Dockerfile, docker-compose (PostgreSQL + pipeline + API + UI), `.env.example`, `.gitignore`, `.dockerignore`,
  Makefile. **Not executed** – no Docker daemon. Fixed a latent build failure (COPY of an empty, untracked folder).

### Phase 12 · Final audit
See the checklist below and the final report in the conversation.

## Requirements checklist

| Requirement | Status | Evidence |
|---|---|---|
| ≥ 500 SKUs, multiple categories/suppliers/warehouses, ≥ 24 months daily | ✅ | 500 SKUs, 11 categories, 24 suppliers, 3 warehouses, 30 months |
| Seasonal, intermittent, trend, volatile, new, phase-out, stockouts, variable LT | ✅ | generator patterns; tests |
| Reproducible (seed) | ✅ | `test_generator_is_reproducible_and_seed_sensitive` |
| Stockout zero sales ≠ zero demand | ✅ | `data/preparation.py`; tests |
| Validation, DQ report | ✅ | `data/validation.py`; Data Management page |
| Naive, MA, WMA, SES, Holt-Winters, ARIMA/SARIMA, RF | ✅ | `forecasting/models.py`, `ml_model.py` |
| Model selection by data characteristics | ✅ | `selection.CANDIDATES` |
| SKU, category, warehouse level; 7/14/30/60/90 days | ✅ | Demand Forecasting page; API |
| Chronological splits, rolling origin, MAE/RMSE/WAPE/MAPE/bias/accuracy/FVA | ✅ | `backtest.py`, `metrics.py` |
| Forecasts stored; intervals | ✅ | `forecasts` table |
| ABC-XYZ matrix and policies | ✅ | `classification.py`, `policies.py` |
| EOQ, SS (demand + LT variability), ROP, adjustable service, IP | ✅ | `optimisation.py`, `planner.py` |
| Replenishment: qty, date, stockout date, supplier, cost, MOQ, pack, availability, capacity | ✅ | `replenishment.py` |
| LLM does not do inventory maths | ✅ | tools only |
| ≥ 4 scenarios side by side | ✅ | 5 presets + custom |
| AI assistant grounded, tool calling, structured outputs, error/timeout handling | ✅ | `ai/`; tests with fake client |
| Fallback without key | ✅ | tests run with LLM disabled |
| Human approval for consequential actions | ✅ | approval queue; tests |
| AI configuration page (live vs fallback) | ✅ | page 10 |
| 8 required pages (+2) | ✅ | 10 pages verified in browser |
| CSV upload, validate, download, reset demo | ✅ | Data Management page; API |
| ROI calculator, modelled vs measured | ✅ | `impact/roi.py`, page 9 |
| Tests incl. edge cases, leakage, reproducibility | ✅ | 118 tests |
| Env-based config, no hard-coded keys, no secrets committed | ✅ | `config.py`, `.gitignore`, `.env.example` |
| PostgreSQL with SQLite fallback | ✅ | verified both |
| Docker + Compose | ⚠️ | files written; not executed (no daemon) |
| Live Claude API | ⚠️ | implemented; not called (no key) – mocked tests |
| GitHub | ⚠️ | committed locally; not pushed (no credentials) |
| Migrations | ⚠️ | `create_all` + schema version; Alembic on roadmap |
| Docs (12 + README + case study + learning guide + ≥ 30 Q&A) | ✅ | `docs/` |
