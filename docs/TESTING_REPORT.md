# Testing Report

Run: `PYTHONPATH=. python -m pytest -q` → **118 passed** in ≈ 25 s (Python 3.13, 4 CPUs).

Integration tests run the real pipeline on a 40-SKU dataset in a **temporary SQLite database**
(`tests/conftest.py` sets `DATABASE_URL`, `RAW_DATA_DIR` and `SUPPLYIQ_DISABLE_LLM=1` before import), so the
working database is never touched and no API key is needed.

## Coverage by area

| File | Tests | What is checked |
|---|---|---|
| `test_inventory_math.py` | 21 | z-scores; EOQ textbook value and cost-minimum property; safety stock demand-only, lead-time-only, combined = root-sum-of-squares (**no double counting**); monotonic in service level and review period; negative inputs rejected; vectorised = scalar; ROP; inventory position incl. **negative IP**; stockout probability limits incl. σ = 0; loss function and fill rate; MOQ / pack rounding table; shelf-life cap |
| `test_metrics_backtest.py` | 16 | MAE/RMSE/WAPE/bias/accuracy; bias sign; WAPE and MAPE undefined for zero/intermittent actuals; FVA; pooled-from-sums equals direct metric; rolling-origin splits chronological and contiguous; short history; **leakage test** (tampering with a test window does not change its forecast); SBC classes; smooth vs intermittent profiling; **new product** and **zero demand**; trend detection; candidate sets by class; parsimony rule; bias guard; no-demand selection |
| `test_models_data.py` | 31 | Every model returns finite non-negative forecasts; all-zero history; MA level; Croston rate on intermittent data; seasonal naive; outlier capping; annual seasonal index; ABC thresholds and zero value; XYZ; generator **reproducibility** and seed sensitivity; realism properties (stockouts, captured orders, **variable lead times**, PO statuses); validation of injected defects (duplicates, missing, negatives, orphans, impossible dates); fatal missing columns; type coercion; invalid PO status; **stockout zero sales ≠ zero demand**; captured orders take precedence; reconstruction uses only past data |
| `test_integration.py` | 13 | Pipeline writes every analytical table (into the temp DB); every SKU has a model and 90-day forecast with ordered intervals; warehouse forecasts add up to network; backtest origins before as-of; policy invariants incl. IP identity; recommendations respect MOQ, pack size and **supplier on hold**; projection helpers; urgent vs normal supplier choice; **warehouse capacity** constraint; scenarios move in the right direction; service-level curve monotonic; planner deterministic; ROI lines labelled and memo line excluded from totals; analytics views |
| `test_ai.py` | 23 | Router maps all seven reference questions; entity extraction; tool schemas valid; argument validation (unknown tool, missing arg, SKU injection string, bad warehouse, extra args); all read tools run; scenario inputs bounded; grounding check flags invented numbers and ignores ids/dates; **proposal creates no PO; approval requires a name; approval creates a Draft PO; no double decision; rejection creates nothing**; fallback without key; LLM outage → fallback with warning; LLM answer grounding; Claude loop with fake client; API error mapping; refusal; provider status |
| `test_api.py` | 14 | All GET endpoints 200; SKU and forecast; 404 unknown SKU; 422 invalid horizon, out-of-range scenario, short approver name; 404 unknown approval; scenario and assistant POST; CSV upload validation (fatal on missing columns, bad table rejected) |

## Edge cases explicitly covered

| Edge case | Test(s) |
|---|---|
| Zero demand | `test_models_handle_all_zero_history`, `test_profile_new_product_and_zero_demand`, `test_eoq_zero_demand_and_invalid_inputs`, `test_selection_with_no_demand_defaults_safely` |
| Missing data | `test_validation_fixes_injected_issues`, `test_validation_coerces_bad_types_and_rejects_orphans` |
| Negative inventory | `test_reorder_point_and_inventory_position`, validation of injected negative stock |
| Stockouts / censored demand | `test_stockout_zero_sales_are_not_treated_as_zero_demand`, `test_captured_orders_take_precedence` |
| Variable lead times | `test_safety_stock_lead_time_only`, `test_generator_realism_properties` |
| New products | `test_profile_new_product_and_zero_demand` |
| Intermittent demand | `test_croston_forecasts_demand_rate_for_intermittent`, `test_wape_and_mape_undefined_cases` |
| Volatile demand | `test_selection_excludes_heavily_biased_model`, scenarios with volatility ×1.3 |
| Supplier delays / on hold | `test_choose_supplier_prefers_fast_when_urgent`, `test_recommendations_respect_moq_pack_and_supplier_status` |
| Data leakage | `test_backtest_has_no_leakage`, `test_demand_reconstruction_uses_only_past_data`, `test_backtest_origins_are_before_as_of` |
| Reproducibility | `test_generator_is_reproducible_and_seed_sensitive`, `test_planner_is_deterministic` |

## Defects found by testing and fixed

| Defect | Found by | Fix |
|---|---|---|
| AI scenario tool reported a 100,000% demand change as the applied assumption (internally clamped) | `test_scenario_tool_inputs_are_bounded` | Report the applied (clamped) values and add a note |
| Upload endpoint response lacked a `fatal` flag | `test_upload_validation` | Added |
| SES on an all-zero series raised numerical warnings | `test_models_handle_all_zero_history` | Short-circuit for constant series |

## Defects found by manual / browser verification and fixed

* Opening a page URL directly activated Streamlit's legacy `pages/` auto-discovery and broke the navigation → folder
  renamed to `app/views/`.
* Supplier lead-time trend showed an artificial drop in recent months (right-censoring: only fast orders had arrived)
  → recent 90 days of order months hidden, with an explanation.
* A caption claimed Asian suppliers carried more stockout risk while the table showed the opposite → caption is now
  computed from the data.
* ROI compared a *measured* legacy loss with a *modelled* SupplyIQ loss → both sides now use the same model; the
  measured figure is shown as a calibration check (model = 93% of measured).
* Timestamps displayed with `00:00:00`, negative euros shown as `€-358k`, chart legends overlapping titles,
  truncated metric cards → fixed.

## Other verification

* Full 500-SKU pipeline (SARIMA + Random Forest) run end-to-end in ≈ 220 s.
* PostgreSQL 16: pipeline (60 SKUs) + API `/health` and `/kpis` against a real local server.
* All 10 Streamlit pages rendered in headless Chromium with zero exceptions; chat flow and approval proposal driven
  through the browser.

## Not tested

* Live Claude API call (no key available) – loop tested with a fake client.
* `docker compose up` (no Docker daemon available).
* Load / concurrency; UI unit tests (Streamlit pages verified by browser automation instead).
