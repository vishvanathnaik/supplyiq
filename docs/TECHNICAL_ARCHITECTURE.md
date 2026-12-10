# Technical Architecture

## Layers

```mermaid
flowchart TB
    subgraph Presentation
      UI[Streamlit app<br/>app/streamlit_app.py + app/views/*]
      API[FastAPI<br/>api/main.py]
    end
    subgraph Services
      AN[services/analytics.py<br/>PlanningContext, KPIs, scorecards]
      PL[services/pipeline.py<br/>end-to-end run + CLI]
      AI[ai/*<br/>tools, router, assistant, llm, approvals]
    end
    subgraph Domain["Domain logic (pure functions, unit-tested)"]
      D[data/*<br/>generator, validation, preparation]
      FC[forecasting/*<br/>metrics, profiling, models, backtest, selection]
      INV[inventory/*<br/>classification, optimisation, policies, planner, replenishment]
      SC[scenarios/engine.py]
      ROI[impact/roi.py]
    end
    subgraph Persistence
      DB[(SQLAlchemy 2<br/>SQLite or PostgreSQL)]
    end
    UI --> AN & AI
    API --> AN & AI
    AN --> INV & SC & ROI
    AI --> AN
    PL --> D & FC & INV
    D & PL & AN & AI --> DB
```

**Design rule:** every number shown to a user is produced by a function in the *Domain* layer that has a unit test.
The UI, API and AI layers only orchestrate and present.

## Pipeline run (`python -m supplyiq.services.pipeline`)

| Step | Module | Output table(s) |
|---|---|---|
| 1. Generate raw data (seeded) | `data/generator.py` | `data/raw/*.csv` |
| 2. Validate & clean, log issues | `data/validation.py` | operational tables, `data_quality_issues` |
| 3. Build demand signal (uncensor stockouts) | `data/preparation.py` | in memory |
| 4. Profile each SKU (SBC class, trend, seasonality) | `forecasting/characteristics.py` | `model_selection` |
| 5. Rolling-origin backtest of candidate models (parallel) | `forecasting/backtest.py`, `ml_model.py` | `backtest_results` |
| 6. Select model per SKU, forecast 90 days + intervals, split to warehouses | `forecasting/selection.py`, `pipeline.py` | `forecasts` |
| 7. ABC-XYZ, safety stock, ROP, EOQ, risk | `inventory/*` | `inventory_policy` |
| 8. Replenishment with constraints | `inventory/replenishment.py` | `replenishment_recommendations` |
| 9. Record run status | `services/pipeline.py` | `pipeline_runs` |

Each run has a `run_id`; analytical tables are keyed by it, so history is kept and the UI always reads the latest
successful run. A failed run is marked `FAILED` with the exception text and never shown.

Runtime (4 CPUs): full run ≈ 220 s (forecasting 166 s with SARIMA and Random Forest), `--fast` ≈ 60 s.
Local models are backtested in a `ProcessPoolExecutor`; BLAS threads are pinned to 1 per process
(`supplyiq/__init__.py`), which made the pipeline 3.4× faster by avoiding thread oversubscription.

## Data model

Operational tables (replaced on each ingest): `warehouses`, `suppliers`, `products`, `supplier_products`,
`demand_history`, `inventory`, `purchase_orders`.
Analytical tables (appended per run): `pipeline_runs`, `forecasts`, `backtest_results`, `model_selection`,
`inventory_policy`, `replenishment_recommendations`, `data_quality_issues`.
Workflow: `approval_requests` (AI or planner proposals awaiting a human decision).
Schema version is stored in `schema_version`. See [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

*Migrations:* the schema is created with `metadata.create_all` and versioned; for a production deployment Alembic
would be added (see roadmap) – a deliberate simplification for a single-run demo database.

## Configuration

All settings come from environment variables (optionally `.env`, never committed) via a frozen dataclass in
`supplyiq/config.py`: database URL, seed, SKU count, history window, holding rate, ordering cost, backtest folds,
LLM provider/model/timeout. No secret has a default value; the key is only checked for *presence*.

## API (FastAPI, OpenAPI docs at `/docs`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Version, DB backend, latest run, AI mode |
| GET | `/kpis` | Executive KPIs |
| GET | `/skus`, `/skus/{sku_id}` | SKU overview / detail (404 if unknown) |
| GET | `/forecast/{sku_id}?warehouse_id=&horizon=` | Forecast with intervals; horizon ∈ {7,14,30,60,90} else 422 |
| GET | `/backtest/summary` | Accuracy, leaderboard |
| GET | `/inventory/policy` | Policy per location (filterable) |
| GET | `/replenishment` | Recommendations (filterable) |
| GET | `/suppliers` | Supplier scorecard |
| POST | `/scenarios/run` | What-if; inputs bounded by Pydantic |
| POST | `/assistant/ask` | AI assistant |
| GET | `/assistant/status` | Live vs fallback |
| GET | `/approvals`, POST `/approvals/{id}/decision` | Human-in-the-loop queue (404/409/422 handled) |
| GET | `/data-quality` | Latest DQ issues |
| POST | `/data/validate/{table}` | Validate an uploaded CSV (50 MB limit); does not write |

## Security & robustness

* Secrets only from environment; `.env` git-ignored; keys never logged or rendered.
* Input validation: Pydantic bounds on API inputs, SKU/warehouse regex and whitelist in AI tools, upload size limit,
  CSV schema validation, parameterised SQL (`text()` with bind parameters).
* The LLM cannot write: the only "write" tool creates a `PENDING` approval request; a named human must approve and
  approval creates a `Draft` PO, never a released order.
* Errors in tools are returned as data (`{"error": ...}`), so a bad call never crashes the chat.
* Logging via `supplyiq.logging_config` (level from `LOG_LEVEL`).

## Why these technology choices

| Choice | Reason |
|---|---|
| statsmodels + own Croston/TSB | Standard, explainable time-series methods; Croston variants are short and easier to verify by hand |
| scikit-learn Random Forest (global) | One model across all SKUs learns shared patterns without per-SKU overfitting; no extra dependency like XGBoost |
| SQLAlchemy | Same code on SQLite (zero setup) and PostgreSQL (production) |
| Streamlit | Fast to build an analyst-grade UI in Python; Plotly for interactive charts |
| FastAPI | Typed, validated endpoints for integration with an ERP/BI tool |
| Manual tool-use loop (not an agent framework) | Full control over what runs, which is needed for human-approval gating |
