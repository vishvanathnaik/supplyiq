# SupplyIQ – AI-Powered Demand Forecasting & Inventory Optimisation

> A portfolio project that answers the five questions every supply-chain planner faces each week –
> **what will we sell, where will we run out, how much stock should we hold, what should we order and when,
> and how do we cut cost without hurting service?** – with transparent statistics, testable inventory maths
> and an AI assistant that explains the numbers but never invents them.

![Executive overview](docs/screenshots/01_executive_overview.png)

**All data is synthetic.** The fictional distributor *NordBuild Distribution* (500 SKUs, 3 EU warehouses,
24 suppliers, 30 months of daily history) is generated from a fixed seed. Every figure in the app and in this
README is the output of the code on that dataset – it demonstrates the method, it is not evidence of results at
a real company.

---

## The business problem in one paragraph

NordBuild plans with a common legacy rule: *safety stock = N days of average sales, re-order when stock falls
below it*. That rule ignores forecast error, ignores supplier lead-time variability and treats every SKU the same.
The simulated history shows the consequence: **€1.56m of margin on recorded-but-unfilled orders in 12 months**,
concentrated on long-lead-time Asian suppliers, while some C items carry stock nobody needs.
SupplyIQ replaces the rule with SKU-level forecasting, ABC-XYZ-differentiated service levels, and safety stock
that accounts for both demand and lead-time uncertainty. → [BUSINESS_PROBLEM.md](docs/BUSINESS_PROBLEM.md)

## What it does (verified on the full 500-SKU run)

| Area | What you get | Result on the synthetic data |
|---|---|---|
| **Data quality** | Validation of 7 tables: types, duplicates, missing values, negatives, FK integrity, business rules; stockout-censored demand reconstructed | 13 data-quality findings logged (fixed, rejected or flagged); 25,822 censored stockout days reconstructed |
| **Forecasting** | 10 models (Naive → SARIMA, Croston/TSB, global Random Forest), chosen **per SKU** by demand pattern + rolling-origin backtest; 80/95% intervals; 7–90-day horizons; SKU, category, warehouse level | Accuracy (1−WAPE) **66.7% vs 54.5%** for the naive baseline → **27% forecast value added**, bias −2.7% |
| **Segmentation** | ABC (value) × XYZ (variability) matrix with a different policy per cell | AX 302, BX 336, CY 166, CZ 87 … locations |
| **Inventory policy** | EOQ, safety stock (demand + lead-time variability), reorder point, order-up-to, fill rate, stockout probability, excess, ageing | 143 of 1,332 locations >50% stockout risk; €55k excess |
| **Replenishment** | What / how much / when / from whom, with MOQ, pack size, supplier on-hold, shelf life and warehouse capacity | 498 order lines (€4.13m), 104 to expedite |
| **Suppliers** | On-time rate, empirical lead time & variability, transparent risk score | 4 high-risk suppliers; Q4-2025 congestion episode visible |
| **Scenarios** | Demand, volatility, lead time, LT variability, service level, cost, holding & ordering cost, inventory | Supplier disruption: +33% working capital, at-risk locations 143 → 336 |
| **AI assistant** | Claude tool calling over 11 analytical tools; grounding check; deterministic fallback with no key; PO proposals need named human approval | All 7 reference questions answered in fallback mode |
| **Business case** | ROI with every line labelled *measured / modelled / assumption* | Net €558k/yr modelled; honest about **+€1.63m working capital** |

## Screenshots

| | |
|---|---|
| ![Forecasting](docs/screenshots/02_demand_forecasting.png) **Demand Forecasting** – selected model vs naive baseline, intervals, reconstructed stockout demand | ![Inventory](docs/screenshots/03_inventory_intelligence.png) **Inventory Intelligence** – ABC-XYZ matrix and differentiated policies |
| ![Replenishment](docs/screenshots/04_replenishment_planning.png) **Replenishment** – order list, projected stock, approval queue | ![Suppliers](docs/screenshots/05_supplier_analytics.png) **Supplier Analytics** – risk score, reliability vs lead time |
| ![Scenarios](docs/screenshots/06_scenario_planning.png) **Scenario Planning** – side-by-side what-ifs | ![Assistant](docs/screenshots/07_ai_assistant.png) **AI Planning Assistant** – tool calls shown under every answer |
| ![Impact](docs/screenshots/08_business_impact.png) **Business Impact & ROI** | ![Data](docs/screenshots/09_data_management.png) **Data Management** – upload, validate, download, reset |

## Architecture

```mermaid
flowchart LR
    subgraph Data
      G[Synthetic generator<br/>seed 42] --> R[(Raw CSVs)]
      U[CSV upload] --> V
      R --> V[Validation &<br/>cleaning]
      V --> DB[(SQLite / PostgreSQL<br/>SQLAlchemy)]
    end
    subgraph Analytics["Planning pipeline (pure Python, tested)"]
      DB --> P[Demand signal<br/>censored-demand reconstruction]
      P --> C[Demand profiling<br/>SBC, trend, seasonality]
      C --> F[Model zoo + rolling-origin<br/>backtest + selection]
      F --> I[ABC-XYZ, safety stock,<br/>ROP, EOQ, risk]
      I --> RP[Replenishment<br/>& constraints]
      RP --> DB
    end
    subgraph Serving
      DB --> A[Analytics services]
      A --> API[FastAPI]
      A --> UI[Streamlit UI<br/>10 pages]
      A --> T[AI tools]
      T --> LLM{Claude API<br/>tool use}
      T --> FB[Deterministic<br/>fallback]
      LLM -. proposes .-> AP[Human approval<br/>queue]
      FB -. proposes .-> AP
      AP -->|named planner approves| DB
    end
```

The language model sits **outside** the calculation path: it chooses which tool to call and phrases the answer.
All numbers come from tested Python; a grounding check flags any figure in an answer that does not appear in a
tool result. → [TECHNICAL_ARCHITECTURE.md](docs/TECHNICAL_ARCHITECTURE.md), [AI_ARCHITECTURE.md](docs/AI_ARCHITECTURE.md)

## Tech stack

Python 3.12+ · pandas · NumPy · SciPy · scikit-learn · statsmodels · SQLAlchemy 2 (SQLite default, PostgreSQL
verified) · FastAPI · Streamlit + Plotly · Anthropic Claude API (optional OpenAI-compatible provider) · pytest ·
Docker Compose.

## Quick start (local, ~5 minutes)

```bash
git clone <your-fork-url> supplyiq && cd supplyiq
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                    # optional – defaults work

# 1. generate data + run forecasting/optimisation (fast mode ~1 min; drop --fast for the full ~4 min run)
PYTHONPATH=. python -m supplyiq.services.pipeline --fast

# 2. start the UI           → http://localhost:8501
PYTHONPATH=. streamlit run app/streamlit_app.py

# 3. (optional) start the API → http://localhost:8000/docs
PYTHONPATH=. uvicorn api.main:app --port 8000

# 4. run the tests (118 tests, ~25 s)
PYTHONPATH=. python -m pytest -q
```

On Windows PowerShell use `$env:PYTHONPATH="."` instead of the `PYTHONPATH=.` prefix. `make data-fast`, `make app`,
`make api`, `make test` do the same on macOS/Linux.

### Enabling the live Claude assistant (optional)

The app is fully functional without a key (deterministic fallback). To use Claude on your own machine, sign in with
`ant auth login` (Anthropic Console account) or set `ANTHROPIC_API_KEY` in `.env`, then restart. The
**AI Configuration** page shows which mode is active. Keys are read from the environment only and are never logged
or displayed.

### Docker

```bash
docker compose up --build     # PostgreSQL + one-off pipeline + API (:8000) + UI (:8501)
```

See [DEPLOYMENT.md](docs/DEPLOYMENT.md). *Status: the compose file was written and the PostgreSQL code path was
verified against a real PostgreSQL 16 server, but `docker compose up` itself could not be executed in the build
environment (no Docker daemon). Treat the first Docker run as untested.*

## 5-minute demo script

1. **Executive Overview** – 143 locations above 50% stockout risk, forecast accuracy 66.7% vs 54.5% naive.
2. **Demand Forecasting** → pick a seasonal SKU (e.g. a *Heating & Climate* item): see why Holt-Winters or SARIMA
   won, the naive baseline it beat, and purple dots where stockout demand was reconstructed.
3. **Inventory Intelligence** → *Safety stock* tab: move the service-level and lead-time sliders and watch the
   formula recompute; the ABC-XYZ matrix shows why AX and CZ items get different treatment.
4. **Replenishment Planning** → choose a *Critical* line, read the rationale, **Submit for approval**, then approve
   it with your name – a *Draft* PO is created; nothing happens without the approval.
5. **Scenario Planning** → compare *Supplier disruption* with *Baseline*.
6. **AI Planning Assistant** → click any suggested question and open the tool-call panel to see the data behind it.
7. **Business Impact** → read why the recommendation *increases* working capital and what that buys.

## Methodology (short)

* **Demand signal** – sales are censored on stockout days; recorded order intent is used where captured, otherwise
  a trailing-average estimate (past data only). → [FORECASTING_METHODOLOGY.md](docs/FORECASTING_METHODOLOGY.md)
* **Model selection** – Syntetos-Boylan classification (ADI 1.32, CV² 0.49) decides the candidate set; the winner is
  the lowest pooled WAPE over 3 × 28-day rolling-origin folds, with a 2% parsimony rule and a ±30% bias guard.
* **Safety stock** – `SS = z · √((L+R)·σ_d² + d²·σ_L²)`, σ_d from backtest RMSE (not raw demand variability),
  σ_L from 12 months of actual PO receipts. → [INVENTORY_OPTIMISATION_METHODOLOGY.md](docs/INVENTORY_OPTIMISATION_METHODOLOGY.md)
* **Policies** – (R, s, Q) by ABC-XYZ cell, e.g. AX 98% continuous review, CZ 85% monthly review.

## Honest findings and limitations

* **The recommended policy holds more stock, not less** (+€1.63m working capital, +€358k/yr holding cost) because
  the legacy rule under-protected long-lead-time suppliers. The value comes from fewer stockouts; whether that is
  worth it depends on real margins and customer behaviour.
* **Intermittent and lumpy items remain hard**: daily WAPE ≈ 1.05 even for Croston/TSB. For these, the stock policy
  (minimum cover, review period) matters more than the point forecast.
* The ROI is **modelled on synthetic data** – the stockout model is calibrated to the simulated history (93% of the
  recorded loss), but real benefits need a pilot with a control group.
* Single-echelon, no transfers between warehouses, no supplier price breaks, no promotions planning input.
  → [FUTURE_ROADMAP.md](docs/FUTURE_ROADMAP.md)

## Repository layout

```
supplyiq/            Python package (all business logic)
  data/              generator, validation, demand-signal preparation
  forecasting/       metrics, profiling, models, ML model, backtest, selection, pipeline
  inventory/         ABC-XYZ, optimisation formulas, policies, planner, replenishment
  scenarios/  impact/  services/  ai/  db/
api/main.py          FastAPI app
app/                 Streamlit UI (streamlit_app.py + views/)
tests/               118 pytest tests (unit + integration on a temporary DB)
docs/                methodology, architecture, testing, interview prep …
```

## Documentation

[Project overview](docs/PROJECT_OVERVIEW.md) · [Business problem](docs/BUSINESS_PROBLEM.md) ·
[Architecture](docs/TECHNICAL_ARCHITECTURE.md) · [Data dictionary](docs/DATA_DICTIONARY.md) ·
[Forecasting](docs/FORECASTING_METHODOLOGY.md) · [Inventory optimisation](docs/INVENTORY_OPTIMISATION_METHODOLOGY.md) ·
[AI architecture](docs/AI_ARCHITECTURE.md) · [Testing report](docs/TESTING_REPORT.md) ·
[Business impact](docs/BUSINESS_IMPACT.md) · [Interview preparation](docs/INTERVIEW_PREPARATION.md) ·
[Module guide](docs/MODULE_GUIDE.md) · [Learning guide](docs/LEARNING_GUIDE.md) ·
[Portfolio case study](docs/PORTFOLIO_CASE_STUDY.md) · [Deployment](docs/DEPLOYMENT.md) ·
[Future roadmap](docs/FUTURE_ROADMAP.md) · [Development log](DEVELOPMENT_LOG.md)

## Licence

MIT – see [LICENSE](LICENSE). Supplier and product names are fictional; any resemblance to real companies is
coincidental.
