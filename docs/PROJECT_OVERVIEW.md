# Project Overview

**SupplyIQ** is an end-to-end planning application: synthetic ERP-like data → validation → demand forecasting with
backtesting → ABC-XYZ segmentation → inventory policy → replenishment recommendations → scenarios → AI assistant →
business case. It was built as a portfolio project for supply-chain analyst / planning roles.

## Goals

1. Answer real planning questions with **transparent, testable** methods a planner can explain to a manager.
2. Show the full analyst workflow – data quality, statistics, optimisation, visualisation, communication.
3. Use AI responsibly: the model explains, the code calculates, a human approves.
4. Be honest about uncertainty, synthetic data and modelled benefits.

## Scope delivered

| Component | Status | Notes |
|---|---|---|
| Synthetic data generator (seeded) | ✅ | 500 SKUs, 3 warehouses, 24 suppliers, 30 months daily, 1.17m demand rows, 30k POs |
| Data validation & quality report | ✅ | 7 tables, FK checks, injected defects, censored-demand reconstruction |
| Forecasting (10 models + selection) | ✅ | Rolling-origin backtest, FVA, intervals, 7–90-day horizons |
| Category & warehouse forecasts | ✅ | Bottom-up category; top-down warehouse split (compared with direct) |
| ABC-XYZ & differentiated policies | ✅ | 9 cells, each with service level, review period, lot rule |
| Inventory optimisation | ✅ | EOQ, SS, ROP, order-up-to, fill rate, stockout probability, excess, ageing |
| Replenishment | ✅ | MOQ, pack, supplier on-hold, shelf life, warehouse capacity, expedite logic |
| Supplier analytics | ✅ | Empirical lead times, on-time rate, risk score |
| Scenarios | ✅ | 9 levers, 4 presets + 99% service, service-level curve |
| AI assistant | ✅ | Claude tool use (11 tools), grounding check, fallback, human approval |
| Business impact / ROI | ✅ | Measured vs modelled vs assumption labels, editable assumptions |
| FastAPI | ✅ | 16 endpoints, input validation |
| Streamlit UI | ✅ | 10 pages, verified rendering in a headless browser |
| Tests | ✅ | 118 passing |
| PostgreSQL | ✅ | Verified against a local PostgreSQL 16 server |
| Docker Compose | ⚠️ written, not executed | No Docker daemon in the build environment |
| Live Claude API | ⚠️ implemented, mocked in tests | No API key in the build environment – loop tested with a fake client |

## Key results (synthetic data)

* Forecast accuracy 66.7% vs 54.5% naive (FVA 27%), bias −2.7%.
* Smooth items: WAPE 0.27 vs 0.38; erratic 0.45 vs 0.65; intermittent ≈ 1.05 for every method.
* 143 locations above 50% stockout risk, 104 orders to expedite.
* Recommended safety stock €2.65m vs €1.52m legacy – increase concentrated on overseas suppliers.
* Modelled net benefit €558k/yr after a 60% realisation haircut and running costs; +€1.63m working capital.

## How to read this repository

Start with the [README](../README.md), then the [Module guide](MODULE_GUIDE.md) for what each part does and how
to explain it, then the two methodology documents. [INTERVIEW_PREPARATION.md](INTERVIEW_PREPARATION.md) has 40
questions with answers grounded in this implementation.
