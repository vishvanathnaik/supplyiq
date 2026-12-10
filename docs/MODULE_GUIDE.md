# Module Guide

For each module: **what** it does, **why** it exists, **the business problem** it addresses, **how** it works,
**assumptions**, and **how to explain it to a recruiter** in one or two sentences.

---

### `data/generator.py` – synthetic company
* **What:** creates products, suppliers, warehouses, 30 months of daily demand, inventory and 30k purchase orders.
* **Why:** realistic, joined-up supply-chain data isn't publicly available.
* **Problem:** need stockouts, lead-time variability, seasonality and data defects to test the methods properly.
* **How:** negative-binomial demand around 14 pattern types, promotions, price inflation, a day-by-day simulation of the
  legacy reorder rule with stochastic lead times, a supplier disruption, then injected data defects. Seeded.
* **Assumptions:** see [DATA_DICTIONARY.md](DATA_DICTIONARY.md#synthetic-data-assumptions).
* **Recruiter version:** "I simulated a distributor so I knew the ground truth and could check whether my methods find
  the patterns and problems I planted."

### `data/validation.py` – data quality gate
* **What:** validates each table against a contract and logs every issue.
* **Why / problem:** planning on dirty data creates wrong orders; planners must trust the inputs.
* **How:** required columns, types, duplicates, missing values, negatives, FK integrity, business rules → fix, reject
  or flag with severity.
* **Assumptions:** later duplicate wins; missing sales imputed from order intake or series median.
* **Recruiter version:** "Before any model runs, the data passes a quality gate – like incoming-goods inspection."

### `data/preparation.py` – demand signal
* **What:** turns sales into demand by reconstructing stockout days.
* **Problem:** zero sales during stockouts would make the forecast too low.
* **How:** order intake where captured, otherwise trailing average of normal days × weekday factor, past data only.
* **Recruiter version:** "I forecast what customers wanted, not what we managed to ship."

### `forecasting/characteristics.py` – demand profiling
* **What:** classifies each SKU (smooth/erratic/intermittent/lumpy/new) and detects trend and seasonality.
* **Why:** different demand needs different models.
* **How:** Syntetos-Boylan ADI/CV², OLS trend test, weekday variance share, year-over-year profile correlation.
* **Recruiter version:** "I triage SKUs first, like a doctor, then choose the treatment."

### `forecasting/models.py`, `ml_model.py` – model zoo
* **What:** 9 local models + a global Random Forest; annual-seasonality wrapper.
* **How:** statsmodels for SES/Holt-Winters/SARIMA, own Croston-SBA and TSB, scikit-learn for the forest.
* **Recruiter version:** "From the simplest benchmark to machine learning – and the simple ones often win."

### `forecasting/backtest.py`, `selection.py`, `pipeline.py` – choose and forecast
* **What:** rolling-origin backtest, pooled metrics, model choice with parsimony and bias guard, 90-day forecasts with
  intervals, warehouse split.
* **Assumptions:** 3 × 28-day folds are representative; normal errors for intervals.
* **Recruiter version:** "Each SKU's model is chosen by how it would have performed in the past three months, tested
  honestly without peeking at the future."

### `forecasting/metrics.py`
* MAE, RMSE, WAPE, MAPE (only when meaningful), bias, accuracy, FVA, pooling from sums.
* **Recruiter version:** "I measure accuracy and bias, and always against a naive baseline."

### `inventory/classification.py`, `policies.py` – ABC-XYZ
* **What:** value × variability segmentation and a policy per cell.
* **Problem:** one rule for all SKUs wastes money on cheap stable items and under-protects critical ones.
* **Recruiter version:** "Not all SKUs deserve the same service level – I set targets by value and predictability."

### `inventory/optimisation.py` – formulas
* **What:** EOQ, safety stock, ROP, inventory position, loss function, fill rate, stockout probability, rounding.
* **Why:** transparent, unit-tested, explainable to auditors.
* **Recruiter version:** "The textbook formulas, implemented carefully and tested with textbook numbers."

### `inventory/planner.py` – policy engine
* **What:** builds the SKU × warehouse planning frame and computes all policy metrics in one vectorised pass.
* **How:** empirical supplier lead times, σ from backtest error scaled by warehouse share, segment targets, cost
  parameters; scenarios reuse it.
* **Recruiter version:** "One engine calculates every number, so the baseline and every scenario are consistent."

### `inventory/replenishment.py` – orders
* **What:** decides EXPEDITE/ORDER/MONITOR/NO_ACTION, quantity, date, supplier and cost, then applies capacity limits.
* **Recruiter version:** "It writes the planner's to-do list, with a reason for every line."

### `scenarios/engine.py`
* **What:** what-if simulation and the service-level/inventory trade-off curve.
* **Recruiter version:** "Management can see what a supplier disruption or a 99% service promise would cost before it
  happens."

### `impact/roi.py`
* **What:** business case with measured/modelled/assumption labels and editable assumptions.
* **Recruiter version:** "A value case finance could challenge line by line – including the parts that cost money."

### `services/analytics.py`, `services/pipeline.py`
* Orchestration: pipeline run with status tracking and CLI; cached planning context, KPIs, supplier scorecard.

### `ai/*` – assistant
* **What:** Claude tool use over 11 tools, grounding check, deterministic fallback, human approval queue.
* **Recruiter version:** "The AI is a translator between planners and the analytics – it can't make up numbers or
  place orders."

### `api/main.py`, `app/*`
* FastAPI for system integration; Streamlit UI with 10 pages for planners and managers.
