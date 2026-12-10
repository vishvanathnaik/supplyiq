# Learning Guide

A study path through the concepts used in SupplyIQ. For each topic: the idea, where it is in the code, and a
self-check. If you come from chemical engineering, the analogies may help – inventory behaves a lot like a buffer
tank with uncertain inflow and outflow.

## 1. Demand planning basics
* **Idea:** forecast demand (what customers want), not sales (what you shipped). Censored data biases forecasts down.
* **Code:** `data/preparation.py`.
* **ChemE analogy:** a flow meter that saturates – readings at the limit are not the true flow.
* **Self-check:** why would an item that keeps stocking out get a lower and lower forecast under a sales-based method?

## 2. Time-series patterns
* Level, trend, seasonality (weekly, annual), noise, intermittency. ADI and CV² (Syntetos-Boylan).
* **Code:** `forecasting/characteristics.py`.
* **Self-check:** classify a series with a sale every 3 days of constant size 4 (ADI 3, CV² 0 → intermittent).

## 3. Forecasting models
* Naive and seasonal naive (benchmarks), moving averages, exponential smoothing (SES, Holt-Winters), ARIMA/SARIMA,
  Croston/SBA and TSB for intermittent demand, global machine-learning models.
* **Code:** `forecasting/models.py`, `ml_model.py`.
* **Self-check:** why does Croston forecast a *rate* rather than predicting which day the next sale happens?

## 4. Forecast evaluation
* Train/test split by time; rolling-origin backtesting; leakage. Metrics: MAE, RMSE, WAPE, MAPE, bias, FVA.
* **Code:** `forecasting/backtest.py`, `metrics.py`, `selection.py`.
* **Self-check:** why is the average of fold WAPEs different from the pooled WAPE?

## 5. Inventory fundamentals
* On-hand, available, reserved, incoming, backorders, **inventory position**; cycle stock vs safety stock; review
  period; lead time.
* **ChemE analogy:** inventory position is the mass balance including material already in the pipe.
* **Self-check:** why reorder on inventory position and not on on-hand stock?

## 6. Safety stock and service levels
* z-score, cycle service level vs fill rate, the combined-variance formula, why σ should be forecast error.
* **Code:** `inventory/optimisation.py`; UI: Inventory Intelligence → *Safety stock* tab (interactive explainer).
* **Self-check:** double the lead-time standard deviation for an item with d = 20/day – what happens to the
  lead-time term of SS?

## 7. EOQ and lot sizing
* Ordering vs holding cost trade-off; flat cost curve; MOQ, pack size, shelf life.
* **Self-check:** if EOQ = 200 and the MOQ is 500, how much does the cost increase? (Use the cost curve on the page.)

## 8. Segmentation
* ABC (Pareto on value), XYZ (variability), combined matrix, differentiated policies.
* **Code:** `inventory/classification.py`, `policies.py`.
* **Self-check:** why is 98% service affordable for AX but not for AZ?

## 9. Replenishment and supplier management
* Projection of stock, trigger dates, expedite logic, supplier selection, capacity constraints; supplier KPIs
  (on-time rate, lead-time mean and variability).
* **Code:** `inventory/replenishment.py`, `services/analytics.py` (scorecard).

## 10. Scenario analysis and business cases
* Sensitivity, trade-off curves, working capital, holding cost, ROI, payback, measured vs modelled.
* **Code:** `scenarios/engine.py`, `impact/roi.py`.
* **Marketing link:** a promotion is a demand scenario – the cost of the stock to support it belongs in the campaign
  business case.

## 11. Data engineering
* Data contracts, validation, referential integrity, SQL, ORM (SQLAlchemy), SQLite vs PostgreSQL, idempotent
  pipelines with run ids.

## 12. Applied AI
* Tool calling, structured outputs, grounding, human-in-the-loop, fallbacks, timeouts, secrets management.
* **Code:** `ai/`; docs: [AI_ARCHITECTURE.md](AI_ARCHITECTURE.md).
* **Self-check:** list three ways the assistant could still mislead a user, and which control addresses each.

## 13. Software practice
* Testing pyramid (unit → integration → browser), reproducibility (seeds), configuration via environment, Docker,
  APIs.

## Suggested reading
* Silver, Pyke & Thomas – *Inventory and Production Management in Supply Chains*.
* Hyndman & Athanasopoulos – *Forecasting: Principles and Practice* (free online).
* Syntetos, Boylan & Croston (2005) – on the categorisation of demand patterns.
* Chopra & Meindl – *Supply Chain Management: Strategy, Planning and Operation*.
