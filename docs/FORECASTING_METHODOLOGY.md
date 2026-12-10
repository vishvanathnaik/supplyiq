# Forecasting Methodology

Code: `supplyiq/forecasting/` (+ `supplyiq/data/preparation.py` for the demand signal).

## 1. Forecast demand, not sales

On a stockout day `units_sold` is what was on the shelf, not what customers wanted. Training on it teaches the model
that demand drops whenever we run out – a self-fulfilling loop.

| Situation | Demand signal used |
|---|---|
| Normal day | `units_ordered` if recorded, else `units_sold` |
| Stockout, order intake captured | `units_ordered` (true demand) |
| Stockout, not captured (25,822 of 47,118 stockout days) | `max(units_sold, trailing 28-day mean of non-stockout days × weekday factor)` |

The trailing mean and weekday factor use only **past** data (`shift(1)`), so the reconstruction cannot leak the
future into a backtest. Test: `test_demand_reconstruction_uses_only_past_data`.

Outliers are capped inside each **training** window (median + 6 × MAD); the cap is never computed on test data.

## 2. Profile every SKU before choosing models

| Feature | Method | Used for |
|---|---|---|
| ADI, CV² | Daily data, last 365 days after the first sale | Syntetos-Boylan-Croston class: smooth (ADI < 1.32, CV² < 0.49), erratic, intermittent, lumpy |
| New product | < 120 days of history | Simple models only |
| Trend | OLS slope on weekly sums, significant at p < 0.01 **and** > 10 %/year | Reported; damped trend in Holt-Winters |
| Weekly seasonality | Share of variance explained by weekday means > 0.15 | Seasonal-naive / Holt-Winters / SARIMA |
| Annual seasonality | Year-over-year correlation of smoothed weekly profile > 0.6 and peak/trough ratio > 1.6 | Wrap level models with an annual seasonal index |

Profiles are computed only on data **before the first backtest origin**.

Portfolio result: 254 smooth, 125 erratic, 69 intermittent, 39 lumpy, 13 new SKUs.

## 3. Candidate models (only where they make sense)

| Class | Candidates | Baseline for FVA |
|---|---|---|
| smooth | Naive, Seasonal naive, MA(28), WMA(28), SES, Holt-Winters, SARIMA, Random Forest | Seasonal naive |
| erratic | as smooth without SARIMA | Seasonal naive |
| intermittent | MA, SES, Croston-SBA, TSB | MA(28) |
| lumpy | MA, Croston-SBA, TSB | MA(28) |
| new | Naive, Seasonal naive, MA, SES | Seasonal naive |

SARIMA and Random Forest are skipped for series with < 400 days of history.

| Model | Implementation detail |
|---|---|
| Naive / Seasonal naive | Last value / same weekday last week |
| MA / WMA | 28 days; WMA linear weights |
| SES | statsmodels, fitted on last 365 days |
| Holt-Winters | Additive damped trend + additive weekly season, last 540 days |
| SARIMA | (1,1,1)(1,0,1)₇ on last 365 days |
| Croston-SBA | α = 0.1, Syntetos-Boylan bias correction (1 − α/2) |
| TSB | α = 0.1 (size), β = 0.05 (probability) – decays for dying items |
| Annual seasonal wrapper | Classical multiplicative decomposition (365-day centred MA, week-of-year index) applied around MA/WMA/SES/HW/SARIMA |
| Random Forest (global) | One model across all SKUs, trained on the last 240 days: lags 1–7, 14, 21, 28 and rolling mean/std (all scaled by the SKU's level), same-weekday 4-week mean, zero share, last-year window, weekday, week-of-year (sin/cos), holiday, category; 80 trees, depth 14; recursive multi-step; promo flag **excluded** because future promos are not known at forecast time |

## 4. Rolling-origin backtest

* 3 folds × 28 days, expanding window, origins 84, 56 and 28 days before the as-of date.
* The code asserts `train.index[-1] < test.index[0]` (no overlap). Test `test_backtest_has_no_leakage` changes the
  last test window and checks that the forecasts for that fold are unchanged.
* Errors are stored as **sums** per fold so that metrics pool correctly (a WAPE of averages ≠ the average of WAPEs).

## 5. Metrics

| Metric | Formula | Why / when |
|---|---|---|
| MAE | mean \|F − A\| | Units, easy to explain |
| RMSE | √mean (F − A)² | Penalises big misses; **feeds safety stock** |
| WAPE | Σ\|F − A\| / ΣA | Selection metric; scale-free, robust to zeros at the aggregate |
| MAPE | mean \|F − A\| / A | Only reported when ≥ 80% of days are non-zero (otherwise it explodes) |
| Bias | Σ(F − A) / ΣA | + = over-forecast; selection rejects \|bias\| > 30% |
| Accuracy | 1 − WAPE | Management-friendly |
| FVA | (WAPE_baseline − WAPE_model) / WAPE_baseline | Does the model beat doing nothing clever? |

## 6. Selection rule

1. Drop models with \|bias\| > 30% (a model that forecasts zero for an intermittent item can have a deceptively
   "good" WAPE of 100% while being useless for inventory).
2. Take the lowest pooled WAPE.
3. **Parsimony:** if a simpler model is within 2% of the best WAPE, choose the simpler one.
4. Record a plain-language reason, e.g. *"HoltWinters had the lowest pooled backtest WAPE (32.3%); baseline
   SeasonalNaive WAPE 44.2%."*

Selected models across 500 SKUs: Holt-Winters 220, Random Forest 104, MA 78, SES 25, Croston-SBA 25, SARIMA 23,
TSB 8, Seasonal naive 7, WMA 7, Naive 3.

## 7. Results (synthetic data, pooled over all SKUs and folds)

| Demand class | SKUs | WAPE selected | WAPE baseline | FVA |
|---|---|---|---|---|
| smooth | 254 | 0.27 | 0.38 | 29% |
| erratic | 125 | 0.45 | 0.65 | 30% |
| new | 13 | 0.46 | 0.49 | 6% |
| lumpy | 39 | 0.92 | 0.93 | 2% |
| intermittent | 69 | 1.05 | 1.08 | 3% |
| **All (volume-weighted)** | 500 | **0.33** | **0.45** | **27%** |

Honest reading: forecasting adds a lot for smooth and erratic items and almost nothing for intermittent ones –
daily WAPE above 1 is normal there. For those items the inventory policy (review period, minimum cover, service
target) does the work, and a planner should judge them on fill rate, not WAPE.

## 8. Final forecast and uncertainty

* The selected model and the baseline are re-fitted on all history and forecast 90 days (horizons 7/14/30/60/90 are
  sums of the first *h* days).
* **Prediction intervals** are calibrated on backtest errors: σₜ = RMSE × √(fₜ / mean level) × √(1 + h/90), then
  80% and 95% normal intervals, clipped at zero.
* **Warehouse level:** network forecast split by each warehouse's 90-day demand share (top-down); interval
  half-width scaled by √share. The UI compares this with a direct warehouse-level forecast.
* **Category level:** bottom-up sum of SKU forecasts; the band is the sum of SKU bands (conservative, because errors
  partly cancel).

## 9. Known limitations

* No external drivers (weather for heating/garden items, macro data) and no planned-promotion input.
* Interval method assumes roughly normal errors; quantile methods or conformal prediction would be more robust.
* One global Random Forest; gradient boosting (LightGBM) with hierarchical reconciliation would be the next step.
