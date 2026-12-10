# Business Impact

> **Modelled on synthetic data, not measured at a real business.** The point of this document is to show *how* a
> credible value case is built – baseline, mechanism, assumptions, caveats – not to claim savings.

Code: `supplyiq/impact/roi.py`; UI: *Business Impact & ROI* page (all assumptions editable).

## Labels used

| Label | Meaning |
|---|---|
| **Measured (synthetic)** | Computed from the simulated history (e.g. backtest WAPE) |
| **Modelled** | Output of a model applied to both legacy and proposed policy |
| **Assumption-based** | Depends mainly on an input assumption (e.g. minutes per review) |
| **Memo** | Shown for understanding, **not** added to totals (avoids double counting) |

## Value lines (default assumptions, full 500-SKU run)

| Line | Type | Legacy | SupplyIQ | Annual value |
|---|---|---|---|---|
| Forecast error (WAPE, volume-weighted) | Measured (synthetic backtest) | 45.4% | 32.5% | – (driver, not cash) |
| Safety stock needed at equal service | Memo | €2.94m | €2.65m | – |
| Working capital in inventory | Modelled | €4.62m | €6.24m | **−€358k** (extra holding cost) |
| Stockout exposure (lost gross margin) | Modelled, calibrated | €1.45m | €0.11m | **+€1.34m** |
| Manual planning effort | Assumption-based | 6,926 h | 2,309 h | +€254k (capacity) |

Summary: gross benefit €1.59m, extra holding cost €0.36m → after a **60% realisation factor** and €40k/yr running
cost the modelled net benefit is **≈ €558k/yr**; with a €150k implementation cost the payback is ≈ 3 months.

### How each line is calculated

1. **Forecast error** – pooled WAPE of the selected model vs the naive baseline over 3 × 28-day folds.
2. **Safety stock at equal service** – the same safety-stock formula with σ_d from the naive baseline's RMSE instead
   of the selected model's. Shows the value of better forecasting; *memo only* because its cash effect is already
   inside the working-capital line.
3. **Working capital** – today's on-hand value vs modelled steady-state average inventory (SS + Q/2) under the
   SupplyIQ policy; annual value = −Δ × holding rate (22%).
4. **Stockout exposure** – expected units short per year = (annual demand / Q) × σ_P × G(z), valued at gross margin,
   for the legacy safety stock and for SupplyIQ, **with the same model on both sides**. Calibration: the model's legacy
   estimate (€1.45m) is 93% of the €1.56m of margin on recorded-but-unfilled orders in the last 12 months of the
   simulated history.
5. **Planner effort** – 1,332 locations × 6 min × 52 weeks (legacy) vs 25% exceptions × 8 min. Freed time is capacity,
   not necessarily a cash saving.

## The honest headline

**SupplyIQ recommends holding about €1.6m *more* inventory.** The legacy rule's flat days-of-cover buffer ignored
lead-time variability, so long-lead-time overseas items were chronically under-protected. Better forecasting lowers
the cost of the extra protection (memo line), but it does not make it free.

### Why the ROI looks so high

The synthetic company was built with a deliberately weak legacy rule, so there is a lot of avoidable stockout margin
to recover. In a company that already plans well, the same method would give a much smaller number. The UI invites
stress-testing: at a 30% realisation factor and €400k implementation cost the case is still positive but far less
dramatic – which is the conversation a finance partner would want to have.

## What a real business case would add

* Baseline measured on real ERP data (order-line fill rate, lost-sales capture, inventory by segment).
* A pilot on one category or warehouse with a **control group**, run for at least one replenishment cycle of the
  slowest supplier.
* Gross margin by SKU and customer, not list price − cost.
* Customer-behaviour assumptions: what share of a stockout is a lost sale vs a delayed sale?
* Implementation costs from IT (integration, data pipelines, change management).

## Cross-functional reading

* **Finance:** inventory is cash; the trade is +€1.6m working capital for ≈ €1.3m/yr of protected margin.
* **Operations:** fewer expedites and fire-fights; planners work an exception list.
* **Commercial / marketing:** availability during seasonal peaks and promotions – promo uplift is deliberately kept
  out of the baseline forecast and should come from the commercial calendar.
