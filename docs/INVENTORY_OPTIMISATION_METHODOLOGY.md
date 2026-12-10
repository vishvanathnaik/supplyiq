# Inventory Optimisation Methodology

Code: `supplyiq/inventory/` – `optimisation.py` (formulas), `classification.py` (ABC-XYZ), `policies.py`
(segment rules), `planner.py` (vectorised policy), `replenishment.py` (orders). Every formula has a unit test in
`tests/test_inventory_math.py`. **No language model is involved in any of these calculations.**

## 1. ABC-XYZ segmentation

* **ABC** on annual consumption value (forecast-independent: last 364 days of demand × unit cost; annualised for new
  items). A = items making up the first 80% of value, B = next 15%, C = last 5%. The item that *crosses* 80% is
  still A.
* **XYZ** on the coefficient of variation of **weekly** demand over 52 weeks: X < 0.5 ≤ Y < 1.0 ≤ Z.
* Known limitation (shown in the UI): strongly seasonal items land in Y/Z even when well forecast, because raw-demand
  CV includes predictable seasonality.

Result: AX 302 · AY 63 · AZ 6 · BX 336 · BY 56 · BZ 14 · CX 302 · CY 166 · CZ 87 SKU-warehouse locations.

## 2. Differentiated policies

| Segment | Service level | Review period | Lot rule | Why |
|---|---|---|---|---|
| AX | 98% | daily | EOQ | High value, predictable → high service is affordable |
| AY | 97% | daily | EOQ | Rely on seasonal forecast |
| AZ | 95% | daily | lot-for-lot, **planner approval** | High value and unpredictable → don't automate |
| BX | 97% | 7 d | EOQ | |
| BY | 95% | 7 d | EOQ | |
| BZ | 92% | 7 d | EOQ | Watch obsolescence |
| CX | 97% | 14 d | ≥ 28 days cover | Cheap → buy in bulk, save handling |
| CY | 94% | 14 d | ≥ 42 days cover | |
| CZ | 85% | 28 d | EOQ | Candidates for range review / order-on-demand |

Service level here is **cycle service level** (probability of no stockout per replenishment cycle). The expected
**fill rate** is reported alongside it.

## 3. Formulas

Notation: *d* = mean daily forecast over the protection period, σ_d = daily forecast error, *L* = lead time (days),
σ_L = lead-time standard deviation, *R* = review period, *z* = Φ⁻¹(service level), *D* = annual demand,
*S* = ordering cost per order, *H* = holding cost per unit per year.

| Quantity | Formula | Note |
|---|---|---|
| Safety stock | SS = z · √((L+R)·σ_d² + d²·σ_L²) | Demand and lead-time variance added **once** (root-sum-of-squares) – adding two separate buffers would double count |
| Protection-period demand | Σ forecast over L+R days | Seasonality-aware: uses the actual daily forecast, not an average |
| Reorder point | ROP = protection-period demand + SS | |
| EOQ | √(2DS / H) | S = €85 (EU), ×2.1 for overseas (freight/customs admin); H = 22% × unit cost |
| Order quantity | max(EOQ, min-cover rule), shelf-life cap, then MOQ and pack rounding (round **up**) | AZ uses lot-for-lot |
| Order-up-to | ROP + Q | |
| Inventory position | IP = available + incoming − backorders | Reserved stock is not available |
| Stockout probability | 1 − Φ((IP − μ_P) / σ_P) | Risk that demand before replenishment arrives exceeds what we have and have ordered |
| Fill rate | 1 − σ_P · G(z) / Q | G = standard normal loss function |
| Excess | on-hand − max(order-up-to, 90 days of forecast) | |
| Ageing | FIFO: on-hand assumed to be the newest receipts | Unexplained stock → ">365 days" bucket |

### Where σ_d and σ_L come from (the important part)

* **σ_d is the forecast error, not the demand variability.** It is the backtest RMSE of the selected model, scaled to
  each warehouse by √(warehouse share). A better forecast directly means less safety stock – this is how forecast
  accuracy turns into money.
* **σ_L is measured, not promised.** Mean and standard deviation of actual order-to-receipt days over the last
  12 months of received POs (≥ 5 receipts), else supplier master data. The disrupted supplier therefore carries a
  higher σ_L automatically.

## 4. Replenishment logic

For each SKU-warehouse:

1. Project free stock day by day: on-hand − reserved + scheduled receipts − forecast (Delayed POs assumed ≥ 5 days late).
2. Find the first day IP falls to the ROP (order trigger) and the first day free stock goes below zero (stockout date).
3. Action:
   * IP ≤ ROP today and stockout **before** a normal order could arrive → **EXPEDITE / Critical**, fastest reliable supplier.
   * IP ≤ ROP today → **ORDER / High**, cheapest risk-adjusted supplier (unit cost × (1 + 0.5 × (1 − reliability))).
   * ROP reached within 14 days → **MONITOR / Medium**.
   * Otherwise **NO_ACTION / Low**.
4. Quantity = max(policy Q, order-up-to − IP), rounded to MOQ and pack; phase-out items only cover lead-time demand.
5. Supplier on hold → switch to an approved alternate (or escalate if none).
6. **Warehouse capacity:** if receipts would exceed 95% of capacity, non-critical lines are reduced to the minimum
   needed, lowest priority first. Critical lines are never cut.
7. Each line carries a one-sentence rationale, e.g. *"Projected stockout in 28 days – before a standard order can
   arrive. IP 353 vs ROP 511 (SS 189 @ 98% service, lead time 53±15 d, forecast 6.0/day)."*

## 5. Results on the synthetic data

| Measure | Legacy rule | SupplyIQ |
|---|---|---|
| Safety stock value | €1.52m | €2.65m |
| – EU suppliers | €1.16m | €1.18m |
| – overseas suppliers | €0.36m | €1.47m |
| Locations > 50% stockout risk today | – | 143 of 1,332 |
| Order lines due now | – | 498 (€4.13m), 104 expedite |

The increase is almost entirely on long, variable lead-time supply. For EU suppliers the new policy holds about the
same buffer but **reallocates** it: less on C/X items, more on A items with real uncertainty.

## 6. Scenarios

`scenarios/engine.py` re-runs exactly the same `compute_policy` with changed parameters, so baseline and scenario can
never diverge in logic. Presets: Baseline, Demand surge (+25%, volatility ×1.3), Supplier disruption (lead time ×1.5,
variability ×2), Cost inflation (unit cost +12%, holding rate +5 pts, ordering cost +20%), Service level 99%.

| Scenario | Safety stock | Working capital | Holding cost/yr | At-risk locations |
|---|---|---|---|---|
| Baseline | €2.65m | €6.24m | €1.37m | 143 |
| Demand surge | €3.64m | €7.61m | €1.67m | 268 |
| Supplier disruption | €4.73m | €8.33m | €1.83m | 336 |
| Cost inflation | €2.96m | €6.77m | €1.83m | 143 |
| Service level 99% | €3.12m | €6.72m | €1.48m | 143 |

"Working capital" here is the modelled steady-state average inventory (SS + Q/2) valued at cost; "at-risk
locations" uses **current** stock, which is why service-level changes don't move it.

## 7. Assumptions and limitations

* Normally distributed demand over the protection period – optimistic for lumpy items (CZ policy compensates).
* Single echelon; no lateral transfers between warehouses; no supplier quantity discounts.
* Holding rate 22% and ordering cost €85 are typical textbook values, editable in the UI and `.env`.
* Fill-rate formula assumes an (s, Q) policy with backordering.
