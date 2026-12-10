# Business Problem

## The company (fictional)

**NordBuild Distribution** is a simulated European B2B/B2C distributor of tools, building supplies and
energy products:

| Dimension | Value |
|---|---|
| Range | 500 SKUs in 11 categories (Power Tools, Hand Tools, Garden & Outdoor, Heating & Climate, Solar & Energy, Electrical, Plumbing, Paint & Decor, Safety & PPE, Spare Parts, Seasonal Lighting) |
| Network | 3 warehouses – Rotterdam (WH-NL), Duisburg (WH-DE), Lyon (WH-FR); 1,332 SKU-warehouse locations |
| Supply base | 24 suppliers in 17 countries; 5 in Asia (CN, VN, IN) ship by sea with 38–55-day average lead times |
| Annual purchase spend | ≈ €61m (last 12 months) |
| Inventory | ≈ €4.6m on hand, turnover ≈ 12× |

The numbers are synthetic but were calibrated to be plausible for a mid-size distributor.

## How it plans today (the "legacy rule")

* Safety stock = a flat 5–14 days of the trailing 8-week average sales, regardless of SKU.
* Order when stock falls below that level, for a fixed 14–45 days of cover.
* Orders placed on weekdays; no distinction between a €2 consumable and a €900 inverter.
* Forecast = recent average sales. Days with zero sales during stockouts drag the average down
  (the classic *censored demand* trap), so items that were out of stock get forecast lower and run out again.

## What goes wrong (visible in the simulated history)

1. **Stockouts on long-lead-time items.** A flat days-of-cover buffer ignores that a sea-freight supplier's lead time
   varies by ±10–15 days. In the last 12 months, recorded-but-unfilled orders worth **€1.56m of gross margin**
   were lost – a lower bound, because walk-in customers who leave are not recorded.
2. **Wrong stock in the wrong place.** Stable, cheap items and erratic, expensive items get the same buffer.
3. **Planner time.** Every location is reviewed every week, by hand, ≈ 6,900 hours a year.
4. **Supplier risk is invisible.** One supplier went through a 3-month port-congestion episode (lead time ×1.6) and
   another is on hold; neither is reflected in the parameters.

## Questions the planning team needs answered

| Question | Where SupplyIQ answers it |
|---|---|
| What is the expected demand for each SKU? | Demand Forecasting – SKU, category and warehouse level, 7–90 days |
| Which products are at risk of stockout? | Inventory Intelligence → Stockout risk; Executive Overview |
| How much inventory should we hold? | Safety stock, reorder point, order-up-to level per location |
| When and how much should we reorder? | Replenishment Planning – date, quantity, supplier, cost |
| How do we reduce cost without hurting service? | ABC-XYZ policies, scenarios, service-level curve, ROI page |

## Stakeholders

| Stakeholder | Cares about | How SupplyIQ helps |
|---|---|---|
| Demand / supply planners | Fewer fire-fights, clear priorities | Exception list, rationale per order line, AI assistant |
| Head of Supply Chain | Service level, working capital | Scenario trade-offs, service-level curve |
| Procurement | Supplier performance, spend | Supplier scorecard, risk score, spend concentration |
| Finance | Inventory investment, ROI | Working-capital impact with every assumption shown |
| Sales / Marketing | Availability during promotions and seasons | Seasonal models, promo uplift kept out of the baseline forecast |

## Success measures (what would be tracked in a real pilot)

* Forecast accuracy (1 − WAPE) and bias vs a naive baseline (Forecast Value Added)
* Fill rate / order-line fill rate by segment
* Inventory value, days of cover, excess and ageing
* Lost-sales margin (recorded unfilled demand)
* Planner hours per week on manual review

## Cross-functional angle

Inventory is where **operations, finance and marketing meet**: a promotion that marketing launches is
demand that operations must buy months earlier, using cash that finance must fund. SupplyIQ makes that trade-off
explicit: service level ↔ safety stock ↔ working capital ↔ lost margin – the same mass-and-energy-balance thinking
as a process plant, applied to stock flows.
