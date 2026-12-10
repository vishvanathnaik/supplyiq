# Data Dictionary

All data is **synthetic** (generator: `supplyiq/data/generator.py`, seed 42 by default). Units: quantities in
units (pieces), money in EUR, durations in days, volume in m³.

## Operational tables (inputs)

### products
| Column | Type | Description |
|---|---|---|
| sku_id | text, PK | `SKU-1xxxx` |
| product_name | text | Fictional name |
| category | text | One of 11 categories |
| unit_cost | float | Purchase cost per unit (EUR) |
| selling_price | float | Current list price (EUR) |
| supplier_id | text, FK → suppliers | Primary supplier |
| min_order_qty | int | Minimum order quantity (units) |
| pack_size | int | Orders are rounded up to multiples of this |
| unit_volume_m3 | float | Storage volume per unit (capacity check) |
| shelf_life_days | int, nullable | Limits order size for perishable items (paints, sealants) |
| introduction_date | date | Launch date (new products have short history) |
| lifecycle_status | text | Active / New / Phase-out |
| synthetic_pattern | text | *Ground truth* demand pattern used by the generator – for evaluation only, never used by the models |

### suppliers
| Column | Type | Description |
|---|---|---|
| supplier_id | text, PK | `SUP-0xx` |
| supplier_name, country | text | Fictional |
| avg_lead_time_days, lead_time_std_days | float | *Contractual* lead time; planning uses the empirical value from POs |
| min_order_qty | int | Supplier MOQ |
| reliability | float 0–1 | Probability of on-time delivery used by the simulator |
| unit_cost_index | float | Relative price level |
| is_active | bool | `False` = on hold (orders switch to approved alternates) |

### supplier_products
Approved sources per SKU (1–3 per SKU): `sku_id`, `supplier_id`, `unit_purchase_cost`, `lead_time_days`,
`lead_time_std_days`, `min_order_qty`, `pack_size`, `is_primary`.

### warehouses
`warehouse_id` (WH-NL, WH-DE, WH-FR), `name`, `city`, `country`, `capacity_m3` (set to peak simulated volume / 0.72).

### demand_history (≈ 1.17m rows)
| Column | Type | Description |
|---|---|---|
| date, sku_id, warehouse_id | unique key | Daily grain |
| units_sold | float | Shipped units. **Censored** on stockout days |
| units_ordered | float, nullable | Order intake (true demand) where the order book captured it; on 45% of stockout days it is captured, otherwise NULL |
| stockout_flag | bool | Stock was exhausted that day |
| promo_flag | bool | Promotion active (uplift then post-promo dip) |
| selling_price | float | Actual price that day |
| season | text | Winter / Spring / Summer / Autumn |
| is_holiday | bool | Public holiday (incl. Easter-based) |

### inventory (snapshot at the as-of date)
| Column | Description |
|---|---|
| available_stock | Unreserved on-hand units |
| reserved_stock | Allocated to open customer orders |
| incoming_stock | Open PO quantity (In Transit + Delayed) |
| backorders | Unfilled customer orders (B2B categories) |
| safety_stock | **Legacy** safety stock from the old rule (kept as `legacy_safety_stock` in analytics) |
| holding_cost_per_unit_year | unit_cost × holding rate |

### purchase_orders (≈ 30k rows)
`po_id`, `supplier_id`, `sku_id`, `warehouse_id`, `order_qty`, `unit_cost`, `order_date`, `expected_arrival`,
`actual_arrival` (NULL if not received), `status` ∈ {Received, In Transit, Delayed, Cancelled, Draft}.
`Draft` POs are created only by a human approval in SupplyIQ.

## Analytical tables (outputs, keyed by `run_id`)

### model_selection (one row per SKU)
Demand profile (`demand_class` ∈ smooth/erratic/intermittent/lumpy/new/no_demand, `adi`, `cv2`, `has_trend`,
`trend_slope_pct` per year, `weekly_seasonality`, `annual_seasonality`, `history_days`), `candidate_models`,
`selected_model`, `baseline_model`, backtest scores (`wape_selected`, `wape_baseline`, `bias_selected`,
`mae_selected`, `rmse_selected`, `fva_pct`), `error_std_daily` (σ used for safety stock), `selection_reason` (text).

### backtest_results (one row per SKU × model × fold)
`origin_date`, `n_obs`, **sums** (`actual_sum`, `abs_error_sum`, `sq_error_sum`, `error_sum`) so metrics can be
pooled correctly across folds and SKUs, plus per-fold `mae`, `rmse`, `wape`, `mape` (NULL when < 80% non-zero), `bias`.

### forecasts
`sku_id`, `warehouse_id` (`ALL` = network), `date`, `horizon_day` (1–90), `model` (selected and baseline are both
stored), `forecast`, `lower_80`, `upper_80`, `lower_95`, `upper_95`.

### inventory_policy (one row per SKU-warehouse)
`abc_class`, `xyz_class`, `segment`, `policy_name`, `service_level`, `review_period_days`, `avg_daily_forecast`,
`sigma_daily`, `lead_time_days`, `lead_time_std_days`, `safety_stock`, `reorder_point`, `eoq`, `order_up_to`,
`inventory_position`, `on_hand`, `days_of_cover`, `stockout_probability`, `expected_fill_rate`, `excess_units`,
`excess_value`, `inventory_value`, `legacy_safety_stock`.

### replenishment_recommendations
`action` (EXPEDITE / ORDER / MONITOR / NO_ACTION), `urgency` (Critical / High / Medium / Low), `recommended_qty`,
`recommended_order_date`, `expected_stockout_date` (without action), `expected_arrival_date`, `supplier_id`,
`supplier_reason`, `unit_cost`, `estimated_cost`, `inventory_position`, `projected_inventory_after`,
`constraint_notes` (MOQ, pack, capacity, shelf life, approval), `rationale` (plain-language explanation).

### data_quality_issues
`table_name`, `check_name`, `severity` (ERROR / WARNING / INFO), `record_key`, `details`, `action_taken`.

### approval_requests
`action_type` (CREATE_PURCHASE_ORDER), `payload_json`, `rationale`, `requested_by` (`ai_assistant` or `planner`),
`status` (PENDING / APPROVED / REJECTED), `decided_by`, `decided_at`, `result_reference` (Draft PO id).

## Synthetic data assumptions

| Assumption | Value / method |
|---|---|
| History | 2024-06-01 → 2026-11-30 (30 months, daily) |
| Demand distribution | Negative binomial around a pattern-specific mean (smooth, trend up/down, volatile, five seasonal shapes, intermittent, lumpy, new, phase-out) |
| Weekly shape | Weekday factors; weekends lower |
| Promotions | Random 1–2 week promos with discount, uplift and post-promo dip |
| Price | +3%/year inflation |
| Network split | Each SKU stocked in 2–3 warehouses with Dirichlet-distributed shares |
| Supply | Legacy (s, Q) policy simulated day by day; stochastic lead times; reliability-driven delays; 1.5% cancellations |
| Disruption | SUP-003 (Tiger Precision Mfg.) Oct 2025 – Jan 2026: lead time ×1.6, variability ×2, reliability ×0.6 |
| On hold | SUP-018 inactive at the as-of date |
| Injected defects | Duplicates, missing values, negative quantities, orphan SKU rows, negative inventory, PO arrivals before order date, prices below cost |
