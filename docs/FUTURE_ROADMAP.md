# Future Roadmap

| Priority | Item | Why |
|---|---|---|
| 1 | Pilot on real ERP data for one category with a control group | Turn modelled benefits into measured ones |
| 1 | Authentication, roles and approval limits (e.g. planner ≤ €10k, manager above) | Required before any real ordering workflow |
| 1 | Alembic migrations | Safe schema evolution on PostgreSQL |
| 2 | Promotion and price-change calendar as forecast input | Commercial events are known in advance; today they are excluded to avoid leakage |
| 2 | External drivers (temperature for heating/garden, construction indices) | Seasonal categories are weather-driven |
| 2 | LightGBM global model + hierarchical reconciliation (MinT) | Coherent SKU/warehouse/category forecasts |
| 2 | Conformal / quantile prediction intervals | Better calibrated for skewed and intermittent demand |
| 2 | Inventory-based evaluation for intermittent items (simulated fill rate vs stock) | WAPE is the wrong yardstick there |
| 3 | Multi-echelon optimisation and lateral transfers between warehouses | Use excess in one site before buying for another |
| 3 | Supplier quantity discounts and container-fill optimisation for sea freight | Real procurement economics |
| 3 | Write-back of approved Draft POs to ERP via API | Close the loop |
| 3 | Scheduled pipeline (Airflow/Prefect), data-drift and forecast-accuracy monitoring | Production operations |
| 3 | Live Claude evaluation set (question → expected tools → grounded numbers) | Measure assistant quality before rollout |
| 4 | Sustainability view: CO₂ of air vs sea expedites | Links inventory decisions to the energy/emissions agenda |
