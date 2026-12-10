# Interview Preparation

40 questions you can expect about this project, with answers grounded in what was actually built. Numbers refer to
the synthetic 500-SKU run.

## A. The project and the business

**1. Describe the project in 30 seconds.**
SupplyIQ is a planning tool for a simulated European distributor with 500 SKUs, 3 warehouses and 24 suppliers. It
forecasts demand per SKU with models chosen by backtesting, segments the range with ABC-XYZ, computes safety stock and
reorder points that include lead-time variability, recommends what to order from whom and when, runs what-if scenarios,
and has an AI assistant that explains the numbers but cannot invent or change them.

**2. What business problem does it solve?**
The legacy rule – safety stock as flat days of cover – ignored forecast error and lead-time variability. The simulated
history lost €1.56m of margin on unfilled recorded orders in a year, mostly on long-lead-time Asian suppliers.

**3. Why synthetic data?**
No public dataset has daily demand, inventory, POs, supplier lead times and stockouts for the same items. I wrote a
seeded generator with known patterns so I could also check whether the methods detect what I put in (e.g. annual
seasonality, a supplier disruption). Everything is labelled synthetic in the app.

**4. What result are you proudest of?**
That the recommendation was honest: the tool says *hold more stock* (+€1.6m working capital) and shows why, instead of
promising a cost cut. Also the 27% forecast value added over a naive baseline with a strict, leakage-tested backtest.

**5. Who would use this and how?**
A planner starts on the exception list (expedite/order lines with a rationale), checks the SKU's forecast and
projection, submits orders for approval; the supply-chain manager uses scenarios and the service-level curve; finance
uses the ROI page.

## B. Data

**6. How did you handle data quality?**
A validation layer per table: required columns (fatal if missing), type coercion, duplicate removal, missing-value
imputation rules, negative-value handling, referential integrity (orphan SKUs rejected), business rules (arrival before
order date, price below cost). Every finding is logged with severity and action in `data_quality_issues`.

**7. What is censored demand and why does it matter?**
On a stockout day sales are zero because there was nothing to sell, not because nobody wanted it. If you train on
sales you forecast low, order low, and run out again. I use recorded order intake where available and otherwise a
trailing average of non-stockout days times a weekday factor – using only past data.

**8. How did you avoid data leakage?**
Rolling-origin splits with an assertion that training ends before the test window, outlier caps fitted on training
data only, demand profiling on data before the first origin, demand reconstruction using only past values, and no
promotion flag in the ML features because future promos aren't known. There's a test that tampers with a test window
and checks the forecast doesn't change.

**9. How would this change with real ERP data?**
Mapping to the same 7 tables (the validation contract is the interface), deciding how to get order intake vs
shipments, cleaning PO receipt dates, and agreeing a holding-cost rate with finance.

## C. Forecasting

**10. Why not one model for everything?**
Demand patterns differ. I classify each SKU with Syntetos-Boylan (ADI 1.32, CV² 0.49) and only backtest models that
suit the class: Croston/TSB for intermittent, Holt-Winters/SARIMA/Random Forest for smooth seasonal series.

**11. How do you choose the model?**
Lowest pooled WAPE over 3 × 28-day folds, after removing models with |bias| > 30%, and preferring a simpler model if it
is within 2% (parsimony). The reason is stored as text.

**12. Why WAPE and not MAPE?**
MAPE divides by actuals and explodes on zero days; WAPE is volume-weighted and works at aggregate level. I only report
MAPE when ≥ 80% of days are non-zero.

**13. What is forecast value added?**
How much the model improves on a naive baseline: (WAPE_baseline − WAPE_model)/WAPE_baseline. Ours is 27% overall,
~29% for smooth items and ~3% for intermittent ones.

**14. Why is the bias guard needed?**
For an intermittent item a forecast of zero has WAPE 100%, which can beat a sensible Croston forecast on WAPE – but
it would never trigger an order. Bias −100% exposes that.

**15. Which model won most often and why?**
Holt-Winters (220 SKUs): most items are smooth with weekly seasonality and some trend; damped additive Holt-Winters
captures that cheaply. SARIMA had the best average WAPE where used (0.28) but is slower and was only eligible for long
series.

**16. How did you use machine learning?**
One global Random Forest across all SKUs with scaled lags, rolling stats and calendar features, forecasting
recursively. It was selected for 104 SKUs. A global model learns shared patterns and avoids overfitting single series.

**17. How do you produce prediction intervals?**
From backtest errors: σ = RMSE × √(forecast/level) × √(1 + h/90), then 80%/95% normal intervals. Calibrated on
out-of-sample error rather than model residuals.

**18. How do you forecast at warehouse and category level?**
Warehouse: top-down split of the network forecast by 90-day share (more stable than forecasting thin series), compared
with a direct forecast in the UI. Category: bottom-up sum of SKU forecasts.

**19. What would you improve in forecasting?**
External drivers (weather for heating/garden), a promotions calendar, LightGBM with hierarchical reconciliation,
conformal prediction intervals, and evaluating intermittent items on inventory outcomes instead of WAPE.

## D. Inventory

**20. Explain your safety-stock formula.**
SS = z · √((L+R)·σ_d² + d²·σ_L²). The first term is demand uncertainty over lead time plus review period, the second
is lead-time uncertainty. They're independent variances, so they add under the square root – adding two separate
buffers would double count.

**21. Where does σ_d come from?**
The backtest RMSE of the selected model, not the standard deviation of demand. Predictable seasonality isn't risk; only
forecast error is. That's how better forecasts translate into less safety stock (€2.94m → €2.65m at equal service).

**22. And σ_L?**
Measured from 12 months of actual PO receipts per supplier (≥ 5 receipts), not the supplier's promise. The disrupted
supplier automatically gets more protection.

**23. What is the reorder point?**
Forecast demand over lead time + review period plus safety stock. I sum the actual daily forecast over that window so
seasonality is respected.

**24. What's the difference between cycle service level and fill rate?**
Cycle service level is the probability of not stocking out in a cycle; fill rate is the share of demand served from
stock. A 95% cycle service level often gives a fill rate above 99% for items ordered in large lots. I set targets as
cycle service and report fill rate.

**25. How does ABC-XYZ change the policy?**
AX gets 98% and daily review – stable, valuable, cheap to protect. AZ gets 95% with planner approval – protecting
erratic expensive items at 98% would be very costly. CX gets bulk lots (≥ 28 days cover) because handling costs more
than holding. CZ gets 85% and monthly review – range-review candidates.

**26. How do you use EOQ when there are MOQs and pack sizes?**
EOQ gives the economic lot; then minimum-cover rules, shelf-life caps, MOQ and rounding **up** to whole packs. EOQ's cost
curve is flat near the optimum, so rounding costs little.

**27. What is inventory position and why use it?**
Available + incoming − backorders. Reordering on on-hand only would double-order while a PO is in transit.

**28. How do you choose the supplier?**
If the projected stockout comes before a normal order could arrive, the fastest reliable approved supplier; otherwise
the lowest risk-adjusted cost (unit cost × (1 + 0.5 × (1 − reliability))). On-hold suppliers are skipped.

**29. What happens when the warehouse is full?**
If receipts would push utilisation above 95%, non-critical lines are reduced to the minimum needed, lowest priority
first; critical lines are never cut, and the line is annotated.

**30. Why does your policy increase inventory?**
Because the legacy rule under-protected long, variable lead times. EU-sourced safety stock stays about the same
(€1.16m → €1.18m), overseas rises from €0.36m to €1.47m. The trade-off is shown explicitly.

## E. Scenarios, impact, AI

**31. What scenarios did you model?**
Demand surge (+25%, volatility ×1.3), supplier disruption (lead time ×1.5, variability ×2), cost inflation, 99% service.
Supplier disruption is the worst: safety stock €2.65m → €4.73m and at-risk locations 143 → 336.

**32. How did you make the ROI credible?**
Every line is labelled measured/modelled/assumption; the same model is used for legacy and proposed; the memo line is
excluded from totals; there's a 60% realisation factor; the extra holding cost is shown as a negative; assumptions are
editable; and the stockout model was calibrated against the simulated history (93%).

**33. How does the AI assistant work?**
Claude gets 11 tool definitions. It decides which tool to call, my Python code runs it, and Claude phrases the answer
from the JSON. Then a grounding check compares every number in the answer with the tool outputs.

**34. How do you stop the AI inventing numbers?**
Three layers: the system prompt forbids it, all figures come from tools, and the grounding check flags any unmatched
number in the UI.

**35. Can the AI place orders?**
No. The only write tool creates a PENDING approval request. A planner must approve it with their name; approval
creates a Draft PO, never a released order. That's tested.

**36. What if there's no API key or the API is down?**
A deterministic router maps the question to the same tools and narrates the result from templates. Timeouts, rate
limits and auth errors fall back automatically with a warning.

**37. Why not let the LLM do the maths?**
LLMs are not reliable calculators and can't be unit-tested the way a formula can. Inventory decisions move cash, so the
maths must be transparent, deterministic and auditable.

## F. Engineering and reflection

**38. How did you test it?**
118 pytest tests: formula unit tests with textbook values, leakage tests, edge cases (zero demand, negative inventory,
new products, intermittent, supplier on hold), integration on a temporary database, API tests, and the Claude loop with
a fake client. The UI was checked in a headless browser.

**39. What went wrong during the build and what did you learn?**
The first selection picked Naive for intermittent items (WAPE 100%, forecast zero) – fixed with the bias guard and
daily ADI. The pipeline was 3× slower than expected due to BLAS thread oversubscription in parallel workers. The first
ROI draft compared a measured baseline with a modelled proposal – I rebuilt it to be like-for-like.

**40. What would you do next with real users?**
Pilot one category with a control group, measure fill rate and lost sales, add multi-echelon and transfers, a promotion
calendar input, Alembic migrations, authentication and role-based approval limits.

## Phrases to use

* "Forecast error, not demand variability, drives safety stock."
* "Inventory position, not on-hand."
* "Same model on both sides of the comparison."
* "The model explains; the code calculates; a human decides."
