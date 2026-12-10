# Case Study – SupplyIQ: Turning Forecast Accuracy into Inventory Decisions

*Portfolio project · Supply-chain analytics · Python, statistics, optimisation, applied AI · Synthetic data*

## Situation
A mid-size European distributor (simulated: 500 SKUs, 3 warehouses, 24 suppliers, ≈ €61m annual spend) plans
inventory with a flat "days of cover" rule. It loses margin to stockouts on long-lead-time imports while holding
stock it doesn't need elsewhere, and planners review every item every week by hand.

## Task
Build a tool that tells planners **what demand to expect, where stockouts will hit, how much to hold, what to order and
when** – and quantify the business trade-offs honestly.

## Actions
1. **Data:** built a reproducible company simulation and a validation layer; reconstructed true demand on 25,822
   stockout days where sales were censored.
2. **Forecasting:** profiled every SKU, backtested only suitable models (from naive to SARIMA, Croston/TSB and a global
   Random Forest) with leakage-tested rolling origins, and selected per SKU with a bias guard and parsimony rule.
3. **Inventory:** ABC-XYZ segmentation with nine differentiated policies; safety stock from forecast error **and**
   measured supplier lead-time variability; EOQ with MOQ, pack, shelf-life and capacity constraints.
4. **Decisions:** an exception list (expedite / order / monitor) with supplier choice, dates, costs and a one-line
   rationale; what-if scenarios; a business case with measured vs modelled labels.
5. **AI:** a Claude-based assistant that calls 11 analytical tools, is grounding-checked, works without a key, and
   can only *propose* orders for named human approval.
6. **Quality:** 118 automated tests, PostgreSQL verified, every UI page verified in a headless browser.

## Results (synthetic)
* Forecast accuracy **66.7% vs 54.5%** naive (forecast value added 27%), bias −2.7%.
* **143** locations flagged above 50% stockout risk; **104** expedites identified.
* Safety stock re-allocated to where uncertainty is: overseas €0.36m → €1.47m, EU roughly flat.
* Modelled: ≈ €1.3m/yr stockout margin protected for ≈ €0.36m/yr extra holding cost; net ≈ €0.56m/yr after a 60%
  realisation haircut.

## What I learned
* The biggest lever was not a fancier model but **using the right uncertainty**: forecast error and measured lead-time
  variability.
* Good analysis can recommend spending more – the job is to make the trade-off visible.
* AI is most useful as an interface to trustworthy analytics, with guardrails a risk manager would accept.

## Skills demonstrated
Demand planning · inventory optimisation · statistics & time series · machine learning · data quality · SQL/ORM ·
API design · dashboard UX · business-case building · responsible AI · testing · documentation.

![Executive overview](screenshots/01_executive_overview.png)
