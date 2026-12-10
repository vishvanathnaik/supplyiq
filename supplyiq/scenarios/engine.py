"""What-if scenario engine.

A scenario is a :class:`PlanningParams` object. The engine re-runs the exact
same vectorised policy calculation used for live planning, so the baseline in a
comparison is identical to what the Inventory pages show.

Impact metrics per scenario:
* required safety stock (units, value) and target average inventory (working capital)
* annual holding, ordering and procurement cost
* stockout risk on *current* stock (share of SKU-warehouses with > 50% probability
  of running out before replenishment can arrive) and demand-weighted probability
* expected fill rate and the weighted service level target
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from supplyiq.inventory.planner import PlanningParams, compute_policy, summarise_policy

PRESET_DESCRIPTIONS = {
    "Baseline": "Current forecast, segment service levels, empirical lead times, today's costs.",
    "Demand surge": "+25% demand across the range with 30% more volatility (e.g. competitor exit or heatwave).",
    "Supplier disruption": "Lead times +50% and lead-time variability doubled (e.g. port congestion, Red Sea rerouting).",
    "Cost inflation": "Purchase prices +12%, holding rate 22%→27% (higher interest rates), ordering cost +20%.",
    "Service level 99%": "Uniform 99% cycle service level – shows the cost of near-perfect availability.",
}


def preset_scenarios(base: PlanningParams = PlanningParams()) -> dict[str, PlanningParams]:
    return {
        "Baseline": base,
        "Demand surge": base.with_(demand_multiplier=1.25, demand_volatility_multiplier=1.3),
        "Supplier disruption": base.with_(lead_time_multiplier=1.5, lead_time_std_multiplier=2.0),
        "Cost inflation": base.with_(unit_cost_multiplier=1.12, holding_rate=base.holding_rate + 0.05,
                                     ordering_cost=base.ordering_cost * 1.2),
        "Service level 99%": base.with_(service_level_override=0.99),
    }


def run_scenario(frame: pd.DataFrame, F: np.ndarray, params: PlanningParams, mask: np.ndarray | None = None) -> dict:
    pol = compute_policy(frame, F, params)
    if mask is not None:
        pol = pol[mask]
    s = summarise_policy(pol)
    s["working_capital"] = s["target_inventory_value"]
    s["total_inventory_cost"] = s["annual_holding_cost"] + s["annual_ordering_cost"]
    s["stockout_risk_share"] = float((pol["stockout_probability"] > 0.5).mean()) if len(pol) else 0.0
    return s


def compare_scenarios(frame: pd.DataFrame, F: np.ndarray, scenarios: dict[str, PlanningParams],
                      mask: np.ndarray | None = None) -> pd.DataFrame:
    """Side-by-side comparison; deltas are vs. the first scenario (baseline)."""
    rows = []
    for name, p in scenarios.items():
        r = run_scenario(frame, F, p, mask)
        r["scenario"] = name
        rows.append(r)
    df = pd.DataFrame(rows).set_index("scenario")
    base = df.iloc[0]
    for col in ["safety_stock_value", "working_capital", "annual_holding_cost", "annual_ordering_cost",
                "annual_procurement_cost", "total_inventory_cost"]:
        df[f"{col}_delta_pct"] = (df[col] / base[col] - 1) if base[col] else np.nan
    return df


def service_level_curve(frame: pd.DataFrame, F: np.ndarray, base: PlanningParams = PlanningParams(),
                        levels=(0.85, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99, 0.995), mask=None) -> pd.DataFrame:
    """Trade-off curve: uniform service-level target vs. safety stock, inventory investment and holding cost."""
    rows = []
    for sl in levels:
        r = run_scenario(frame, F, base.with_(service_level_override=sl), mask)
        rows.append(dict(service_level=sl, safety_stock_value=r["safety_stock_value"],
                         working_capital=r["working_capital"], annual_holding_cost=r["annual_holding_cost"],
                         expected_fill_rate=r["expected_fill_rate"], stockout_risk_per_cycle=1 - sl))
    return pd.DataFrame(rows)


def explain_assumptions(params: PlanningParams) -> list[str]:
    """Plain-language list of what differs from the default parameters."""
    default = asdict(PlanningParams())
    out = []
    labels = {
        "service_level_override": "Service level target", "holding_rate": "Holding cost rate",
        "ordering_cost": "Ordering cost per PO (EUR)", "demand_multiplier": "Demand level",
        "demand_volatility_multiplier": "Demand volatility", "lead_time_multiplier": "Lead time",
        "lead_time_add_days": "Additional lead time (days)", "lead_time_std_multiplier": "Lead-time variability",
        "unit_cost_multiplier": "Unit purchase cost", "inventory_multiplier": "Available inventory",
    }
    for k, v in asdict(params).items():
        if v != default[k]:
            if k.endswith("multiplier"):
                out.append(f"{labels.get(k, k)}: {v - 1:+.0%}")
            elif k == "service_level_override":
                out.append(f"{labels[k]}: {v:.1%} for all SKUs")
            elif k == "holding_rate":
                out.append(f"{labels[k]}: {v:.0%} of unit cost per year")
            else:
                out.append(f"{labels.get(k, k)}: {v:g}")
    return out or ["No changes vs. baseline assumptions."]
