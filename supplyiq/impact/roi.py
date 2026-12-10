"""Business impact & ROI – transparent, assumption-driven, clearly labelled as *modelled*.

Nothing here is a measured saving. Every number is the difference between two
calculations on the synthetic dataset:

* **Legacy process** – the rule the simulated company actually used: a flat
  "N days of cover" safety stock based on a trailing sales average, and a
  seasonal-naive style forecast.
* **SupplyIQ policy** – validated model selection + segment service levels +
  forecast-error-based safety stock.

Benefits are computed one by one so each can be explained and challenged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class ROIAssumptions:
    holding_rate: float = 0.22
    gross_margin_on_lost_sales: float = 0.35  # margin lost per unit of unmet demand
    planner_hourly_cost: float = 55.0  # EUR, fully loaded
    minutes_per_sku_review_legacy: float = 6.0  # manual weekly review of every SKU-warehouse
    exception_share_supplyiq: float = 0.25  # only exceptions need manual review
    minutes_per_exception: float = 8.0
    reviews_per_year: int = 52
    implementation_cost: float = 150_000.0  # one-off (data integration, rollout)
    annual_running_cost: float = 40_000.0  # hosting, API usage, maintenance
    realisation_factor: float = 0.6  # share of modelled benefit expected to be realised in practice


def forecast_error_benefit(selection: pd.DataFrame) -> dict:
    """Volume-weighted WAPE of the selected model vs. the baseline (measured on the synthetic backtest)."""
    s = selection.dropna(subset=["wape_selected", "wape_baseline"])
    w = s["mae_selected"].fillna(0) / s["wape_selected"].replace(0, np.nan)  # ≈ mean actual per day
    w = w.fillna(0)
    sel = float(np.average(s["wape_selected"], weights=w)) if w.sum() > 0 else None
    base = float(np.average(s["wape_baseline"], weights=w)) if w.sum() > 0 else None
    return dict(wape_baseline=base, wape_selected=sel,
                relative_reduction=(base - sel) / base if base else None)


def safety_stock_comparison(policy: pd.DataFrame) -> dict:
    legacy_val = float((policy["legacy_safety_stock"] * policy["unit_cost"]).sum())
    new_val = float(policy["safety_stock_value"].sum())
    return dict(legacy_ss_value=legacy_val, supplyiq_ss_value=new_val, delta=new_val - legacy_val)


def baseline_sigma_ratio(backtest: pd.DataFrame, selection: pd.DataFrame) -> pd.Series:
    """Per SKU: RMSE of the baseline model / RMSE of the selected model (pooled over backtest folds)."""
    bt = backtest.merge(selection[["sku_id", "selected_model", "baseline_model"]], on="sku_id")
    def rm(rows):
        g = rows.groupby("sku_id")[["sq_error_sum", "n_obs"]].sum()
        return np.sqrt(g["sq_error_sum"] / g["n_obs"])
    r_sel = rm(bt[bt["model"] == bt["selected_model"]])
    r_base = rm(bt[bt["model"] == bt["baseline_model"]])
    return (r_base / r_sel.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.2, 5.0)


def compute_roi(policy: pd.DataFrame, selection: pd.DataFrame, backtest: pd.DataFrame | None = None,
                measured_lost_margin: float | None = None, a: ROIAssumptions = ROIAssumptions()) -> dict:
    """Return benefit lines (baseline, proposed, annual EUR value, type, explanation) plus an ROI summary.

    Positive ``annual_value_eur`` = benefit, negative = additional cost. Costs are never hidden.
    """
    lines = []
    fe = forecast_error_benefit(selection)
    lines.append(dict(benefit="Forecast error (WAPE, volume-weighted)", unit="%",
                      baseline=fe["wape_baseline"], proposed=fe["wape_selected"],
                      annual_value_eur=None, type="Measured (synthetic backtest)",
                      explanation="Pooled rolling-origin backtest WAPE of the selected model vs. the naive baseline. "
                                  "Measured – but on synthetic data, not on a real business."))

    # 1. value of better forecasting alone: safety stock at the SAME service targets with baseline vs selected error
    if backtest is not None and len(backtest):
        ratio = policy["sku_id"].map(baseline_sigma_ratio(backtest, selection)).fillna(1.0).to_numpy()
        P = policy["protection_days"].to_numpy()
        d_p = policy["lead_time_demand"].to_numpy() / np.maximum(P, 1e-9)
        sig_b = policy["sigma_daily_eff"].to_numpy() * ratio
        ss_b = policy["z"].to_numpy() * np.sqrt(P * sig_b ** 2 + d_p ** 2 * policy["lead_time_std_eff"].to_numpy() ** 2)
        ss_val_b = float((ss_b * policy["unit_cost_eff"]).sum())
        ss_val_s = float(policy["safety_stock_value"].sum())
        lines.append(dict(benefit="Safety stock at equal service (forecast-accuracy effect)", unit="EUR",
                          baseline=ss_val_b, proposed=ss_val_s,
                          annual_value_eur=None, type="Modelled (memo – not added to total)",
                          explanation="Same service targets and lead times; only the forecast error changes (baseline "
                                      "model RMSE vs selected model RMSE from the backtest). Worth "
                                      f"EUR {(ss_val_b - ss_val_s) * a.holding_rate:,.0f}/yr in holding cost, but this "
                                      "is already inside the working-capital line below, so it is not counted twice."))

    # 2. working capital of the full SupplyIQ policy vs today's stock (can be an *investment*)
    current = float(policy["inventory_value"].sum())
    target = float(policy["target_inventory_value"].sum())
    lines.append(dict(benefit="Working capital in inventory (policy change)", unit="EUR", baseline=current,
                      proposed=target, annual_value_eur=(current - target) * a.holding_rate, type="Modelled",
                      explanation="Current on-hand value vs modelled steady-state average inventory (safety stock + "
                                  "half the order quantity). Negative annual value = extra holding cost of the higher "
                                  "protection SupplyIQ recommends (mainly lead-time variability of overseas suppliers)."))

    # 3. stockout exposure
    exp_short_legacy, exp_short_new = _expected_shortage(policy)
    margin_per_unit = (policy["selling_price"] - policy["unit_cost"]).clip(lower=0).to_numpy()
    lost_model_legacy = float((exp_short_legacy * margin_per_unit).sum())
    lost_new = float((exp_short_new * margin_per_unit).sum())
    # Like-for-like: both sides come from the same normal-loss model. The measured figure from the (synthetic)
    # history is used only as a calibration check of that model, never mixed into the value calculation.
    calib = ""
    if measured_lost_margin is not None and measured_lost_margin > 0:
        calib = (f" Calibration: the model's legacy estimate is {lost_model_legacy / measured_lost_margin:.0%} of the "
                 f"EUR {measured_lost_margin:,.0f} actually recorded as unfilled demand in the last 12 months of "
                 "synthetic history.")
    lines.append(dict(benefit="Stockout exposure (lost gross margin)", unit="EUR/yr", baseline=lost_model_legacy,
                      proposed=lost_new, annual_value_eur=lost_model_legacy - lost_new,
                      type="Modelled (calibrated to synthetic history)" if calib else "Modelled",
                      explanation="Expected units short per year (cycles × σ × normal loss function) valued at gross "
                                  "margin, for the legacy safety stock vs the SupplyIQ safety stock – same model on "
                                  "both sides. Assumes the policy is executed as recommended." + calib))
    # 4. planner effort
    n = len(policy)
    legacy_hours = n * a.minutes_per_sku_review_legacy * a.reviews_per_year / 60
    new_hours = n * a.exception_share_supplyiq * a.minutes_per_exception * a.reviews_per_year / 60
    lines.append(dict(benefit="Manual planning effort", unit="hours/yr", baseline=legacy_hours, proposed=new_hours,
                      annual_value_eur=(legacy_hours - new_hours) * a.planner_hourly_cost, type="Assumption-based",
                      explanation=f"{n} SKU-warehouses reviewed weekly at {a.minutes_per_sku_review_legacy:g} min vs. "
                                  f"exception-only review of {a.exception_share_supplyiq:.0%} at "
                                  f"{a.minutes_per_exception:g} min. Freed time is capacity, not necessarily cash."))
    df = pd.DataFrame(lines)
    vals = df["annual_value_eur"].dropna()
    gross_benefit = float(vals[vals > 0].sum())
    gross_cost = float(-vals[vals < 0].sum())
    realised = gross_benefit * a.realisation_factor - gross_cost
    net = realised - a.annual_running_cost
    payback = a.implementation_cost / net * 12 if net > 0 else None
    roi3 = (3 * net - a.implementation_cost) / a.implementation_cost if a.implementation_cost else None
    return dict(lines=df, gross_annual_benefit=gross_benefit, additional_annual_cost=gross_cost,
                realised_annual_benefit=realised, net_annual_benefit=net,
                working_capital_change=target - current, payback_months=payback, roi_3yr=roi3, assumptions=asdict(a))


def _expected_shortage(policy: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    from supplyiq.inventory.optimisation import loss_vec

    sp = policy["sigma_protection"].to_numpy()
    q = np.maximum(policy["order_qty"].to_numpy(), 1)
    cycles = policy["annual_demand"].to_numpy() / q
    z_new = np.where(sp > 0, policy["safety_stock"].to_numpy() / np.maximum(sp, 1e-9), 5)
    z_leg = np.where(sp > 0, policy["legacy_safety_stock"].to_numpy() / np.maximum(sp, 1e-9), 5)
    return cycles * sp * loss_vec(z_leg), cycles * sp * loss_vec(z_new)
