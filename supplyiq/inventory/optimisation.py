"""Inventory mathematics – small, pure, individually tested functions.

The LLM never performs any of these calculations; it only explains results.

Notation
--------
d     mean daily demand (units/day) – taken from the forecast, not history
σ_d   std of daily forecast error (units/day) – from the backtest RMSE
L     mean supplier lead time (days),  σ_L its standard deviation (days)
R     review period (days); protection period P = L + R
z     safety factor = Φ⁻¹(cycle service level)

Safety stock with demand *and* lead-time uncertainty (independent sources)::

    SS = z · sqrt( P · σ_d²  +  d² · σ_L² )

The first term is demand (forecast-error) uncertainty over the protection
period; the second is uncertainty in *when* the order arrives. The review
period adds demand exposure but no lead-time variance. Using forecast-error
σ rather than raw demand σ avoids double-counting predictable variation
(trend, seasonality, weekday effects) that the forecast already explains.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def z_score(service_level: float) -> float:
    if not 0.5 <= service_level < 1.0:
        raise ValueError("service_level must be in [0.5, 1.0)")
    return float(norm.ppf(service_level))


def eoq(annual_demand: float, ordering_cost: float, holding_cost_per_unit_year: float) -> float:
    """Economic Order Quantity = sqrt(2·D·S / H). Returns 0 when there is no demand."""
    if annual_demand <= 0:
        return 0.0
    if ordering_cost < 0 or holding_cost_per_unit_year <= 0:
        raise ValueError("ordering_cost must be >= 0 and holding cost > 0")
    return math.sqrt(2.0 * annual_demand * ordering_cost / holding_cost_per_unit_year)


def total_annual_cost(q: float, annual_demand: float, ordering_cost: float, holding_cost: float) -> float:
    """Ordering + cycle-stock holding cost for order quantity q (used to show the EOQ cost curve)."""
    if q <= 0:
        return float("inf")
    return annual_demand / q * ordering_cost + q / 2 * holding_cost


def safety_stock(service_level: float, sigma_daily: float, lead_time: float, lead_time_std: float = 0.0,
                 mean_daily: float = 0.0, review_period: float = 0.0) -> float:
    """Service-level safety stock combining demand and lead-time variability (see module docstring)."""
    if sigma_daily < 0 or lead_time < 0 or lead_time_std < 0 or review_period < 0:
        raise ValueError("inputs must be non-negative")
    p = lead_time + review_period
    return z_score(service_level) * math.sqrt(p * sigma_daily ** 2 + (mean_daily ** 2) * (lead_time_std ** 2))


def sigma_protection(sigma_daily: float, lead_time: float, lead_time_std: float, mean_daily: float,
                     review_period: float = 0.0) -> float:
    """Std of demand over the protection period."""
    return math.sqrt((lead_time + review_period) * sigma_daily ** 2 + mean_daily ** 2 * lead_time_std ** 2)


def reorder_point(lead_time_demand: float, safety_stock_units: float) -> float:
    """ROP = expected demand during the (lead time + review) period + safety stock."""
    return lead_time_demand + safety_stock_units


def inventory_position(available: float, incoming: float, backorders: float = 0.0) -> float:
    """IP = available (unreserved on-hand) + incoming (open POs) − backorders."""
    return available + incoming - backorders


def standard_normal_loss(z: float) -> float:
    """G(z) = φ(z) − z·(1 − Φ(z)): expected shortage per unit σ."""
    return float(norm.pdf(z) - z * (1 - norm.cdf(z)))


def fill_rate(order_qty: float, sigma_p: float, service_level: float) -> float:
    """Expected unit fill rate (β) = 1 − σ_P·G(z)/Q for an (s, Q) policy."""
    if order_qty <= 0:
        return 1.0 if sigma_p == 0 else 0.0
    esc = sigma_p * standard_normal_loss(z_score(service_level))
    return float(max(0.0, 1.0 - esc / order_qty))


def stockout_probability(inventory_pos: float, expected_demand: float, sigma: float) -> float:
    """P(demand over the protection period exceeds the current inventory position)."""
    if sigma <= 0:
        return float(expected_demand > inventory_pos)
    return float(1.0 - norm.cdf((inventory_pos - expected_demand) / sigma))


def round_order_quantity(qty: float, moq: float = 1, pack_size: float = 1) -> float:
    """Apply the minimum order quantity, then round *up* to whole packs."""
    if qty <= 0:
        return 0.0
    pack_size = max(pack_size, 1)
    q = max(qty, moq)
    return float(math.ceil(q / pack_size - 1e-9) * pack_size)


def shelf_life_cap(qty: float, mean_daily: float, shelf_life_days: float | None, max_share: float = 0.5) -> float:
    """Do not buy more than can be sold within ``max_share`` of the shelf life."""
    if not shelf_life_days or mean_daily <= 0:
        return qty
    return min(qty, mean_daily * shelf_life_days * max_share)


# ---- vectorised versions used by the planner and scenario engine ---------------
def safety_stock_vec(z, sigma_daily, lead_time, lead_time_std, mean_daily, review_period):
    p = np.asarray(lead_time) + np.asarray(review_period)
    return np.asarray(z) * np.sqrt(p * np.asarray(sigma_daily) ** 2 + np.asarray(mean_daily) ** 2 * np.asarray(lead_time_std) ** 2)


def eoq_vec(annual_demand, ordering_cost, holding_cost):
    ad = np.clip(np.asarray(annual_demand, dtype=float), 0, None)
    return np.sqrt(2 * ad * np.asarray(ordering_cost) / np.maximum(np.asarray(holding_cost, dtype=float), 1e-9))


def loss_vec(z):
    z = np.asarray(z, dtype=float)
    return norm.pdf(z) - z * (1 - norm.cdf(z))
