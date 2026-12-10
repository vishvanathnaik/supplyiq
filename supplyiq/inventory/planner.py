"""Builds the SKU × warehouse *planning frame* and computes inventory policies.

``build_planning_frame`` joins master data, inventory, supplier lead-time
statistics, forecasts and ABC-XYZ segments into one row per SKU-warehouse.
``compute_policy`` then applies the formulas in :mod:`optimisation` in a fully
vectorised way. The scenario engine calls ``compute_policy`` repeatedly with
modified parameters, so baseline and scenario numbers are guaranteed to come
from the same code.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import norm

from supplyiq.inventory.optimisation import eoq_vec, loss_vec, safety_stock_vec
from supplyiq.inventory.policies import POLICIES, policy_for

OVERSEAS = {"CN", "VN", "IN"}
EXCESS_COVER_DAYS = 90


@dataclass(frozen=True)
class PlanningParams:
    """Every lever a planner (or a scenario) can change."""

    service_level_override: float | None = None  # None -> segment-specific targets
    holding_rate: float = 0.22  # annual holding cost as share of unit cost
    ordering_cost: float = 85.0  # EUR per purchase order line (EU suppliers)
    overseas_ordering_multiplier: float = 2.1  # freight forwarding / customs admin
    demand_multiplier: float = 1.0  # e.g. 1.2 = +20% demand
    demand_volatility_multiplier: float = 1.0
    lead_time_multiplier: float = 1.0
    lead_time_add_days: float = 0.0
    lead_time_std_multiplier: float = 1.0
    unit_cost_multiplier: float = 1.0
    inventory_multiplier: float = 1.0  # scale current available stock

    def with_(self, **kw) -> "PlanningParams":
        return replace(self, **kw)


def supplier_lead_time_stats(purchase_orders: pd.DataFrame, suppliers: pd.DataFrame, as_of: pd.Timestamp,
                             lookback_days: int = 365, min_receipts: int = 5) -> pd.DataFrame:
    """Empirical lead time (mean, std) per supplier from received POs; falls back to master data."""
    po = purchase_orders.copy()
    po["order_date"] = pd.to_datetime(po["order_date"])
    po["actual_arrival"] = pd.to_datetime(po["actual_arrival"])
    rec = po[(po["status"] == "Received") & po["actual_arrival"].notna()
             & (po["order_date"] > as_of - pd.Timedelta(days=lookback_days))].copy()
    rec["lt"] = (rec["actual_arrival"] - rec["order_date"]).dt.days
    st = rec.groupby("supplier_id")["lt"].agg(lt_mean="mean", lt_std="std", receipts="count")
    out = suppliers.set_index("supplier_id")[["avg_lead_time_days", "lead_time_std_days", "country", "is_active",
                                               "reliability"]].join(st)
    use_emp = out["receipts"].fillna(0) >= min_receipts
    out["lead_time_days"] = np.where(use_emp, out["lt_mean"], out["avg_lead_time_days"])
    out["lead_time_std"] = np.where(use_emp, out["lt_std"].fillna(0), out["lead_time_std_days"])
    out["lead_time_source"] = np.where(use_emp, "PO history (12m)", "supplier master data")
    return out.reset_index()


def build_planning_frame(products: pd.DataFrame, suppliers: pd.DataFrame, inventory: pd.DataFrame,
                         purchase_orders: pd.DataFrame, selection: pd.DataFrame, wh_forecasts: pd.DataFrame,
                         classification: pd.DataFrame, as_of: pd.Timestamp, horizon: int = 90) -> tuple[pd.DataFrame, np.ndarray]:
    """Returns (frame, F) where F[i] is the daily warehouse forecast vector (length ``horizon``) of frame row i."""
    lt = supplier_lead_time_stats(purchase_orders, suppliers, as_of)
    f = inventory.merge(products[["sku_id", "product_name", "category", "unit_cost", "selling_price", "supplier_id",
                                  "min_order_qty", "pack_size", "unit_volume_m3", "shelf_life_days", "lifecycle_status"]],
                        on="sku_id", how="left")
    f = f.merge(lt[["supplier_id", "lead_time_days", "lead_time_std", "lead_time_source", "country", "is_active",
                    "reliability"]].rename(columns={"country": "supplier_country", "is_active": "supplier_active"}),
                on="supplier_id", how="left")
    f = f.merge(classification[["sku_id", "abc_class", "xyz_class", "segment", "cv_weekly"]], on="sku_id", how="left")
    f["segment"] = f["segment"].fillna("CZ")
    f = f.merge(selection[["sku_id", "selected_model", "error_std_daily", "demand_class"]], on="sku_id", how="left")

    sel = wh_forecasts.merge(selection[["sku_id", "selected_model"]], left_on=["sku_id", "model"],
                             right_on=["sku_id", "selected_model"])
    piv = sel.pivot_table(index=["sku_id", "warehouse_id"], columns="horizon_day", values="forecast", aggfunc="sum")
    piv = piv.reindex(columns=range(1, horizon + 1), fill_value=0.0)
    keys = pd.MultiIndex.from_frame(f[["sku_id", "warehouse_id"]])
    F = piv.reindex(keys).fillna(0.0).to_numpy()
    # warehouse share of network (for scaling the network forecast error)
    net = sel.groupby("sku_id")["forecast"].sum()
    whs = sel.groupby(["sku_id", "warehouse_id"])["forecast"].sum()
    share = (whs / whs.index.get_level_values(0).map(net).to_numpy()).reindex(keys).fillna(0.0).to_numpy()
    f["share"] = share
    f["sigma_daily"] = f["error_std_daily"].fillna(0.0) * np.sqrt(share)
    f["mean_daily_fc"] = F.mean(axis=1)
    pol = f["segment"].map(lambda s: policy_for(s))
    f["policy_name"] = [p.name for p in pol]
    f["segment_service_level"] = [p.service_level for p in pol]
    f["review_period_days"] = [p.review_period_days for p in pol]
    f["min_cover_days"] = [p.min_cover_days for p in pol]
    f["planner_review"] = [p.planner_review for p in pol]
    f["overseas"] = f["supplier_country"].isin(OVERSEAS)
    f["on_hand"] = f["available_stock"].clip(lower=0) + f["reserved_stock"]
    f = f.rename(columns={"safety_stock": "legacy_safety_stock"})
    return f.reset_index(drop=True), F


def _cum_at(F: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Cumulative forecast over a (fractional) number of days; beyond the horizon extrapolate at the mean rate."""
    H = F.shape[1]
    cum = np.concatenate([np.zeros((F.shape[0], 1)), np.cumsum(F, axis=1)], axis=1)
    d = np.clip(days, 0, None)
    lo = np.floor(np.minimum(d, H)).astype(int)
    hi = np.minimum(lo + 1, H)
    frac = np.minimum(d, H) - lo
    rows = np.arange(F.shape[0])
    within = cum[rows, lo] + frac * (cum[rows, hi] - cum[rows, lo])
    extra = np.clip(d - H, 0, None) * F.mean(axis=1)
    return within + extra


def compute_policy(frame: pd.DataFrame, F: np.ndarray, params: PlanningParams = PlanningParams()) -> pd.DataFrame:
    """Vectorised safety stock / ROP / EOQ / risk metrics for every SKU-warehouse."""
    p = params
    out = frame.copy()
    Fm = F * p.demand_multiplier
    sl = np.full(len(out), p.service_level_override) if p.service_level_override else out["segment_service_level"].to_numpy()
    z = norm.ppf(sl)
    L = out["lead_time_days"].to_numpy() * p.lead_time_multiplier + p.lead_time_add_days
    sL = out["lead_time_std"].to_numpy() * p.lead_time_std_multiplier
    R = out["review_period_days"].to_numpy()
    P = L + R
    ltd = _cum_at(Fm, P)  # expected demand over the protection period (seasonality-aware)
    d_p = np.where(P > 0, ltd / np.maximum(P, 1e-9), 0)
    mean_daily = Fm.mean(axis=1)
    sigma = out["sigma_daily"].to_numpy() * p.demand_multiplier * p.demand_volatility_multiplier
    cost = out["unit_cost"].to_numpy() * p.unit_cost_multiplier
    hold = cost * p.holding_rate
    S = np.where(out["overseas"], p.ordering_cost * p.overseas_ordering_multiplier, p.ordering_cost)
    annual = mean_daily * 365
    ss = safety_stock_vec(z, sigma, L, sL, d_p, R)
    rop = ltd + ss
    q_eoq = eoq_vec(annual, S, hold)
    q = np.maximum(q_eoq, out["min_cover_days"].to_numpy() * mean_daily)
    # AZ: lot-for-lot -> order roughly the protection-period need instead of EOQ
    lfl = out["segment"].eq("AZ").to_numpy()
    q = np.where(lfl, np.maximum(ltd, 1), q)
    shelf = out["shelf_life_days"].to_numpy(dtype=float)
    q = np.where(np.isfinite(shelf) & (shelf > 0), np.minimum(q, mean_daily * np.nan_to_num(shelf) * 0.5), q)
    moq = out["min_order_qty"].to_numpy(dtype=float)
    pack = np.maximum(out["pack_size"].to_numpy(dtype=float), 1)
    q = np.where(mean_daily > 0, np.ceil(np.maximum(q, moq) / pack - 1e-9) * pack, 0)
    sigma_p = np.sqrt(P * sigma ** 2 + d_p ** 2 * sL ** 2)
    available = out["available_stock"].clip(lower=0).to_numpy() * p.inventory_multiplier
    on_hand = available + out["reserved_stock"].to_numpy()
    ip = available + out["incoming_stock"].to_numpy() - out["backorders"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        so_prob = np.where(sigma_p > 0, 1 - norm.cdf((ip - ltd) / sigma_p), (ltd > ip).astype(float))
        fill = np.where(q > 0, np.clip(1 - sigma_p * loss_vec(z) / q, 0, 1), 1.0)
        cover = np.where(mean_daily > 0, on_hand / np.maximum(mean_daily, 1e-9), np.nan)
    max_level = np.maximum(rop + q, EXCESS_COVER_DAYS * mean_daily)
    excess = np.clip(on_hand - max_level, 0, None)
    avg_inv = ss + q / 2
    out = out.assign(
        service_level=sl, z=z, lead_time_eff=L, lead_time_std_eff=sL, protection_days=P, lead_time_demand=ltd,
        avg_daily_forecast=mean_daily, sigma_daily_eff=sigma, sigma_protection=sigma_p, safety_stock=ss,
        reorder_point=rop, eoq=q_eoq, order_qty=q, order_up_to=rop + q, inventory_position=ip, on_hand_eff=on_hand,
        stockout_probability=so_prob, expected_fill_rate=fill, days_of_cover=cover, excess_units=excess,
        excess_value=excess * cost, inventory_value=on_hand * cost, unit_cost_eff=cost, holding_cost_unit=hold,
        ordering_cost_eff=S, annual_demand=annual, target_avg_inventory=avg_inv, target_inventory_value=avg_inv * cost,
        safety_stock_value=ss * cost, annual_holding_cost=avg_inv * hold,
        annual_ordering_cost=np.where(q > 0, annual / np.maximum(q, 1e-9) * S, 0), annual_procurement=annual * cost,
    )
    return out


def summarise_policy(pol: pd.DataFrame) -> dict:
    """Headline totals used by the scenario comparison and executive overview."""
    w = pol["annual_demand"].clip(lower=0)
    return dict(
        safety_stock_units=float(pol["safety_stock"].sum()),
        safety_stock_value=float(pol["safety_stock_value"].sum()),
        target_inventory_value=float(pol["target_inventory_value"].sum()),
        current_inventory_value=float(pol["inventory_value"].sum()),
        annual_holding_cost=float(pol["annual_holding_cost"].sum()),
        annual_ordering_cost=float(pol["annual_ordering_cost"].sum()),
        annual_procurement_cost=float(pol["annual_procurement"].sum()),
        skus_at_risk=int((pol["stockout_probability"] > 0.5).sum()),
        avg_stockout_probability=float(np.average(pol["stockout_probability"], weights=w) if w.sum() > 0 else 0),
        expected_fill_rate=float(np.average(pol["expected_fill_rate"], weights=w) if w.sum() > 0 else 1),
        weighted_service_level=float(np.average(pol["service_level"], weights=w) if w.sum() > 0 else 0),
        excess_value=float(pol["excess_value"].sum()),
    )


def inventory_ageing(inventory: pd.DataFrame, purchase_orders: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """FIFO ageing: assume stock on hand consists of the most recent receipts.

    Walks back through received POs (newest first) until the on-hand quantity is
    covered; anything not covered by receipts in the data is assigned to >365 days.
    """
    po = purchase_orders[(purchase_orders["status"] == "Received")].copy()
    po["actual_arrival"] = pd.to_datetime(po["actual_arrival"])
    po = po.dropna(subset=["actual_arrival"]).sort_values("actual_arrival", ascending=False)
    receipts = {k: g[["actual_arrival", "order_qty"]].to_numpy() for k, g in po.groupby(["sku_id", "warehouse_id"])}
    buckets = [(0, 30, "0-30"), (31, 60, "31-60"), (61, 90, "61-90"), (91, 180, "91-180"), (181, 365, "181-365"),
               (366, 10 ** 6, ">365")]
    rows = []
    for r in inventory.itertuples():
        remaining = max(float(r.available_stock) + float(r.reserved_stock), 0.0)
        alloc = dict.fromkeys([b[2] for b in buckets], 0.0)
        for arr, qty in receipts.get((r.sku_id, r.warehouse_id), []):
            if remaining <= 0:
                break
            take = min(remaining, float(qty))
            age = (as_of - arr).days
            for lo, hi, lab in buckets:
                if lo <= age <= hi:
                    alloc[lab] += take
            remaining -= take
        alloc[">365"] += remaining
        rows.append(dict(sku_id=r.sku_id, warehouse_id=r.warehouse_id, **alloc))
    return pd.DataFrame(rows)


def list_policies() -> pd.DataFrame:
    return pd.DataFrame([dict(segment=k, **{kk: vv for kk, vv in v.__dict__.items() if kk != "segment"})
                         for k, v in POLICIES.items()])
