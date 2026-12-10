"""Replenishment recommendations: what to order, from whom, how much and when.

For each SKU-warehouse:

1. **Project** on-hand stock day by day: today's physical stock + scheduled PO
   receipts − daily forecast. The first day it drops below zero is the
   *expected stockout date*.
2. **Order trigger** – the first day the projected inventory position falls to
   the reorder point is the *recommended order date* (today if already below).
3. **Quantity** – max(policy lot size, order-up-to level − inventory position),
   then MOQ and pack-size rounding (shelf life already capped in the policy).
4. **Supplier** – among active approved suppliers: if the stockout cannot be
   prevented with the primary supplier's lead time, prefer the fastest supplier;
   otherwise the lowest risk-adjusted unit cost.
5. **Urgency** – Critical (stockout before a normal order could arrive),
   High (at/below reorder point now), Medium (order due within 14 days), Low.
6. **Warehouse capacity** – if planned receipts exceed free capacity, non-critical
   orders are cut back to the minimum quantity, lowest priority first.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

URGENCY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
DELAYED_PO_ASSUMED_DAYS = 5  # overdue POs: assume they arrive within this many days


def scheduled_receipts(purchase_orders: pd.DataFrame, as_of: pd.Timestamp, horizon: int) -> dict:
    """{(sku, wh): array(horizon)} of open PO quantities by expected arrival day (1-based offset)."""
    po = purchase_orders[purchase_orders["status"].isin(["In Transit", "Delayed"])].copy()
    po["expected_arrival"] = pd.to_datetime(po["expected_arrival"])
    off = (po["expected_arrival"] - as_of).dt.days
    off = np.where(po["status"] == "Delayed", np.maximum(off, DELAYED_PO_ASSUMED_DAYS), off)
    po["offset"] = np.clip(off, 1, horizon)
    out: dict = {}
    for r in po.itertuples():
        arr = out.setdefault((r.sku_id, r.warehouse_id), np.zeros(horizon))
        arr[int(r.offset) - 1] += r.order_qty
    return out


def project_inventory(on_hand: float, receipts: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """End-of-day projected on-hand for each future day (can go negative = unmet demand)."""
    return on_hand + np.cumsum(receipts) - np.cumsum(forecast)


def first_crossing(series: np.ndarray, threshold: float) -> int | None:
    idx = np.flatnonzero(series < threshold)
    return int(idx[0]) if len(idx) else None


def choose_supplier(options: pd.DataFrame, need_fast: bool, z: float = 1.65) -> tuple[pd.Series, str]:
    """``options`` = approved supplier rows (with lead_time_days, lead_time_std, reliability, unit_purchase_cost, active)."""
    act = options[options["supplier_active"].astype(bool)]
    if act.empty:
        return options.iloc[0], "No active supplier available – primary supplier is on hold; escalate to purchasing."
    act = act.assign(eff_lt=act["lead_time_days"] + z * act["lead_time_std"],
                     risk_cost=act["unit_purchase_cost"] * (1 + 0.5 * (1 - act["reliability"])))
    if need_fast and len(act) > 1:
        best = act.sort_values(["eff_lt", "risk_cost"]).iloc[0]
        return best, f"Fastest reliable supplier (effective lead time {best.eff_lt:.0f} d) chosen to limit stockout."
    best = act.sort_values(["risk_cost", "eff_lt"]).iloc[0]
    reason = "Lowest risk-adjusted unit cost" if len(act) > 1 else "Only approved active supplier"
    if not bool(options.loc[options["is_primary"].astype(bool), "supplier_active"].all()):
        reason = "Primary supplier on hold – switched to approved alternate"
    return best, f"{reason} (EUR {best.unit_purchase_cost:.2f}/unit, reliability {best.reliability:.0%})."


def generate_recommendations(policy: pd.DataFrame, F: np.ndarray, supplier_products: pd.DataFrame,
                             suppliers: pd.DataFrame, purchase_orders: pd.DataFrame, warehouses: pd.DataFrame,
                             as_of: pd.Timestamp, supplier_lt: pd.DataFrame | None = None,
                             monitor_window_days: int = 14) -> pd.DataFrame:
    horizon = F.shape[1]
    rec_sched = scheduled_receipts(purchase_orders, as_of, horizon)
    sup = suppliers.set_index("supplier_id")
    lt_tab = supplier_lt.set_index("supplier_id") if supplier_lt is not None else None
    sp = supplier_products.copy()
    sp["supplier_active"] = sp["supplier_id"].map(sup["is_active"])
    sp["reliability"] = sp["supplier_id"].map(sup["reliability"])
    if lt_tab is not None:  # use empirical lead time where available
        sp["lead_time_days"] = sp["supplier_id"].map(lt_tab["lead_time_days"]).fillna(sp["lead_time_days"])
        sp["lead_time_std"] = sp["supplier_id"].map(lt_tab["lead_time_std"]).fillna(sp["lead_time_std_days"])
    else:
        sp["lead_time_std"] = sp["lead_time_std_days"]
    sp_by_sku = {k: g for k, g in sp.groupby("sku_id")}

    rows = []
    for i, r in enumerate(policy.itertuples()):
        fc = F[i] * 1.0
        receipts = rec_sched.get((r.sku_id, r.warehouse_id), np.zeros(horizon))
        proj_oh = project_inventory(r.on_hand_eff - r.reserved_stock, receipts, fc)  # free stock trajectory
        proj_ip = r.inventory_position - np.cumsum(fc)  # IP only falls with demand (receipts already counted)
        so_day = first_crossing(proj_oh, 0.0)
        trig_day = 0 if r.inventory_position <= r.reorder_point else first_crossing(proj_ip, r.reorder_point)
        stockout_date = as_of + pd.Timedelta(days=so_day + 1) if so_day is not None else None
        options = sp_by_sku.get(r.sku_id)
        lt_primary = r.lead_time_eff
        need_fast = so_day is not None and (so_day + 1) < lt_primary
        if options is not None:
            chosen, sreason = choose_supplier(options, need_fast)
            sup_id, unit_cost = chosen.supplier_id, float(chosen.unit_purchase_cost) * (r.unit_cost_eff / r.unit_cost)
            lt_use, moq, pack = float(chosen.lead_time_days), float(chosen.min_order_qty), float(chosen.pack_size)
        else:
            sup_id, unit_cost, sreason = r.supplier_id, r.unit_cost_eff, "Primary supplier (no approved list)."
            lt_use, moq, pack = lt_primary, float(r.min_order_qty), float(r.pack_size)

        notes = []
        if r.avg_daily_forecast <= 0 and r.inventory_position > 0:
            action, urgency, qty = "NO_ACTION", "Low", 0.0
        elif trig_day is not None and trig_day == 0:
            raw = max(r.order_qty, r.order_up_to - r.inventory_position)
            qty = _round(raw, moq, pack)
            if raw < moq:
                notes.append(f"raised to MOQ {moq:g}")
            urgency = "Critical" if need_fast else "High"
            action = "EXPEDITE" if need_fast else "ORDER"
        elif trig_day is not None and trig_day <= monitor_window_days:
            action, urgency = "MONITOR", "Medium"
            qty = _round(max(r.order_qty, r.order_up_to - (r.inventory_position - fc[:trig_day + 1].sum())), moq, pack)
        else:
            action, urgency, qty = "NO_ACTION", "Low", 0.0
        if r.lifecycle_status == "Phase-out" and action in ("ORDER", "MONITOR"):
            qty = _round(max(r.lead_time_demand - r.inventory_position, 0), moq, pack)
            notes.append("phase-out SKU: cover lead-time demand only")
            if qty == 0:
                action, urgency = "NO_ACTION", "Low"
        if r.planner_review and qty > 0:
            notes.append("AZ segment: planner approval required")
        order_date = as_of + pd.Timedelta(days=int(trig_day)) if (trig_day is not None and qty > 0) else None
        arrival = order_date + pd.Timedelta(days=int(math.ceil(lt_use))) if order_date is not None else None
        after = r.inventory_position + qty - (fc[: int(math.ceil(lt_use))].sum() if qty > 0 else 0)
        rationale = _rationale(r, action, so_day, trig_day, qty)
        rows.append(dict(sku_id=r.sku_id, warehouse_id=r.warehouse_id, action=action, urgency=urgency,
                         recommended_qty=qty, recommended_order_date=order_date.date() if order_date is not None else None,
                         expected_stockout_date=stockout_date.date() if stockout_date is not None else None,
                         expected_arrival_date=arrival.date() if arrival is not None else None,
                         supplier_id=sup_id, supplier_reason=sreason, unit_cost=round(unit_cost, 2),
                         estimated_cost=round(qty * unit_cost, 2), inventory_position=r.inventory_position,
                         projected_inventory_after=after, constraint_notes="; ".join(notes), rationale=rationale,
                         abc_class=r.abc_class, unit_volume_m3=r.unit_volume_m3, order_qty_policy=r.order_qty,
                         min_needed=max(r.order_up_to - r.inventory_position, 0), moq=moq, pack=pack))
    rec = pd.DataFrame(rows)
    rec = apply_capacity_constraint(rec, policy, warehouses)
    return rec.drop(columns=["abc_class", "unit_volume_m3", "order_qty_policy", "min_needed", "moq", "pack"])


def _round(q: float, moq: float, pack: float) -> float:
    if q <= 0:
        return 0.0
    pack = max(pack, 1.0)
    return float(math.ceil(max(q, moq) / pack - 1e-9) * pack)


def _rationale(r, action: str, so_day, trig_day, qty) -> str:
    base = (f"IP {r.inventory_position:,.0f} vs ROP {r.reorder_point:,.0f} (SS {r.safety_stock:,.0f} @ "
            f"{r.service_level:.0%} service, lead time {r.lead_time_eff:.0f}±{r.lead_time_std_eff:.0f} d, "
            f"forecast {r.avg_daily_forecast:,.1f}/day).")
    if action == "EXPEDITE":
        return f"Projected stockout in {so_day + 1} days – before a standard order can arrive. " + base
    if action == "ORDER":
        return "Inventory position at/below reorder point – order now. " + base
    if action == "MONITOR":
        return f"Reorder point reached in ~{trig_day} days. " + base
    return "Stock sufficient for the planning horizon. " + base


def apply_capacity_constraint(rec: pd.DataFrame, policy: pd.DataFrame, warehouses: pd.DataFrame,
                              utilisation_cap: float = 0.95) -> pd.DataFrame:
    """Reduce non-critical order quantities when receipts would exceed warehouse capacity."""
    rec = rec.copy()
    vol_now = (policy["on_hand_eff"] + policy["incoming_stock"]) * policy["unit_volume_m3"]
    used = vol_now.groupby(policy["warehouse_id"]).sum()
    cap = warehouses.set_index("warehouse_id")["capacity_m3"]
    for wh, g in rec[rec["recommended_qty"] > 0].groupby("warehouse_id"):
        free = cap.get(wh, np.inf) * utilisation_cap - used.get(wh, 0.0)
        need = (g["recommended_qty"] * g["unit_volume_m3"]).sum()
        if need <= free:
            continue
        order = g.assign(pri=g["urgency"].map(URGENCY_ORDER), abc=g["abc_class"]).sort_values(["pri", "abc"],
                                                                                              ascending=[False, False])
        for idx, r in order.iterrows():
            if need <= free:
                break
            if r["urgency"] == "Critical":
                continue
            new_q = _round(r["min_needed"], r["moq"], r["pack"])
            if new_q < r["recommended_qty"]:
                need -= (r["recommended_qty"] - new_q) * r["unit_volume_m3"]
                rec.at[idx, "recommended_qty"] = new_q
                rec.at[idx, "estimated_cost"] = round(new_q * r["unit_cost"], 2)
                note = rec.at[idx, "constraint_notes"]
                rec.at[idx, "constraint_notes"] = (note + "; " if note else "") + f"reduced for {wh} capacity"
    return rec
