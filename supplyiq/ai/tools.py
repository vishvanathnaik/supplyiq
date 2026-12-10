"""Analytical tools exposed to the AI planning assistant.

Design rules:
* Every tool is a plain Python function over the validated planning data.
  All metrics are computed **here**, never by the language model.
* Results are structured dicts with a small, bounded number of rows so that
  the LLM context stays small and every figure can be traced to a source.
* The only *write* tool, ``propose_purchase_order``, creates a PENDING approval
  request. It cannot change purchase orders or inventory – a human must
  approve it on the Replenishment page or via the API.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from supplyiq.inventory.planner import PlanningParams
from supplyiq.scenarios.engine import compare_scenarios
from supplyiq.services import analytics as an

MAX_ROWS = 15
SKU_RE = re.compile(r"\bSKU-\d{5}\b", re.I)
WAREHOUSES = {"WH-NL", "WH-DE", "WH-FR"}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., dict]
    writes: bool = False

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description,
                "input_schema": {"type": "object", "properties": self.parameters,
                                 "required": [k for k, v in self.parameters.items() if v.get("required_")] or [],
                                 "additionalProperties": False}}


def _clean_schema(props: dict) -> dict:
    return {k: {kk: vv for kk, vv in v.items() if kk != "required_"} for k, v in props.items()}


def _records(df: pd.DataFrame, cols: list[str], limit: int = MAX_ROWS) -> list[dict]:
    out = df[cols].head(limit).copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.date.astype(str)
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(3)
    return json.loads(out.to_json(orient="records", date_format="iso"))


def _bounded_int(v, lo, hi, default):
    try:
        return int(min(max(int(v), lo), hi))
    except (TypeError, ValueError):
        return default


def _filter(df: pd.DataFrame, warehouse_id=None, category=None) -> pd.DataFrame:
    if warehouse_id:
        df = df[df["warehouse_id"] == str(warehouse_id).upper()]
    if category:
        df = df[df["category"].str.lower() == str(category).lower()]
    return df


# ---------------------------------------------------------------------------
# tool implementations
# ---------------------------------------------------------------------------
def get_kpi_summary(ctx) -> dict:
    k = an.executive_kpis(ctx)
    k["as_of"] = str(k["as_of"])
    return {"kpis": k, "source": "inventory_policy, replenishment_recommendations, backtest_results"}


def get_stockout_risk(ctx, limit: int = 10, warehouse_id: str | None = None, category: str | None = None) -> dict:
    limit = _bounded_int(limit, 1, MAX_ROWS, 10)
    pol = _filter(ctx.policy, warehouse_id, category)
    rec = ctx.recommendations[["sku_id", "warehouse_id", "expected_stockout_date", "action", "urgency"]]
    df = pol.merge(rec, on=["sku_id", "warehouse_id"], how="left")
    df = df.assign(daily_value=df["avg_daily_forecast"] * df["unit_cost"]).sort_values(
        ["stockout_probability", "daily_value"], ascending=False)
    at_risk = df[df["stockout_probability"] > 0.5]
    return {"n_at_risk_over_50pct": int(len(at_risk)), "n_evaluated": int(len(df)),
            "definition": "Probability that demand during lead time + review period exceeds the current inventory "
                          "position (normal approximation using backtested forecast error).",
            "top": _records(df, ["sku_id", "warehouse_id", "product_name", "category", "abc_class",
                                 "stockout_probability", "inventory_position", "reorder_point", "days_of_cover",
                                 "expected_stockout_date", "action"], limit)}


def get_replenishment_due(ctx, days: int = 7, warehouse_id: str | None = None, limit: int = 15) -> dict:
    days = _bounded_int(days, 0, 90, 7)
    limit = _bounded_int(limit, 1, MAX_ROWS, 15)
    rec = _filter(ctx.recommendations, warehouse_id)
    od = pd.to_datetime(rec["recommended_order_date"])
    due = rec[(rec["recommended_qty"] > 0) & (od <= ctx.as_of + pd.Timedelta(days=days))].copy()
    due["urg"] = due["urgency"].map({"Critical": 0, "High": 1, "Medium": 2, "Low": 3})
    due = due.sort_values(["urg", "estimated_cost"], ascending=[True, False])
    return {"window_days": days, "as_of": str(ctx.as_of.date()), "n_lines": int(len(due)),
            "total_estimated_cost_eur": round(float(due["estimated_cost"].sum()), 2),
            "by_urgency": due["urgency"].value_counts().to_dict(),
            "lines": _records(due, ["sku_id", "warehouse_id", "product_name", "action", "urgency", "recommended_qty",
                                    "recommended_order_date", "supplier_name", "estimated_cost",
                                    "expected_stockout_date", "constraint_notes"], limit)}


def explain_forecast(ctx, sku_id: str) -> dict:
    sku_id = str(sku_id).upper()
    sel = ctx.selection[ctx.selection["sku_id"] == sku_id]
    if sel.empty:
        return {"error": f"No forecast available for {sku_id}. Known SKUs look like SKU-10001."}
    s = sel.iloc[0]
    hist = ctx.demand_history(sku_id)
    daily = hist.groupby("date").agg(units_sold=("units_sold", "sum"), promo=("promo_flag", "max"),
                                     stockout=("stockout_flag", "max"))
    fc = ctx.forecasts[(ctx.forecasts["sku_id"] == sku_id) & (ctx.forecasts["warehouse_id"] == "ALL")
                       & (ctx.forecasts["model"] == s["selected_model"])].sort_values("date")
    last28 = daily["units_sold"].iloc[-28:]
    next28 = fc["forecast"].iloc[:28]
    same_last_year = daily.loc[(daily.index > ctx.as_of - pd.Timedelta(days=365)) &
                               (daily.index <= ctx.as_of - pd.Timedelta(days=337)), "units_sold"]
    drivers = []
    change = (next28.sum() / last28.sum() - 1) if last28.sum() > 0 else None
    if s["annual_seasonality"]:
        drivers.append("Annual seasonality detected: the forecast applies a week-of-year seasonal index learned from "
                       "previous years.")
        if len(same_last_year) and last28.sum() > 0:
            drivers.append(f"Same 4 weeks last year sold {same_last_year.sum():.0f} units vs {last28.sum():.0f} in the "
                           "last 4 weeks.")
    if s["has_trend"]:
        drivers.append(f"Statistically significant trend of {s['trend_slope_pct']:+.0%} per year.")
    promo_days = int(daily["promo"].iloc[-28:].sum())
    if promo_days:
        drivers.append(f"{promo_days} of the last 28 days were on promotion – the forecast assumes no promotion, so it "
                       "can be lower than recent sales.")
    so_days = int(daily["stockout"].iloc[-28:].sum())
    if so_days:
        drivers.append(f"{so_days} stockout days in the last 28 days: sales were capped by availability, so demand was "
                       "reconstructed from the order book / trailing average.")
    if not drivers:
        drivers.append("No trend or annual seasonality detected – the forecast mainly reflects the recent demand level "
                       "and weekday pattern.")
    return {"sku_id": sku_id, "product_name": ctx.products.set_index("sku_id").at[sku_id, "product_name"],
            "selected_model": s["selected_model"], "selection_reason": s["selection_reason"],
            "demand_class": s["demand_class"], "backtest_wape": s["wape_selected"], "baseline_wape": s["wape_baseline"],
            "last_28d_units_sold": round(float(last28.sum()), 1), "next_28d_forecast": round(float(next28.sum()), 1),
            "change_pct": None if change is None else round(float(change), 4),
            "next_28d_80pct_interval": [round(float(fc["lower_80"].iloc[:28].sum()), 1),
                                        round(float(fc["upper_80"].iloc[:28].sum()), 1)],
            "drivers": drivers}


def get_forecast_changes(ctx, direction: str = "increase", limit: int = 10) -> dict:
    limit = _bounded_int(limit, 1, MAX_ROWS, 10)
    pol = ctx.policy.groupby(["sku_id", "product_name", "category"], as_index=False)["avg_daily_forecast"].sum()
    start = (ctx.as_of - pd.Timedelta(days=27)).date().isoformat()
    recent = an.db.read_sql("SELECT sku_id, SUM(COALESCE(units_ordered, units_sold)) / 28.0 AS recent_daily "
                            "FROM demand_history WHERE date >= :s GROUP BY sku_id", {"s": start})
    fc30 = ctx.forecasts[(ctx.forecasts["warehouse_id"] == "ALL") & (ctx.forecasts["horizon_day"] <= 28)]
    fc30 = fc30.merge(ctx.selection[["sku_id", "selected_model"]], left_on=["sku_id", "model"],
                      right_on=["sku_id", "selected_model"]).groupby("sku_id")["forecast"].sum().div(28).rename("next28_daily")
    df = pol.merge(recent, on="sku_id").merge(fc30.reset_index(), on="sku_id")
    df = df[df["recent_daily"] > 0.2]
    df["change_pct"] = df["next28_daily"] / df["recent_daily"] - 1
    df = df.sort_values("change_pct", ascending=(direction != "increase"))
    return {"direction": direction, "comparison": "next 28 days forecast vs last 28 days demand (daily average)",
            "skus": _records(df, ["sku_id", "product_name", "category", "recent_daily", "next28_daily", "change_pct"],
                             limit)}


def get_excess_inventory(ctx, limit: int = 10, warehouse_id: str | None = None) -> dict:
    limit = _bounded_int(limit, 1, MAX_ROWS, 10)
    pol = _filter(ctx.policy, warehouse_id)
    ex = pol[pol["excess_units"] > 0].sort_values("excess_value", ascending=False)
    return {"definition": "Units above max(order-up-to level, 90 days of forecast demand).",
            "n_lines": int(len(ex)), "total_excess_value_eur": round(float(ex["excess_value"].sum()), 2),
            "top": _records(ex, ["sku_id", "warehouse_id", "product_name", "category", "lifecycle_status",
                                 "on_hand", "days_of_cover", "excess_units", "excess_value"], limit)}


def get_supplier_risk(ctx, limit: int = 5) -> dict:
    limit = _bounded_int(limit, 1, 24, 5)
    sc = an.supplier_scorecard(ctx)
    return {"risk_weights": an.SUPPLIER_RISK_WEIGHTS,
            "suppliers": _records(sc, ["supplier_id", "supplier_name", "country", "risk_score", "risk_level",
                                       "on_time_rate", "avg_lead_time", "lead_time_std", "overdue_pos",
                                       "spend_12m", "open_po_value", "single_sourced_skus", "is_active"], limit)}


def run_scenario(ctx, demand_change_pct: float = 0.0, lead_time_change_pct: float = 0.0,
                 lead_time_variability_change_pct: float = 0.0, service_level: float | None = None,
                 unit_cost_change_pct: float = 0.0) -> dict:
    def pct(v, lo=-90, hi=300):
        try:
            return float(min(max(float(v), lo), hi)) / 100
        except (TypeError, ValueError):
            return 0.0

    base = ctx.default_params()
    sl = None
    if service_level is not None:
        sl = float(service_level)
        sl = sl / 100 if sl > 1 else sl
        sl = min(max(sl, 0.5), 0.999)
    scen = base.with_(demand_multiplier=1 + pct(demand_change_pct), lead_time_multiplier=1 + pct(lead_time_change_pct),
                      lead_time_std_multiplier=1 + pct(lead_time_variability_change_pct),
                      unit_cost_multiplier=1 + pct(unit_cost_change_pct), service_level_override=sl)
    frame, F = ctx.planning_frame
    cmp = compare_scenarios(frame, F, {"Baseline": base, "Scenario": scen})
    cols = ["safety_stock_value", "working_capital", "annual_holding_cost", "annual_ordering_cost",
            "annual_procurement_cost", "skus_at_risk", "avg_stockout_probability", "expected_fill_rate"]
    res = {k: {c: round(float(cmp.loc[k, c]), 4) for c in cols} for k in cmp.index}
    res["delta_pct"] = {c: round(float(cmp.loc["Scenario", c] / cmp.loc["Baseline", c] - 1), 4)
                        for c in cols if cmp.loc["Baseline", c]}
    # report the values actually applied (inputs are clamped to a plausible range)
    applied = dict(demand_change_pct=demand_change_pct, lead_time_change_pct=lead_time_change_pct,
                   lead_time_variability_change_pct=lead_time_variability_change_pct,
                   unit_cost_change_pct=unit_cost_change_pct)
    res["assumptions"] = {k: round(pct(v) * 100, 2) for k, v in applied.items()}
    res["assumptions"]["service_level"] = sl or "segment targets"
    clamped = [k for k, v in applied.items() if round(pct(v) * 100, 2) != round(float(v or 0), 2)]
    if clamped:
        res["note"] = f"Inputs limited to the range -90%..+300%: {', '.join(clamped)}."
    return res


def get_attention_list(ctx, limit: int = 10) -> dict:
    limit = _bounded_int(limit, 1, MAX_ROWS, 10)
    rec = ctx.recommendations.merge(ctx.policy[["sku_id", "warehouse_id", "abc_class", "stockout_probability",
                                                "excess_value"]], on=["sku_id", "warehouse_id"])
    score = (rec["urgency"].map({"Critical": 100, "High": 60, "Medium": 25, "Low": 0})
             + rec["abc_class"].map({"A": 30, "B": 15, "C": 0}).fillna(0)
             + 20 * rec["stockout_probability"]
             + 15 * (rec["excess_value"] / max(rec["excess_value"].max(), 1)))
    rec = rec.assign(priority_score=score.round(1)).sort_values("priority_score", ascending=False)
    reasons = []
    for r in rec.head(limit).itertuples():
        why = [r.urgency + " replenishment" if r.urgency in ("Critical", "High") else None,
               f"{r.abc_class}-class item", "planner approval required" if "approval" in (r.constraint_notes or "") else None]
        reasons.append("; ".join([w for w in why if w]))
    out = _records(rec, ["sku_id", "warehouse_id", "product_name", "action", "urgency", "abc_class",
                         "stockout_probability", "expected_stockout_date", "recommended_qty", "priority_score"], limit)
    for o, why in zip(out, reasons):
        o["why"] = why
    return {"scoring": "urgency (100/60/25/0) + ABC (30/15/0) + 20×stockout probability + 15×relative excess value",
            "items": out}


def get_sku_details(ctx, sku_id: str) -> dict:
    sku_id = str(sku_id).upper()
    try:
        ov = an.sku_overview(ctx, sku_id)
    except KeyError:
        return {"error": f"SKU {sku_id} not found."}
    keep_pol = ["warehouse_id", "segment", "service_level", "on_hand", "inventory_position", "safety_stock",
                "reorder_point", "eoq", "days_of_cover", "stockout_probability", "excess_units"]
    keep_rec = ["warehouse_id", "action", "urgency", "recommended_qty", "recommended_order_date",
                "expected_stockout_date", "supplier_id", "estimated_cost"]
    pol = pd.DataFrame(ov["policy"])
    rec = pd.DataFrame(ov["recommendations"])
    p = ov["product"]
    return {"sku_id": sku_id, "product_name": p["product_name"], "category": p["category"],
            "unit_cost": p["unit_cost"], "lifecycle_status": p["lifecycle_status"],
            "forecast_model": ov["selection"].get("selected_model"), "backtest_wape": ov["selection"].get("wape_selected"),
            "policy_by_warehouse": _records(pol, keep_pol) if len(pol) else [],
            "recommendations": _records(rec, keep_rec) if len(rec) else []}


def propose_purchase_order(ctx, sku_id: str, warehouse_id: str, quantity: float | None = None,
                           reason: str = "") -> dict:
    """Creates a PENDING approval request – never a real purchase order."""
    from supplyiq.ai.approvals import create_request

    sku_id, warehouse_id = str(sku_id).upper(), str(warehouse_id).upper()
    rec = ctx.recommendations[(ctx.recommendations["sku_id"] == sku_id) &
                              (ctx.recommendations["warehouse_id"] == warehouse_id)]
    if rec.empty:
        return {"error": f"No planning record for {sku_id} at {warehouse_id}."}
    r = rec.iloc[0]
    qty = float(quantity) if quantity else float(r["recommended_qty"])
    if qty <= 0:
        return {"error": "Recommended quantity is zero – no order proposed.", "recommendation": r["action"]}
    payload = dict(sku_id=sku_id, warehouse_id=warehouse_id, supplier_id=r["supplier_id"], quantity=qty,
                   unit_cost=float(r["unit_cost"]), estimated_cost=round(qty * float(r["unit_cost"]), 2),
                   recommended_qty=float(r["recommended_qty"]), action=r["action"],
                   lead_time_days=int((pd.Timestamp(r["expected_arrival_date"]) - pd.Timestamp(r["recommended_order_date"])).days)
                   if pd.notna(r["expected_arrival_date"]) and pd.notna(r["recommended_order_date"]) else 14)
    req_id = create_request("CREATE_PURCHASE_ORDER", payload, reason or r["rationale"], requested_by="ai_assistant")
    return {"approval_request_id": req_id, "status": "PENDING",
            "message": "Proposal recorded. A planner must approve it before any purchase order is created.",
            "payload": payload}


_P = dict
TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("get_kpi_summary", "Headline KPIs: SKUs, inventory value, stockout risk, forecast accuracy, turnover, "
         "orders due, high-risk suppliers.", {}, get_kpi_summary),
    Tool("get_stockout_risk", "SKU-warehouses ranked by probability of stocking out before replenishment arrives.",
         {"limit": _P(type="integer"), "warehouse_id": _P(type="string", enum=sorted(WAREHOUSES)),
          "category": _P(type="string")}, get_stockout_risk),
    Tool("get_replenishment_due", "Order lines whose recommended order date falls within the next N days.",
         {"days": _P(type="integer"), "warehouse_id": _P(type="string", enum=sorted(WAREHOUSES)),
          "limit": _P(type="integer")}, get_replenishment_due),
    Tool("explain_forecast", "Explain the forecast of one SKU: model, accuracy, last 28 days vs next 28 days, drivers.",
         {"sku_id": _P(type="string", description="e.g. SKU-10042", required_=True)}, explain_forecast),
    Tool("get_forecast_changes", "SKUs with the largest forecast increase or decrease vs recent demand.",
         {"direction": _P(type="string", enum=["increase", "decrease"]), "limit": _P(type="integer")},
         get_forecast_changes),
    Tool("get_excess_inventory", "SKU-warehouses holding excess stock, ranked by excess value.",
         {"limit": _P(type="integer"), "warehouse_id": _P(type="string", enum=sorted(WAREHOUSES))},
         get_excess_inventory),
    Tool("get_supplier_risk", "Supplier scorecard ranked by composite lead-time / delivery risk.",
         {"limit": _P(type="integer")}, get_supplier_risk),
    Tool("run_scenario", "What-if simulation vs baseline. Percent inputs, e.g. demand_change_pct=20 for +20%.",
         {"demand_change_pct": _P(type="number"), "lead_time_change_pct": _P(type="number"),
          "lead_time_variability_change_pct": _P(type="number"), "service_level": _P(type="number"),
          "unit_cost_change_pct": _P(type="number")}, run_scenario),
    Tool("get_attention_list", "Prioritised list of SKU-warehouses needing planner attention now.",
         {"limit": _P(type="integer")}, get_attention_list),
    Tool("get_sku_details", "Master data, forecast model, inventory policy and recommendation for one SKU.",
         {"sku_id": _P(type="string", required_=True)}, get_sku_details),
    Tool("propose_purchase_order", "Propose a purchase order for human approval. Does NOT create an order.",
         {"sku_id": _P(type="string", required_=True), "warehouse_id": _P(type="string", required_=True),
          "quantity": _P(type="number"), "reason": _P(type="string")}, propose_purchase_order, writes=True),
]}


def anthropic_tool_schemas() -> list[dict]:
    out = []
    for t in TOOLS.values():
        s = t.schema()
        s["input_schema"]["properties"] = _clean_schema(t.parameters)
        out.append(s)
    return out


def execute_tool(ctx, name: str, args: dict[str, Any]) -> dict:
    """Validate arguments and run a tool. Unknown arguments are dropped; errors are returned, not raised."""
    if name not in TOOLS:
        return {"error": f"Unknown tool {name}"}
    t = TOOLS[name]
    clean = {k: v for k, v in (args or {}).items() if k in t.parameters and v is not None}
    missing = [k for k, v in t.parameters.items() if v.get("required_") and k not in clean]
    if missing:
        return {"error": f"Missing required argument(s): {missing}"}
    if "sku_id" in clean and not SKU_RE.fullmatch(str(clean["sku_id"]).strip()):
        return {"error": f"Invalid SKU id {clean['sku_id']!r}; expected format SKU-12345."}
    if "warehouse_id" in clean and str(clean["warehouse_id"]).upper() not in WAREHOUSES:
        return {"error": f"Unknown warehouse {clean['warehouse_id']!r}; valid: {sorted(WAREHOUSES)}"}
    try:
        return t.fn(ctx, **clean)
    except Exception as exc:  # surfaced to the model/user as data, never crashes the chat
        return {"error": f"{type(exc).__name__}: {exc}"}


def numbers_in(obj) -> list[float]:
    """All numeric values in a (nested) tool result – used for the grounding check."""
    vals = []
    if isinstance(obj, dict):
        for v in obj.values():
            vals.extend(numbers_in(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            vals.extend(numbers_in(v))
    elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
        if np.isfinite(obj):
            vals.append(float(obj))
    elif isinstance(obj, str):
        for m in re.findall(r"-?\d[\d,]*\.?\d*", obj):
            try:
                vals.append(float(m.replace(",", "")))
            except ValueError:
                pass
    return vals
