"""Read-side service layer shared by the Streamlit UI, the FastAPI API and the AI assistant.

All numbers shown anywhere in the product come from these functions, so the
dashboard, the API and the AI assistant can never disagree with each other.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from supplyiq.config import get_settings
from supplyiq.db import database as db
from supplyiq.inventory.planner import PlanningParams, build_planning_frame, supplier_lead_time_stats

_LOCK = threading.Lock()
ON_TIME_GRACE_DAYS = 2  # delivery counts as on time up to 2 days after the confirmed date (common OTD window)
_CACHE: dict[str, "PlanningContext"] = {}


def latest_run() -> dict | None:
    if not db.table_exists("pipeline_runs"):
        return None
    df = db.read_sql("SELECT * FROM pipeline_runs WHERE status='SUCCESS' ORDER BY finished_at DESC LIMIT 1")
    return None if df.empty else df.iloc[0].to_dict()


def get_context(force_reload: bool = False) -> "PlanningContext":
    """Return a cached context for the latest successful pipeline run."""
    run = latest_run()
    if run is None:
        raise RuntimeError("No successful pipeline run found. Run `python -m supplyiq.services.pipeline` first.")
    with _LOCK:
        if force_reload or run["run_id"] not in _CACHE:
            _CACHE.clear()
            _CACHE[run["run_id"]] = PlanningContext(run_id=run["run_id"], as_of=pd.Timestamp(run["as_of_date"]))
        return _CACHE[run["run_id"]]


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


@dataclass
class PlanningContext:
    run_id: str
    as_of: pd.Timestamp
    _extra: dict = field(default_factory=dict)

    # ---- master & transactional ------------------------------------------------
    @cached_property
    def products(self) -> pd.DataFrame:
        return db.read_table("products")

    @cached_property
    def suppliers(self) -> pd.DataFrame:
        return db.read_table("suppliers")

    @cached_property
    def warehouses(self) -> pd.DataFrame:
        return db.read_table("warehouses")

    @cached_property
    def supplier_products(self) -> pd.DataFrame:
        return db.read_table("supplier_products")

    @cached_property
    def inventory(self) -> pd.DataFrame:
        return db.read_table("inventory")

    @cached_property
    def purchase_orders(self) -> pd.DataFrame:
        return db.read_table("purchase_orders")

    # ---- analytical ---------------------------------------------------------
    @cached_property
    def selection(self) -> pd.DataFrame:
        return db.read_table("model_selection")

    @cached_property
    def backtest(self) -> pd.DataFrame:
        return db.read_table("backtest_results")

    @cached_property
    def policy(self) -> pd.DataFrame:
        pol = db.read_table("inventory_policy")
        return pol.merge(self.products[["sku_id", "product_name", "category", "unit_cost", "supplier_id",
                                        "lifecycle_status"]], on="sku_id", how="left")

    @cached_property
    def recommendations(self) -> pd.DataFrame:
        rec = db.read_table("replenishment_recommendations")
        return rec.merge(self.products[["sku_id", "product_name", "category"]], on="sku_id", how="left").merge(
            self.suppliers[["supplier_id", "supplier_name"]], on="supplier_id", how="left")

    @cached_property
    def forecasts(self) -> pd.DataFrame:
        return db.read_table("forecasts")

    @cached_property
    def dq_issues(self) -> pd.DataFrame:
        return db.read_table("data_quality_issues")

    @cached_property
    def supplier_lt(self) -> pd.DataFrame:
        return supplier_lead_time_stats(self.purchase_orders, self.suppliers, self.as_of)

    @cached_property
    def classification(self) -> pd.DataFrame:
        c = self.policy.drop_duplicates("sku_id")[["sku_id", "abc_class", "xyz_class", "segment"]].copy()
        c["cv_weekly"] = np.nan
        return c

    @cached_property
    def planning_frame(self) -> tuple[pd.DataFrame, np.ndarray]:
        wh = self.forecasts[self.forecasts["warehouse_id"] != "ALL"]
        return build_planning_frame(self.products, self.suppliers, self.inventory, self.purchase_orders,
                                    self.selection, wh, self.classification, self.as_of)

    def default_params(self) -> PlanningParams:
        s = get_settings()
        return PlanningParams(holding_rate=s.holding_cost_rate, ordering_cost=s.ordering_cost)

    # ---- demand history (loaded on demand – large table) --------------------------
    def demand_history(self, sku_id: str, warehouse_id: str | None = None) -> pd.DataFrame:
        q = "SELECT * FROM demand_history WHERE sku_id = :sku"
        params = {"sku": sku_id}
        if warehouse_id and warehouse_id != "ALL":
            q += " AND warehouse_id = :wh"
            params["wh"] = warehouse_id
        df = db.read_sql(q, params)
        df["date"] = pd.to_datetime(df["date"])
        return df

    @cached_property
    def category_daily(self) -> pd.DataFrame:
        df = db.read_sql("SELECT d.date, p.category, SUM(d.units_sold) AS units_sold, "
                         "SUM(COALESCE(d.units_ordered, d.units_sold)) AS demand "
                         "FROM demand_history d JOIN products p ON p.sku_id = d.sku_id GROUP BY d.date, p.category")
        df["date"] = pd.to_datetime(df["date"])
        return df

    @cached_property
    def cogs_last_year(self) -> float:
        start = (self.as_of - pd.Timedelta(days=364)).date().isoformat()
        df = db.read_sql("SELECT SUM(d.units_sold * p.unit_cost) AS cogs FROM demand_history d "
                         "JOIN products p ON p.sku_id = d.sku_id WHERE d.date >= :start", {"start": start})
        return float(df["cogs"].iloc[0] or 0.0)

    @cached_property
    def measured_lost_margin(self) -> float:
        """Margin on recorded-but-unshipped demand in the last 12 months (synthetic history; lower bound)."""
        start = (self.as_of - pd.Timedelta(days=364)).date().isoformat()
        df = db.read_sql("SELECT SUM((COALESCE(d.units_ordered, d.units_sold) - d.units_sold) * "
                         "(p.selling_price - p.unit_cost)) AS lost FROM demand_history d JOIN products p "
                         "ON p.sku_id = d.sku_id WHERE d.date >= :start", {"start": start})
        return float(df["lost"].iloc[0] or 0.0)

    @cached_property
    def stockout_stats(self) -> pd.DataFrame:
        start = (self.as_of - pd.Timedelta(days=89)).date().isoformat()
        df = db.read_sql("SELECT sku_id, warehouse_id, AVG(CAST(stockout_flag AS FLOAT)) AS stockout_rate_90d "
                         "FROM demand_history WHERE date >= :start GROUP BY sku_id, warehouse_id", {"start": start})
        return df


# ---------------------------------------------------------------------------
# KPI functions
# ---------------------------------------------------------------------------
def forecast_accuracy_summary(ctx: PlanningContext) -> dict:
    """Volume-weighted accuracy of the selected models vs. baselines, pooled from backtest sums."""
    bt, sel = ctx.backtest, ctx.selection
    m = bt.merge(sel[["sku_id", "selected_model", "baseline_model"]], on="sku_id")

    def pooled(rows):
        a = rows["actual_sum"].sum()
        return dict(wape=rows["abs_error_sum"].sum() / a if a else None, bias=rows["error_sum"].sum() / a if a else None,
                    mae=rows["abs_error_sum"].sum() / rows["n_obs"].sum())

    s = pooled(m[m["model"] == m["selected_model"]])
    b = pooled(m[m["model"] == m["baseline_model"]])
    weekly_note = None
    return dict(wape_selected=s["wape"], bias_selected=s["bias"], accuracy_selected=1 - s["wape"],
                wape_baseline=b["wape"], accuracy_baseline=1 - b["wape"],
                fva=(b["wape"] - s["wape"]) / b["wape"] if b["wape"] else None, note=weekly_note)


def accuracy_by(ctx: PlanningContext, by: str = "demand_class") -> pd.DataFrame:
    bt, sel = ctx.backtest, ctx.selection
    m = bt.merge(sel[["sku_id", "selected_model", "baseline_model", "demand_class"]], on="sku_id").merge(
        ctx.products[["sku_id", "category"]], on="sku_id")
    rows = []
    for key, g in m.groupby(by):
        gs, gb = g[g["model"] == g["selected_model"]], g[g["model"] == g["baseline_model"]]
        a_s, a_b = gs["actual_sum"].sum(), gb["actual_sum"].sum()
        ws = gs["abs_error_sum"].sum() / a_s if a_s else np.nan
        wb = gb["abs_error_sum"].sum() / a_b if a_b else np.nan
        rows.append({by: key, "skus": g["sku_id"].nunique(), "wape_selected": ws, "wape_baseline": wb,
                     "bias_selected": gs["error_sum"].sum() / a_s if a_s else np.nan,
                     "fva": (wb - ws) / wb if wb else np.nan})
    return pd.DataFrame(rows)


def model_leaderboard(ctx: PlanningContext) -> pd.DataFrame:
    """Pooled WAPE per model across all SKUs where it was a candidate + how often it was selected."""
    bt = ctx.backtest
    g = bt.groupby("model").agg(skus=("sku_id", "nunique"), a=("actual_sum", "sum"), ae=("abs_error_sum", "sum"),
                                e=("error_sum", "sum")).reset_index()
    g["wape"] = g["ae"] / g["a"]
    g["bias"] = g["e"] / g["a"]
    g["times_selected"] = g["model"].map(ctx.selection["selected_model"].value_counts()).fillna(0).astype(int)
    return g[["model", "skus", "wape", "bias", "times_selected"]].sort_values("wape")


def supplier_scorecard(ctx: PlanningContext) -> pd.DataFrame:
    po = ctx.purchase_orders.copy()
    for c in ("order_date", "expected_arrival", "actual_arrival"):
        po[c] = pd.to_datetime(po[c])
    last12 = po[po["order_date"] > ctx.as_of - pd.Timedelta(days=365)]
    rec = last12[(last12["status"] == "Received") & last12["actual_arrival"].notna()].copy()
    rec["lt"] = (rec["actual_arrival"] - rec["order_date"]).dt.days
    rec["delay"] = (rec["actual_arrival"] - rec["expected_arrival"]).dt.days
    rec["on_time"] = rec["delay"] <= ON_TIME_GRACE_DAYS
    agg = rec.groupby("supplier_id").agg(receipts=("po_id", "count"), on_time_rate=("on_time", "mean"),
                                         avg_lead_time=("lt", "mean"), lead_time_std=("lt", "std"),
                                         avg_delay_when_late=("delay", lambda d: d[d > 0].mean() if (d > 0).any() else 0.0))
    last12 = last12.assign(value=last12["order_qty"] * last12["unit_cost"])
    spend = last12[last12["status"] != "Cancelled"].groupby("supplier_id")["value"].sum().rename("spend_12m")
    open_po = po[po["status"].isin(["In Transit", "Delayed"])].assign(value=lambda d: d["order_qty"] * d["unit_cost"])
    open_val = open_po.groupby("supplier_id")["value"].sum().rename("open_po_value")
    overdue = po[po["status"] == "Delayed"].groupby("supplier_id").size().rename("overdue_pos")
    cancel = last12.groupby("supplier_id")["status"].apply(lambda s: (s == "Cancelled").mean()).rename("cancel_rate")
    sp = ctx.supplier_products
    n_alt = sp.groupby("sku_id")["supplier_id"].nunique()
    prim = sp[sp["is_primary"].astype(bool)].copy()
    prim["single_sourced"] = prim["sku_id"].map(n_alt) == 1
    skus = prim.groupby("supplier_id").agg(skus_primary=("sku_id", "count"), single_sourced_skus=("single_sourced", "sum"))
    out = ctx.suppliers.set_index("supplier_id").join([agg, spend, open_val, overdue, cancel, skus]).fillna(
        {"spend_12m": 0, "open_po_value": 0, "overdue_pos": 0, "skus_primary": 0, "single_sourced_skus": 0, "cancel_rate": 0})
    out["lead_time_cv"] = out["lead_time_std"] / out["avg_lead_time"]
    out["spend_share"] = out["spend_12m"] / out["spend_12m"].sum()
    # composite risk score (0–100) – transparent weights
    score = (40 * (1 - out["on_time_rate"].fillna(out["reliability"]))
             + 20 * out["lead_time_cv"].fillna(0.3).clip(upper=1)
             + 15 * (out["avg_lead_time"].fillna(out["avg_lead_time_days"]) / 60).clip(upper=1)
             + 15 * (out["spend_share"] / out["spend_share"].max()).fillna(0)
             + 10 * (out["single_sourced_skus"] / out["skus_primary"].replace(0, np.nan)).fillna(0))
    score = score + np.where(out["is_active"].astype(bool), 0, 20)
    out["risk_score"] = score.clip(upper=100).round(1)
    out["risk_level"] = pd.cut(out["risk_score"], [-1, 30, 45, 101], labels=["Low", "Medium", "High"]).astype(str)
    out["performance_rank"] = out["risk_score"].rank(method="min").astype(int)
    return out.reset_index().sort_values("risk_score", ascending=False)


SUPPLIER_RISK_WEIGHTS = {"late deliveries (1 − on-time rate)": 40, "lead-time variability (CV)": 20,
                         "long lead time (÷60 d)": 15, "spend concentration": 15, "single-sourced SKU share": 10,
                         "supplier on hold (flat)": 20}


def executive_kpis(ctx: PlanningContext) -> dict:
    pol, rec = ctx.policy, ctx.recommendations
    acc = forecast_accuracy_summary(ctx)
    inv_value = float(pol["inventory_value"].sum())
    sup = supplier_scorecard(ctx)
    horizon14 = ctx.as_of + pd.Timedelta(days=14)
    so_dates = pd.to_datetime(rec["expected_stockout_date"])
    orders = rec[rec["action"].isin(["ORDER", "EXPEDITE"])]
    return dict(
        as_of=ctx.as_of.date(), total_skus=int(ctx.products["sku_id"].nunique()), sku_locations=int(len(pol)),
        inventory_value=inv_value, excess_value=float(pol["excess_value"].sum()),
        stockout_risk_count=int((pol["stockout_probability"] > 0.5).sum()),
        stockouts_next_14d=int((so_dates <= horizon14).sum()),
        currently_out_of_stock=int((pol["on_hand"] <= 0).sum()),
        forecast_accuracy=acc["accuracy_selected"], baseline_accuracy=acc["accuracy_baseline"], fva=acc["fva"],
        forecast_bias=acc["bias_selected"],
        inventory_turnover=ctx.cogs_last_year / inv_value if inv_value else None,
        days_inventory=365 * inv_value / ctx.cogs_last_year if ctx.cogs_last_year else None,
        orders_due=int(len(orders)), orders_value=float(orders["estimated_cost"].sum()),
        expedite_count=int((rec["action"] == "EXPEDITE").sum()),
        high_risk_suppliers=int((sup["risk_level"] == "High").sum()),
        high_risk_supplier_names=sup.loc[sup["risk_level"] == "High", "supplier_name"].tolist(),
        safety_stock_value=float((pol["safety_stock"] * pol["unit_cost"]).sum()),
        legacy_safety_stock_value=float((pol["legacy_safety_stock"] * pol["unit_cost"]).sum()),
    )


def sku_overview(ctx: PlanningContext, sku_id: str) -> dict:
    p = ctx.products[ctx.products["sku_id"] == sku_id]
    if p.empty:
        raise KeyError(f"Unknown SKU {sku_id}")
    sel = ctx.selection[ctx.selection["sku_id"] == sku_id]
    pol = ctx.policy[ctx.policy["sku_id"] == sku_id]
    rec = ctx.recommendations[ctx.recommendations["sku_id"] == sku_id]
    return dict(product=p.iloc[0].to_dict(), selection=sel.iloc[0].to_dict() if len(sel) else {},
                policy=pol.to_dict("records"), recommendations=rec.to_dict("records"))
