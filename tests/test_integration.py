"""End-to-end: pipeline on a 40-SKU synthetic dataset in a temporary SQLite DB, then planning, scenarios, ROI."""
import numpy as np
import pandas as pd
import pytest

from supplyiq.db import database as db
from supplyiq.impact.roi import compute_roi
from supplyiq.inventory.planner import compute_policy
from supplyiq.inventory.replenishment import apply_capacity_constraint, choose_supplier, first_crossing, project_inventory
from supplyiq.scenarios.engine import compare_scenarios, preset_scenarios, service_level_curve
from supplyiq.services import analytics as an

pytestmark = pytest.mark.integration


def test_pipeline_writes_every_analytical_table(ctx):
    for t in ("forecasts", "backtest_results", "model_selection", "inventory_policy", "replenishment_recommendations",
              "data_quality_issues"):
        n = db.read_sql(f"SELECT COUNT(*) AS n FROM {t} WHERE run_id = :r", {"r": ctx.run_id})["n"].iloc[0]
        assert n > 0, t
    assert "test.db" in str(db.get_engine().url)  # never the real database


def test_every_sku_has_a_selected_model_and_forecast(ctx):
    sel = ctx.selection
    assert sel["sku_id"].nunique() == ctx.products["sku_id"].nunique()
    assert sel["selected_model"].notna().all()
    fc = ctx.forecasts
    net = fc[(fc["warehouse_id"] == "ALL")]
    assert net["horizon_day"].max() == 90
    assert (net["forecast"] >= 0).all()
    assert (net["lower_80"] <= net["forecast"] + 1e-9).all() and (net["upper_80"] >= net["forecast"] - 1e-9).all()
    assert (net["upper_95"] >= net["upper_80"] - 1e-9).all()


def test_warehouse_forecasts_add_up_to_network(ctx):
    fc = ctx.forecasts
    sel_model = ctx.selection.set_index("sku_id")["selected_model"]
    fc = fc[fc["model"] == fc["sku_id"].map(sel_model)]
    net = fc[fc["warehouse_id"] == "ALL"].groupby("sku_id")["forecast"].sum()
    whs = fc[fc["warehouse_id"] != "ALL"].groupby("sku_id")["forecast"].sum()
    common = net.index.intersection(whs.index)
    assert np.allclose(net[common], whs[common], rtol=0.02)


def test_backtest_origins_are_before_as_of(ctx):
    bt = ctx.backtest
    assert pd.to_datetime(bt["origin_date"]).max() <= ctx.as_of
    assert set(bt["fold"]) == {1, 2, 3}


def test_policy_invariants(ctx):
    p = ctx.policy
    assert (p["safety_stock"] >= 0).all()
    assert (p["reorder_point"] >= p["safety_stock"] - 1e-6).all()
    assert p["stockout_probability"].between(0, 1).all()
    assert set(p["abc_class"]) <= {"A", "B", "C"} and set(p["xyz_class"]) <= {"X", "Y", "Z"}
    # inventory position = available + incoming - backorders
    inv = ctx.inventory.set_index(["sku_id", "warehouse_id"])
    j = p.set_index(["sku_id", "warehouse_id"]).join(inv[["available_stock", "incoming_stock", "backorders"]],
                                                     rsuffix="_inv")
    expected = j["available_stock"] + j["incoming_stock"] - j["backorders"]
    assert np.allclose(j["inventory_position"], expected, atol=1e-6)


def test_recommendations_respect_moq_pack_and_supplier_status(ctx):
    rec = ctx.recommendations[ctx.recommendations["recommended_qty"] > 0]
    assert len(rec) > 0
    sp = ctx.supplier_products.set_index(["sku_id", "supplier_id"])
    for r in rec.itertuples():
        row = sp.loc[(r.sku_id, r.supplier_id)]
        assert r.recommended_qty >= row["min_order_qty"] or "capacity" in (r.constraint_notes or "")
        assert r.recommended_qty % max(row["pack_size"], 1) == 0
    inactive = set(ctx.suppliers.loc[~ctx.suppliers["is_active"].astype(bool), "supplier_id"])
    assert not set(rec["supplier_id"]) & inactive
    assert set(rec["action"]) <= {"EXPEDITE", "ORDER", "MONITOR", "NO_ACTION"}
    assert (pd.to_datetime(rec["recommended_order_date"]) >= ctx.as_of).all()


def test_projection_helpers():
    proj = project_inventory(10, np.array([0, 0, 5, 0]), np.array([4, 4, 4, 4]))
    assert proj.tolist() == [6, 2, 3, -1]
    assert first_crossing(proj, 0) == 3
    assert first_crossing(proj, -5) is None


def test_choose_supplier_prefers_fast_when_urgent():
    opts = pd.DataFrame(dict(supplier_id=["S1", "S2"], supplier_active=[True, True], is_primary=[True, False],
                             lead_time_days=[60, 10], lead_time_std=[10, 2], reliability=[0.9, 0.9],
                             unit_purchase_cost=[10.0, 13.0]))
    assert choose_supplier(opts, need_fast=True)[0]["supplier_id"] == "S2"
    assert choose_supplier(opts, need_fast=False)[0]["supplier_id"] == "S1"
    opts.loc[0, "supplier_active"] = False
    best, reason = choose_supplier(opts, need_fast=False)
    assert best["supplier_id"] == "S2" and "on hold" in reason


def test_capacity_constraint_reduces_non_critical_orders():
    policy = pd.DataFrame(dict(warehouse_id=["W"] * 2, on_hand_eff=[0, 0], incoming_stock=[0, 0],
                               unit_volume_m3=[1.0, 1.0]))
    wh = pd.DataFrame(dict(warehouse_id=["W"], capacity_m3=[100.0]))
    rec = pd.DataFrame(dict(warehouse_id=["W", "W"], recommended_qty=[60.0, 60.0], unit_volume_m3=[1.0, 1.0],
                            urgency=["Critical", "Low"], abc_class=["A", "C"], min_needed=[60.0, 10.0],
                            moq=[1, 1], pack=[1, 1], unit_cost=[1.0, 1.0], estimated_cost=[60.0, 60.0],
                            constraint_notes=["", ""]))
    out = apply_capacity_constraint(rec, policy, wh)
    assert out.loc[0, "recommended_qty"] == 60  # critical untouched
    assert out.loc[1, "recommended_qty"] == 10
    assert "capacity" in out.loc[1, "constraint_notes"]


def test_scenarios_move_in_the_expected_direction(ctx):
    frame, F = ctx.planning_frame
    res = compare_scenarios(frame, F, preset_scenarios())
    res = res.set_index("scenario") if "scenario" in res.columns else res
    ss = res["safety_stock_value"]
    assert ss["Demand surge"] > ss["Baseline"]
    assert ss["Supplier disruption"] > ss["Baseline"]
    assert ss["Service level 99%"] > ss["Baseline"]
    curve = service_level_curve(frame, F)
    col = "safety_stock_value"
    assert curve[col].is_monotonic_increasing


def test_planner_is_deterministic(ctx):
    frame, F = ctx.planning_frame
    a = compute_policy(frame, F, ctx.default_params())
    b = compute_policy(frame, F, ctx.default_params())
    pd.testing.assert_frame_equal(a, b)


def test_roi_lines_are_labelled_and_consistent(ctx):
    frame, F = ctx.planning_frame
    pol = compute_policy(frame, F, ctx.default_params())
    r = compute_roi(pol, ctx.selection, ctx.backtest, ctx.measured_lost_margin)
    lines = r["lines"]
    assert lines["type"].notna().all() and lines["explanation"].str.len().gt(20).all()
    memo = lines[lines["benefit"].str.contains("equal service")]
    assert memo["annual_value_eur"].isna().all()  # memo line never added to totals
    vals = lines["annual_value_eur"].dropna()
    assert r["gross_annual_benefit"] == pytest.approx(vals[vals > 0].sum())
    assert r["additional_annual_cost"] == pytest.approx(-vals[vals < 0].sum())


def test_analytics_views(ctx):
    k = an.executive_kpis(ctx)
    assert k["total_skus"] == ctx.products["sku_id"].nunique()
    sc = an.supplier_scorecard(ctx)
    assert sc["risk_score"].between(0, 100).all()
    assert set(sc["risk_level"]) <= {"Low", "Medium", "High"}
    acc = an.forecast_accuracy_summary(ctx)
    assert 0 <= acc["accuracy_selected"] <= 1
