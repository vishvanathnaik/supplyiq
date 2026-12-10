"""Orchestrates the full planning run: data → validation → forecasts → policies → recommendations.

Run from the command line::

    python -m supplyiq.services.pipeline            # full run (500 SKUs)
    python -m supplyiq.services.pipeline --fast     # skip SARIMA & Random Forest (quick demo / CI)
"""
from __future__ import annotations

import argparse
import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from supplyiq.config import get_settings
from supplyiq.data.generator import generate_dataset, inject_quality_issues, write_raw_csvs
from supplyiq.data.preparation import build_demand_signal, network_daily_demand, to_series_dict, warehouse_shares
from supplyiq.data.validation import LOAD_ORDER, quality_summary, validate_dataset
from supplyiq.db import database as db
from supplyiq.db.models import PipelineRun
from supplyiq.forecasting.pipeline import disaggregate_to_warehouses, run_forecasting
from supplyiq.inventory.classification import classify_skus
from supplyiq.inventory.planner import PlanningParams, build_planning_frame, compute_policy, supplier_lead_time_stats
from supplyiq.inventory.replenishment import generate_recommendations
from supplyiq.logging_config import configure_logging, get_logger

log = get_logger("pipeline")

POLICY_COLS = ["sku_id", "warehouse_id", "abc_class", "xyz_class", "segment", "policy_name", "service_level",
               "review_period_days", "avg_daily_forecast", "sigma_daily_eff", "lead_time_eff", "lead_time_std_eff",
               "safety_stock", "reorder_point", "eoq", "order_up_to", "inventory_position", "on_hand_eff",
               "days_of_cover", "stockout_probability", "expected_fill_rate", "excess_units", "excess_value",
               "inventory_value", "legacy_safety_stock"]


def generate_raw_data(seed: int, n_skus: int, start: str, end: str, raw_dir: Path) -> dict[str, pd.DataFrame]:
    data = generate_dataset(seed=seed, n_skus=n_skus, start=start, end=end)
    raw = inject_quality_issues(data, seed=seed)
    write_raw_csvs(raw, raw_dir)
    log.info("Raw CSVs written to %s", raw_dir)
    return raw


def load_raw_csvs(raw_dir: Path) -> dict[str, pd.DataFrame]:
    return {t: pd.read_csv(raw_dir / f"{t}.csv") for t in LOAD_ORDER if (raw_dir / f"{t}.csv").exists()}


def ingest(raw: dict[str, pd.DataFrame], run_id: str, engine=None) -> dict[str, pd.DataFrame]:
    """Validate raw tables and load them into the operational schema."""
    clean, reports = validate_dataset(raw)
    for t in reversed(LOAD_ORDER):  # children first so FK order is respected on delete
        if t in clean:
            db.replace_table_rows(pd.DataFrame(), t, engine)
    for t in LOAD_ORDER:
        if t in clean:
            df = clean[t].copy()
            for c in df.columns:
                if pd.api.types.is_datetime64_any_dtype(df[c]):
                    df[c] = df[c].dt.date
            db.append_rows(df, t, engine)
    issues = pd.concat([r.to_frame() for r in reports], ignore_index=True)
    issues["run_id"] = run_id
    db.replace_table_rows(issues, "data_quality_issues", engine)
    log.info("Ingestion complete:\n%s", quality_summary(reports).to_string(index=False))
    return clean


def run_planning(clean: dict[str, pd.DataFrame], run_id: str, fast: bool = False, engine=None,
                 params: PlanningParams | None = None) -> dict[str, pd.DataFrame]:
    s = get_settings()
    params = params or PlanningParams(holding_rate=s.holding_cost_rate, ordering_cost=s.ordering_cost)
    demand = clean["demand_history"]
    as_of = pd.to_datetime(demand["date"]).max()
    signal = build_demand_signal(demand)
    network = network_daily_demand(signal)
    series = to_series_dict(network)
    cats = clean["products"].set_index("sku_id")["category"].to_dict()

    t0 = time.time()
    fc = run_forecasting(series, cats, horizon=s.backtest_horizon, folds=s.backtest_folds, n_jobs=s.n_jobs,
                         seed=s.random_seed, use_rf=not fast, use_sarima=not fast)
    log.info("Forecasting took %.0fs", time.time() - t0)
    shares = warehouse_shares(signal)
    wh_fc = disaggregate_to_warehouses(fc["forecasts"], shares)
    sel = fc["selection"]
    classification = classify_skus(network, clean["products"].set_index("sku_id")["unit_cost"], as_of)
    frame, F = build_planning_frame(clean["products"], clean["suppliers"], clean["inventory"],
                                    clean["purchase_orders"], sel, wh_fc, classification, as_of)
    policy = compute_policy(frame, F, params)
    lt = supplier_lead_time_stats(clean["purchase_orders"], clean["suppliers"], as_of)
    recs = generate_recommendations(policy, F, clean["supplier_products"], clean["suppliers"],
                                    clean["purchase_orders"], clean["warehouses"], as_of, supplier_lt=lt)

    # ---- persist -------------------------------------------------------------
    fc_all = pd.concat([fc["forecasts"], wh_fc], ignore_index=True)
    fc_all["date"] = pd.to_datetime(fc_all["date"]).dt.date
    fc_all["run_id"] = run_id
    db.replace_table_rows(fc_all, "forecasts", engine)
    bt = fc["backtest"].assign(run_id=run_id)
    db.replace_table_rows(bt, "backtest_results", engine)
    db.replace_table_rows(sel.assign(run_id=run_id), "model_selection", engine)
    db.replace_table_rows(policy[POLICY_COLS].rename(columns={
        "sigma_daily_eff": "sigma_daily", "lead_time_eff": "lead_time_days", "lead_time_std_eff": "lead_time_std_days",
        "on_hand_eff": "on_hand"}).assign(run_id=run_id), "inventory_policy", engine)
    db.replace_table_rows(recs.assign(run_id=run_id), "replenishment_recommendations", engine)
    out_dir = s.raw_data_dir.parent / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    classification.to_csv(out_dir / "abc_xyz_classification.csv", index=False)
    fc["profiles"].to_csv(out_dir / "demand_profiles.csv", index=False)
    return dict(selection=sel, policy=policy, recommendations=recs, classification=classification,
                forecasts=fc_all, backtest=bt)


def run_full_pipeline(regenerate: bool = True, fast: bool = False, n_skus: int | None = None,
                      engine=None) -> str:
    configure_logging(get_settings().log_level)
    s = get_settings()
    engine = engine or db.get_engine()
    db.init_db(engine)
    run_id = datetime.now().strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    started = datetime.now()
    raw_dir = s.raw_data_dir
    if regenerate or not (raw_dir / "demand_history.csv").exists():
        generate_raw_data(s.random_seed, n_skus or s.n_skus, s.history_start, s.history_end, raw_dir)
    raw = load_raw_csvs(raw_dir)
    clean = ingest(raw, run_id, engine)
    as_of = pd.to_datetime(clean["demand_history"]["date"]).max().date()
    with db.session_scope(engine) as sess:
        sess.add(PipelineRun(run_id=run_id, started_at=started, status="RUNNING", as_of_date=as_of))
    try:
        run_planning(clean, run_id, fast=fast, engine=engine)
        status, notes = "SUCCESS", f"fast={fast}"
    except Exception as exc:
        status, notes = "FAILED", repr(exc)
        raise
    finally:
        with db.session_scope(engine) as sess:
            run = sess.get(PipelineRun, run_id)
            run.finished_at, run.status, run.notes = datetime.now(), status, notes
    log.info("Pipeline %s finished in %.0fs", run_id, (datetime.now() - started).total_seconds())
    return run_id


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the SupplyIQ planning pipeline")
    ap.add_argument("--fast", action="store_true", help="skip SARIMA and Random Forest (quicker)")
    ap.add_argument("--no-regenerate", action="store_true", help="re-use existing raw CSVs in data/raw")
    ap.add_argument("--skus", type=int, default=None, help="number of SKUs to generate")
    a = ap.parse_args()
    run_full_pipeline(regenerate=not a.no_regenerate, fast=a.fast, n_skus=a.skus)


if __name__ == "__main__":
    main()
