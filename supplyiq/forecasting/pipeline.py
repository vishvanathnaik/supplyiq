"""End-to-end forecasting pipeline: characterise → backtest → select → forecast.

Output tables (all DataFrames):
* ``profiles``        – demand characteristics per SKU
* ``backtest``        – one row per SKU × model × fold
* ``selection``       – chosen model, baseline, accuracy, FVA, error std per SKU
* ``forecasts``       – 90-day daily forecasts (selected + baseline) with 80/95% intervals, network level
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

from supplyiq.forecasting.backtest import backtest_local, fold_record, rolling_origin_splits
from supplyiq.forecasting.characteristics import profile_demand
from supplyiq.forecasting.ml_model import GlobalRandomForest
from supplyiq.forecasting.models import cap_outliers, make_model
from supplyiq.forecasting.selection import baseline_model, candidate_models, pooled_scores, select_model
from supplyiq.logging_config import get_logger

log = get_logger("forecasting")
HORIZONS = [7, 14, 30, 60, 90]
FORECAST_DAYS = 90


def _local_job(args) -> list[dict]:
    sku, y, models, horizon, folds, annual = args
    return backtest_local(sku, y, models, horizon, folds, annual)


def _rf_backtest(series: dict[str, pd.Series], categories: dict[str, str], rf_skus: set[str], horizon: int,
                 folds: int, seed: int) -> list[dict]:
    """Backtest the global RF: one global fit per fold origin using only data before the origin."""
    if not rf_skus:
        return []
    n_max = max(len(s) for s in series.values())
    end = max(s.index[-1] for s in series.values())
    out = []
    for split in rolling_origin_splits(n_max, horizon, folds):
        origin = end - pd.Timedelta(days=n_max - split.train_end - 1)  # last training day
        train = {k: v.loc[:origin] for k, v in series.items() if len(v.loc[:origin]) >= 60}
        train = {k: cap_outliers(v) for k, v in train.items()}
        rf = GlobalRandomForest(seed=seed).fit(train, categories)
        preds = rf.predict(horizon)
        for sku in rf_skus:
            if sku not in preds:
                continue
            test = series[sku].loc[origin + pd.Timedelta(days=1): origin + pd.Timedelta(days=horizon)]
            if len(test) != horizon:
                continue
            assert test.index[0] > origin
            out.append(fold_record(sku, "RandomForest", split, test.index[0], test.values, preds[sku]))
        log.info("RF backtest fold %d done (origin %s)", split.fold, origin.date())
    return out


def prediction_intervals(fc: np.ndarray, rmse: float, mean_level: float) -> dict[str, np.ndarray]:
    """Empirical, backtest-calibrated intervals.

    sigma_t = RMSE_backtest × sqrt(f_t / mean_level) (Poisson-like heteroscedasticity, clipped)
              × sqrt(1 + h/90) (uncertainty grows with horizon)
    """
    h = np.arange(1, len(fc) + 1)
    rel = np.sqrt(np.clip(fc / max(mean_level, 1e-6), 0.25, 4.0)) if mean_level > 0 else np.ones_like(fc)
    sigma = rmse * rel * np.sqrt(1 + h / 90)
    out = {}
    for lvl, tag in ((0.80, "80"), (0.95, "95")):
        z = norm.ppf(0.5 + lvl / 2)
        out[f"lower_{tag}"] = np.clip(fc - z * sigma, 0, None)
        out[f"upper_{tag}"] = fc + z * sigma
    return out


def run_forecasting(series: dict[str, pd.Series], categories: dict[str, str], horizon: int = 28, folds: int = 3,
                    n_jobs: int = 1, seed: int = 42, use_rf: bool = True, use_sarima: bool = True,
                    forecast_days: int = FORECAST_DAYS) -> dict[str, pd.DataFrame]:
    end = max(s.index[-1] for s in series.values())
    first_origin = end - pd.Timedelta(days=horizon * folds)

    # 1. characterise demand using only data before the first backtest origin (no peeking at test windows)
    profiles = {}
    for sku, y in series.items():
        pre = y.loc[:first_origin]
        prof = profile_demand(sku, pre if len(pre) >= 28 else y)
        nz = np.flatnonzero(y.values > 0)
        prof.history_days = int(len(y) - nz[0]) if len(nz) else 0
        profiles[sku] = prof
    prof_df = pd.DataFrame([p.as_dict() for p in profiles.values()])

    # 2. backtest local candidates (parallel)
    cands = {s: candidate_models(p, use_sarima) for s, p in profiles.items()}
    jobs = [(s, series[s], [m for m in cands[s] if m != "RandomForest"], horizon, folds,
             profiles[s].annual_seasonality) for s in series]
    log.info("Backtesting %d SKUs on %d worker(s)", len(jobs), n_jobs)
    records: list[dict] = []
    if n_jobs > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for r in ex.map(_local_job, jobs, chunksize=8):
                records.extend(r)
    else:
        for j in jobs:
            records.extend(_local_job(j))
    rf_skus = {s for s, c in cands.items() if "RandomForest" in c} if use_rf else set()
    records.extend(_rf_backtest(series, categories, rf_skus, horizon, folds, seed))
    bt = pd.DataFrame(records)
    scores = pooled_scores(bt)

    # 3. select model per SKU (validated, parsimonious)
    sel_rows = []
    for sku, prof in profiles.items():
        sc = scores[scores["sku_id"] == sku]
        base = baseline_model(prof)
        model, reason = select_model(sc, base)
        r_sel = sc[sc["model"] == model]
        r_base = sc[sc["model"] == base]
        w_sel = float(r_sel["wape"].iloc[0]) if len(r_sel) and pd.notna(r_sel["wape"].iloc[0]) else None
        w_base = float(r_base["wape"].iloc[0]) if len(r_base) and pd.notna(r_base["wape"].iloc[0]) else None
        rmse_sel = float(r_sel["rmse"].iloc[0]) if len(r_sel) else float(series[sku].iloc[-90:].std() or 0.0)
        sel_rows.append(dict(
            sku_id=sku, demand_class=prof.demand_class, adi=min(prof.adi, 99.0), cv2=prof.cv2, has_trend=prof.has_trend,
            trend_slope_pct=prof.trend_slope_pct, weekly_seasonality=prof.weekly_seasonality,
            annual_seasonality=prof.annual_seasonality, history_days=prof.history_days,
            candidate_models=",".join(cands[sku]), selected_model=model, baseline_model=base,
            wape_selected=w_sel, wape_baseline=w_base,
            bias_selected=float(r_sel["bias"].iloc[0]) if len(r_sel) and pd.notna(r_sel["bias"].iloc[0]) else None,
            mae_selected=float(r_sel["mae"].iloc[0]) if len(r_sel) else None, rmse_selected=rmse_sel,
            fva_pct=((w_base - w_sel) / w_base) if (w_base and w_sel is not None) else None,
            error_std_daily=rmse_sel, selection_reason=reason))
    selection = pd.DataFrame(sel_rows)

    # 4. final forecasts – refit selected and baseline models on all data
    future = pd.date_range(end + pd.Timedelta(days=1), periods=forecast_days, freq="D")
    rf_final = None
    if use_rf and (selection["selected_model"] == "RandomForest").any():
        train = {k: cap_outliers(v) for k, v in series.items() if len(v) >= 60}
        rf_final = GlobalRandomForest(seed=seed).fit(train, categories).predict(forecast_days)
    fc_rows = []
    for row in selection.itertuples():
        y = cap_outliers(series[row.sku_id])
        annual = bool(row.annual_seasonality) and len(y) >= 540
        for model in dict.fromkeys([row.selected_model, row.baseline_model]):
            if model == "RandomForest":
                fc = rf_final[row.sku_id]
            else:
                fc = make_model(model, annual).fit(y).predict(forecast_days)
            fc = np.clip(np.nan_to_num(fc), 0, None)
            iv = prediction_intervals(fc, row.error_std_daily, float(y.iloc[-90:].mean()))
            fc_rows.append(pd.DataFrame({"sku_id": row.sku_id, "warehouse_id": "ALL", "date": future,
                                         "horizon_day": np.arange(1, forecast_days + 1),
                                         "model": model, "forecast": fc, **iv}))
    forecasts = pd.concat(fc_rows, ignore_index=True)
    log.info("Forecasting complete: %d SKUs, models selected: %s", len(selection),
             selection["selected_model"].value_counts().to_dict())
    return dict(profiles=prof_df, backtest=bt, selection=selection, forecasts=forecasts)


def disaggregate_to_warehouses(forecasts: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Top-down split of network forecasts to warehouses using recent demand shares.

    Point forecasts scale linearly with the share. Interval half-widths scale with sqrt(share),
    because a smaller warehouse series is relatively noisier than the network total.
    """
    fc = forecasts[forecasts["warehouse_id"] == "ALL"].drop(columns="warehouse_id")
    out = fc.merge(shares, on="sku_id")
    net = out["forecast"].to_numpy()
    out["forecast"] = net * out["share"]
    for tag in ("80", "95"):
        half = (out[f"upper_{tag}"] - net) * np.sqrt(out["share"])
        out[f"lower_{tag}"] = np.clip(out["forecast"] - half, 0, None)
        out[f"upper_{tag}"] = out["forecast"] + half
    return out.drop(columns="share")


def horizon_totals(forecasts: pd.DataFrame, model_col: str = "model") -> pd.DataFrame:
    """Total forecast demand per SKU for each standard horizon (7/14/30/60/90 days)."""
    rows = []
    for h in HORIZONS:
        t = forecasts[forecasts["horizon_day"] <= h].groupby(["sku_id", model_col])["forecast"].sum().reset_index()
        t["horizon"] = h
        rows.append(t)
    return pd.concat(rows, ignore_index=True)
