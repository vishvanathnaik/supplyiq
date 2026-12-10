"""Turn cleaned transactional data into the *demand signal* used by forecasting.

Key idea – **censored demand**: on a stockout day, ``units_sold`` is capped by
the stock that was available, so it under-states what customers wanted.
The demand signal is built as follows:

1. ``units_ordered`` (the order book) when it was captured – it records demand
   even when it could not be fulfilled.
2. ``units_sold`` on normal days when the order book value is missing.
3. On stockout days where lost demand was *not* captured, demand is imputed as
   ``max(units_sold, trailing 28-day mean of non-stockout days × weekday factor)``.
   The trailing window only uses **past** data, so this never leaks future
   information into the forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_demand_signal(demand: pd.DataFrame) -> pd.DataFrame:
    """Return demand_history with an added ``demand`` column and ``demand_imputed`` flag."""
    df = demand.sort_values(["sku_id", "warehouse_id", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    so = df["stockout_flag"].astype(bool)
    base = df["units_ordered"].where(df["units_ordered"].notna(), df["units_sold"])
    clean_obs = base.where(~so)  # only trust non-stockout days for the reference level
    g = clean_obs.groupby([df["sku_id"], df["warehouse_id"]])
    trailing = g.transform(lambda s: s.shift(1).rolling(28, min_periods=5).mean())
    dow = df["date"].dt.dayofweek
    # weekday factor from the series' own weekday shape, using *expanding past* data only
    wd_mean = clean_obs.groupby([df["sku_id"], df["warehouse_id"], dow]).transform(
        lambda s: s.shift(1).expanding(min_periods=3).mean())
    ser_mean = g.transform(lambda s: s.shift(1).expanding(min_periods=10).mean())
    wd_factor = (wd_mean / ser_mean.replace(0, np.nan)).clip(0.2, 3).fillna(1.0)
    need = so & df["units_ordered"].isna()
    est = np.maximum(df["units_sold"], (trailing * wd_factor).fillna(df["units_sold"]))
    df["demand"] = np.where(need, np.round(est, 1), base)
    df["demand_imputed"] = need
    return df


def network_daily_demand(signal: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the demand signal to SKU x day across warehouses (network level)."""
    agg = (signal.groupby(["sku_id", "date"], as_index=False)
           .agg(demand=("demand", "sum"), units_sold=("units_sold", "sum"),
                stockout_any=("stockout_flag", "max"), promo=("promo_flag", "max")))
    return agg


def to_series_dict(network: pd.DataFrame) -> dict[str, pd.Series]:
    """SKU -> daily demand Series with a complete DatetimeIndex (missing days filled with 0)."""
    out = {}
    for sku, g in network.groupby("sku_id"):
        s = g.set_index("date")["demand"].sort_index()
        idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
        out[sku] = s.reindex(idx, fill_value=0.0).astype(float)
    return out


def warehouse_shares(signal: pd.DataFrame, lookback_days: int = 90) -> pd.DataFrame:
    """Share of each warehouse in a SKU's recent demand – used to disaggregate network forecasts."""
    end = signal["date"].max()
    recent = signal[signal["date"] > end - pd.Timedelta(days=lookback_days)]
    tot = recent.groupby(["sku_id", "warehouse_id"])["demand"].sum().reset_index()
    tot["share"] = tot["demand"] / tot.groupby("sku_id")["demand"].transform("sum")
    # SKUs with no recent demand: equal split across the warehouses that stock them
    n = tot.groupby("sku_id")["warehouse_id"].transform("count")
    tot["share"] = tot["share"].fillna(1.0 / n)
    return tot[["sku_id", "warehouse_id", "share"]]
