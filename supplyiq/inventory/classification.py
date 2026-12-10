"""ABC-XYZ inventory segmentation.

ABC – *value* (Pareto) dimension
    Annual consumption value = last-365-day demand × unit cost. SKUs are ranked
    by value; A = SKUs making up the first 80% of cumulative value, B = next 15%,
    C = last 5%.

XYZ – *variability* dimension
    Coefficient of variation (CV = σ / μ) of **weekly** demand over the last 52
    weeks: X < 0.5 (stable), 0.5 ≤ Y < 1.0 (variable or seasonal), Z ≥ 1.0
    (highly variable / intermittent). Weekly buckets remove the weekday effect,
    which is predictable and should not count as variability.

Limitation (documented for interviews): raw-demand CV treats *predictable*
seasonality as variability – a perfectly forecastable Christmas item lands in
Y/Z. We therefore also report a "forecastability CV" (backtest RMSE ÷ mean
demand) so planners can see when a Z item is in fact well forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ABC_THRESHOLDS = (0.80, 0.95)
XYZ_THRESHOLDS = (0.5, 1.0)


def abc_classify(values: pd.Series, thresholds: tuple[float, float] = ABC_THRESHOLDS) -> pd.DataFrame:
    """``values`` = annual consumption value indexed by SKU. Returns value, share, cumulative share, class."""
    v = values.fillna(0).clip(lower=0).sort_values(ascending=False)
    total = v.sum()
    df = pd.DataFrame({"annual_value": v})
    df["value_share"] = v / total if total > 0 else 0.0
    # cumulative share *before* the item: the item that crosses 80% is still an A item
    df["cum_share"] = df["value_share"].cumsum()
    prev = df["cum_share"] - df["value_share"]
    df["abc_class"] = np.where(prev < thresholds[0], "A", np.where(prev < thresholds[1], "B", "C"))
    df.loc[df["annual_value"] <= 0, "abc_class"] = "C"
    df.index.name = values.index.name or "sku_id"
    return df


def coefficient_of_variation(weekly: np.ndarray) -> float:
    w = np.asarray(weekly, dtype=float)
    if len(w) == 0 or w.mean() <= 0:
        return float("inf")
    return float(w.std(ddof=0) / w.mean())


def xyz_class(cv: float, thresholds: tuple[float, float] = XYZ_THRESHOLDS) -> str:
    if cv < thresholds[0]:
        return "X"
    if cv < thresholds[1]:
        return "Y"
    return "Z"


def classify_skus(daily: pd.DataFrame, unit_cost: pd.Series, as_of: pd.Timestamp,
                  abc_thresholds=ABC_THRESHOLDS, xyz_thresholds=XYZ_THRESHOLDS) -> pd.DataFrame:
    """``daily`` – network demand (sku_id, date, demand). Returns one row per SKU with ABC, XYZ and segment."""
    d = daily[(daily["date"] > as_of - pd.Timedelta(days=364)) & (daily["date"] <= as_of)].copy()
    annual_units = d.groupby("sku_id")["demand"].sum()
    # annualise SKUs with less than a year of history (new products)
    days_present = d.groupby("sku_id")["date"].nunique()
    annual_units = annual_units * (364 / days_present.clip(lower=28))
    value = (annual_units * unit_cost.reindex(annual_units.index)).rename("annual_value")
    abc = abc_classify(value, abc_thresholds)
    d["week"] = d["date"].dt.to_period("W")
    weekly = d.groupby(["sku_id", "week"])["demand"].sum()
    cv = weekly.groupby(level=0).apply(lambda s: coefficient_of_variation(s.values)).rename("cv_weekly")
    out = abc.join(annual_units.rename("annual_units")).join(cv)
    out["xyz_class"] = out["cv_weekly"].apply(lambda c: xyz_class(c, xyz_thresholds))
    out["segment"] = out["abc_class"] + out["xyz_class"]
    out["weeks_of_history"] = (days_present / 7).round(1).reindex(out.index)
    return out.reset_index()


def segment_matrix(classified: pd.DataFrame, value_col: str = "annual_value") -> pd.DataFrame:
    """3×3 ABC-XYZ matrix of SKU counts and value share."""
    counts = pd.crosstab(classified["abc_class"], classified["xyz_class"]).reindex(index=list("ABC"), columns=list("XYZ"),
                                                                                   fill_value=0)
    value = classified.pivot_table(index="abc_class", columns="xyz_class", values=value_col, aggfunc="sum",
                                   fill_value=0).reindex(index=list("ABC"), columns=list("XYZ"), fill_value=0)
    return counts, value / value.values.sum()
