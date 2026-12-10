"""Demand characterisation – decides *which* models are appropriate for a SKU.

* **Syntetos–Boylan–Croston (SBC) classification** using
  ADI (average inter-demand interval) and CV² (squared coefficient of variation
  of non-zero demand sizes):

  ============  ===========  ============
  class         ADI          CV²
  ============  ===========  ============
  smooth        < 1.32       < 0.49
  erratic       < 1.32       ≥ 0.49
  intermittent  ≥ 1.32       < 0.49
  lumpy         ≥ 1.32       ≥ 0.49
  ============  ===========  ============

  Computed on the **daily** series of the last 365 days, i.e. the granularity
  we forecast at. A SKU selling ~1 unit/day has many zero days and *is*
  intermittent at daily level, so Croston-type methods are appropriate for it.

* **Trend** – OLS slope of weekly demand on time; flagged when p < 0.01 and the
  implied annual change exceeds ±10% of the mean.
* **Weekly seasonality** – share of daily variance explained by day-of-week means.
* **Annual seasonality** – correlation of the week-of-year profile between
  consecutive years plus a minimum amplitude; needs ≥ 2 years of history.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49
NEW_PRODUCT_DAYS = 120


@dataclass
class DemandProfile:
    sku_id: str
    history_days: int
    adi: float
    cv2: float
    demand_class: str  # smooth / erratic / intermittent / lumpy / new / no_demand
    has_trend: bool
    trend_slope_pct: float  # % change per year relative to mean
    weekly_seasonality: bool
    weekly_strength: float
    annual_seasonality: bool
    annual_corr: float
    mean_daily: float
    zero_share_daily: float

    def as_dict(self) -> dict:
        return asdict(self)


def adi_cv2(values: np.ndarray) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    nz = v[v > 0]
    if len(nz) == 0:
        return float("inf"), 0.0
    adi = len(v) / len(nz)
    cv2 = float((nz.std(ddof=0) / nz.mean()) ** 2) if len(nz) > 1 else 0.0
    return float(adi), cv2


def sbc_class(adi: float, cv2: float) -> str:
    if adi < ADI_CUTOFF:
        return "smooth" if cv2 < CV2_CUTOFF else "erratic"
    return "intermittent" if cv2 < CV2_CUTOFF else "lumpy"


def detect_trend(y: pd.Series) -> tuple[bool, float]:
    weekly = y.resample("W").sum().iloc[1:-1] if len(y) > 21 else y
    if len(weekly) < 12 or weekly.mean() <= 0:
        return False, 0.0
    t = np.arange(len(weekly), dtype=float)
    x = t - t.mean()
    slope = float(np.sum(x * (weekly.values - weekly.mean())) / np.sum(x ** 2))
    resid = weekly.values - (weekly.mean() + slope * x)
    se = np.sqrt(np.sum(resid ** 2) / (len(t) - 2) / np.sum(x ** 2))
    tstat = slope / se if se > 0 else 0.0
    pct_per_year = slope * 52 / weekly.mean()
    from scipy import stats

    p = 2 * (1 - stats.t.cdf(abs(tstat), df=len(t) - 2))
    return bool(p < 0.01 and abs(pct_per_year) > 0.10), float(pct_per_year)


def weekly_seasonality_strength(y: pd.Series) -> float:
    if len(y) < 28 or y.var() == 0:
        return 0.0
    recent = y.iloc[-364:]
    dow_mean = recent.groupby(recent.index.dayofweek).transform("mean")
    return float(max(0.0, 1 - np.var(recent - dow_mean) / np.var(recent)))


def annual_seasonality(y: pd.Series) -> tuple[bool, float]:
    if len(y) < 2 * 365:
        return False, 0.0
    w = y.iloc[-728:].resample("W").sum()
    if len(w) < 104 or w.sum() == 0:
        return False, 0.0
    y1, y2 = w.iloc[-104:-52].values, w.iloc[-52:].values
    sm = lambda a: pd.Series(a).rolling(3, center=True, min_periods=1).mean().values  # noqa: E731
    a, b = sm(y1), sm(y2)
    if a.std() == 0 or b.std() == 0:
        return False, 0.0
    corr = float(np.corrcoef(a, b)[0, 1])
    profile = (a / a.mean() + b / b.mean()) / 2
    amplitude = float(np.percentile(profile, 90) / max(np.percentile(profile, 10), 1e-6))
    return bool(corr > 0.6 and amplitude > 1.6), corr


def profile_demand(sku_id: str, y: pd.Series) -> DemandProfile:
    """Characterise a daily demand series (index = DatetimeIndex)."""
    y = y.astype(float)
    # ignore leading zeros (pre-launch)
    nz_idx = np.flatnonzero(y.values > 0)
    if len(nz_idx) == 0:
        return DemandProfile(sku_id, len(y), float("inf"), 0.0, "no_demand", False, 0.0, False, 0.0, False, 0.0, 0.0, 1.0)
    y = y.iloc[nz_idx[0]:]
    n = len(y)
    adi, cv2 = adi_cv2(y.values[-365:])
    cls = "new" if n < NEW_PRODUCT_DAYS else sbc_class(adi, cv2)
    has_trend, slope = detect_trend(y) if n >= 84 else (False, 0.0)
    ws = weekly_seasonality_strength(y)
    ann, corr = annual_seasonality(y)
    return DemandProfile(sku_id, n, adi, cv2, cls, has_trend, slope, ws > 0.15, ws, ann, corr,
                         float(y.iloc[-90:].mean()), float((y.values == 0).mean()))
