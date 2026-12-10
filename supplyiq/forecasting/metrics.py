"""Forecast accuracy metrics.

Conventions (forecast ``f``, actual ``a``, error ``e = f - a``):

* **MAE**  = mean(|e|)                      – units; easy to explain, scale-dependent.
* **RMSE** = sqrt(mean(e²))                 – penalises large misses; feeds safety stock.
* **WAPE** = Σ|e| / Σa                      – volume-weighted %; robust to zero-demand days.
* **MAPE** = mean(|e| / a) over a > 0       – only reported when ≥ 80% of days have a > 0,
                                               otherwise it explodes and is mathematically misleading.
* **Bias** = Σe / Σa                        – positive = over-forecasting (excess stock),
                                               negative = under-forecasting (stockout risk).
* **Accuracy** = max(0, 1 − WAPE)           – the "forecast accuracy %" planners usually quote.
* **FVA** (Forecast Value Added) = (WAPE_baseline − WAPE_model) / WAPE_baseline.
"""
from __future__ import annotations

import numpy as np

MAPE_MIN_NONZERO_SHARE = 0.8


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def mae(actual, forecast) -> float:
    a, f = _arr(actual), _arr(forecast)
    return float(np.mean(np.abs(f - a))) if len(a) else float("nan")


def rmse(actual, forecast) -> float:
    a, f = _arr(actual), _arr(forecast)
    return float(np.sqrt(np.mean((f - a) ** 2))) if len(a) else float("nan")


def wape(actual, forecast) -> float | None:
    a, f = _arr(actual), _arr(forecast)
    denom = np.sum(np.abs(a))
    if denom == 0:
        return None  # undefined: no demand in the window
    return float(np.sum(np.abs(f - a)) / denom)


def mape(actual, forecast) -> float | None:
    a, f = _arr(actual), _arr(forecast)
    if len(a) == 0:
        return None
    nz = a > 0
    if nz.mean() < MAPE_MIN_NONZERO_SHARE:
        return None
    return float(np.mean(np.abs(f[nz] - a[nz]) / a[nz]))


def bias(actual, forecast) -> float | None:
    a, f = _arr(actual), _arr(forecast)
    denom = np.sum(np.abs(a))
    if denom == 0:
        return None
    return float(np.sum(f - a) / denom)


def accuracy(actual, forecast) -> float | None:
    w = wape(actual, forecast)
    return None if w is None else max(0.0, 1.0 - w)


def fva(wape_baseline: float | None, wape_model: float | None) -> float | None:
    """Relative improvement of a model over the baseline (positive = model adds value)."""
    if wape_baseline is None or wape_model is None or wape_baseline == 0:
        return None
    return float((wape_baseline - wape_model) / wape_baseline)


def all_metrics(actual, forecast) -> dict:
    return dict(mae=mae(actual, forecast), rmse=rmse(actual, forecast), wape=wape(actual, forecast),
                mape=mape(actual, forecast), bias=bias(actual, forecast))


def aggregate_from_sums(n: float, actual_sum: float, abs_err: float, sq_err: float, err: float) -> dict:
    """Pool metrics across folds/SKUs from additive sums (the correct way – never average percentages)."""
    return dict(
        mae=abs_err / n if n else None,
        rmse=float(np.sqrt(sq_err / n)) if n else None,
        wape=abs_err / actual_sum if actual_sum else None,
        bias=err / actual_sum if actual_sum else None,
    )
