"""Global machine-learning forecaster (Random Forest).

One model is trained across *all* SKUs ("global" model) rather than one model
per SKU. Each series is divided by its own recent scale so that a SKU selling
2 units/day and one selling 200 units/day share the same patterns.

Features for target day *t* only use information available at the end of day
*t−1* (lags, rolling statistics) plus calendar facts known in advance
(weekday, week-of-year, public holiday). Promotions are deliberately excluded
because no forward promotion calendar exists in the data – using historical
promo flags in the backtest would leak information the model would not have in
production.

Multi-step forecasts are produced *recursively*: each predicted day is appended
to the history and the features for the next day are recomputed.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from supplyiq.data.generator import build_calendar

LAGS = [1, 2, 3, 4, 5, 6, 7, 14, 21, 28]
MIN_HISTORY = 371
FEATURE_NAMES = ([f"lag_{l}" for l in LAGS] + ["mean_7", "mean_28", "std_28", "same_dow_4w", "zero_share_28",
                 "lag_364_win", "dow", "woy_sin", "woy_cos", "is_holiday", "category", "log_scale"])


def _calendar_feats(dates: pd.DatetimeIndex) -> np.ndarray:
    cal = build_calendar(str(dates.min().date()), str(dates.max().date())).set_index("date")
    hol = cal.loc[dates, "is_holiday"].values.astype(float)
    woy = dates.isocalendar().week.values.astype(float)
    return np.column_stack([dates.dayofweek.values, np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52), hol])


def _hist_feats(H: np.ndarray) -> np.ndarray:
    """Features from a history matrix H (S x L, last column = most recent day, already scaled)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _hist_feats_impl(H)


def _hist_feats_impl(H: np.ndarray) -> np.ndarray:
    L = H.shape[1]
    cols = [H[:, L - l] for l in LAGS]
    last7, last28 = H[:, -7:], H[:, -28:]
    cols += [np.nanmean(last7, 1), np.nanmean(last28, 1), np.nanstd(last28, 1),
             np.nanmean(H[:, [L - 7, L - 14, L - 21, L - 28]], 1), np.mean(last28 == 0, 1)]
    if L >= MIN_HISTORY:
        win = H[:, L - 371:L - 357]
        cols.append(np.where(np.all(np.isnan(win), 1), -1, np.nanmean(win, 1)))
    else:
        cols.append(np.full(H.shape[0], -1.0))
    return np.column_stack(cols)


class GlobalRandomForest:
    name = "RandomForest"

    def __init__(self, n_estimators: int = 80, max_depth: int = 14, train_days: int = 240, seed: int = 42,
                 n_jobs: int = -1):
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=5, max_features=0.5,
                           max_samples=0.5, n_jobs=n_jobs, random_state=seed)
        self.train_days = train_days

    def fit(self, series: dict[str, pd.Series], categories: dict[str, str]) -> "GlobalRandomForest":
        """``series`` must all end on the same date (the forecast origin)."""
        self.skus_ = list(series)
        end = max(s.index[-1] for s in series.values())
        start = min(s.index[0] for s in series.values())
        idx = pd.date_range(start, end, freq="D")
        M = np.vstack([s.reindex(idx).values for s in series.values()])  # NaN before introduction
        self.scale_ = np.maximum(np.nanmean(M[:, -91:], axis=1), 0.05)
        self.scale_ = np.where(np.isnan(self.scale_), 0.05, self.scale_)
        Ms = M / self.scale_[:, None]
        cats = sorted(set(categories.values()))
        self.cat_code_ = np.array([cats.index(categories[s]) for s in self.skus_], dtype=float)
        self.cats_ = cats
        cal = _calendar_feats(idx)
        X_parts, y_parts = [], []
        T = len(idx)
        first_t = max(29, T - self.train_days)
        for t in range(first_t, T):
            H = Ms[:, :t]
            target = Ms[:, t]
            ok = ~np.isnan(target) & ~np.isnan(H[:, -28:]).any(1)
            if not ok.any():
                continue
            X = np.column_stack([_hist_feats(H[ok]), np.tile(cal[t], (ok.sum(), 1)), self.cat_code_[ok],
                                 np.log(self.scale_[ok])])
            X_parts.append(X)
            y_parts.append(target[ok])
        X_all = np.nan_to_num(np.vstack(X_parts), nan=-1.0)
        y_all = np.concatenate(y_parts)
        # cap extreme scaled targets (bulk orders) so they do not dominate the trees
        y_all = np.minimum(y_all, np.percentile(y_all, 99.9))
        self.model_ = RandomForestRegressor(**self.params).fit(X_all, y_all)
        self.history_ = Ms
        self.end_ = end
        return self

    def predict(self, h: int) -> dict[str, np.ndarray]:
        future = pd.date_range(self.end_ + pd.Timedelta(days=1), periods=h, freq="D")
        cal = _calendar_feats(future)
        H = np.nan_to_num(self.history_[:, -400:], nan=0.0)
        preds = np.zeros((len(self.skus_), h))
        for k in range(h):
            X = np.column_stack([_hist_feats(H), np.tile(cal[k], (H.shape[0], 1)), self.cat_code_, np.log(self.scale_)])
            p = np.clip(self.model_.predict(np.nan_to_num(X, nan=-1.0)), 0, None)
            preds[:, k] = p
            H = np.column_stack([H[:, 1:], p])
        preds *= self.scale_[:, None]
        return {s: preds[i] for i, s in enumerate(self.skus_)}

    def feature_importance(self) -> pd.Series:
        return pd.Series(self.model_.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
