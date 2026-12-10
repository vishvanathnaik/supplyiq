"""Rolling-origin (walk-forward) backtesting.

For ``k`` folds and horizon ``h`` the origins are placed so that the last fold
ends on the last observed day::

    fold 1: train = y[: n-3h]   test = y[n-3h : n-2h]
    fold 2: train = y[: n-2h]   test = y[n-2h : n-h]
    fold 3: train = y[: n-h]    test = y[n-h : n]

Training data always ends strictly *before* the test window starts – never a
random split, which would let the model "see the future" of a time series.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from supplyiq.forecasting.models import cap_outliers, make_model

MIN_TRAIN_DAYS = 14


@dataclass(frozen=True)
class Split:
    fold: int
    train_end: int  # exclusive index
    test_end: int  # exclusive index

    def train(self, y: pd.Series) -> pd.Series:
        return y.iloc[: self.train_end]

    def test(self, y: pd.Series) -> pd.Series:
        return y.iloc[self.train_end: self.test_end]


def rolling_origin_splits(n: int, horizon: int, folds: int, min_train: int = MIN_TRAIN_DAYS) -> list[Split]:
    splits = []
    for i in range(folds):
        train_end = n - horizon * (folds - i)
        if train_end < min_train:
            continue
        splits.append(Split(fold=i + 1, train_end=train_end, test_end=train_end + horizon))
    return splits


def fold_record(sku: str, model: str, split: Split, origin_date, actual: np.ndarray, fc: np.ndarray) -> dict:
    e = fc - actual
    a_sum = float(actual.sum())
    n = len(actual)
    nz = actual > 0
    return dict(sku_id=sku, model=model, fold=split.fold, origin_date=pd.Timestamp(origin_date).date(), n_obs=n,
                actual_sum=a_sum, abs_error_sum=float(np.abs(e).sum()), sq_error_sum=float((e ** 2).sum()),
                error_sum=float(e.sum()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                wape=float(np.abs(e).sum() / a_sum) if a_sum > 0 else None,
                mape=float(np.mean(np.abs(e[nz]) / actual[nz])) if nz.mean() >= 0.8 else None,
                bias=float(e.sum() / a_sum) if a_sum > 0 else None)


def backtest_local(sku: str, y: pd.Series, models: list[str], horizon: int, folds: int,
                   annual_seasonal: bool = False) -> list[dict]:
    """Backtest every candidate local model on every fold. Returns one record per (model, fold)."""
    out = []
    for split in rolling_origin_splits(len(y), horizon, folds):
        train, test = split.train(y), split.test(y)
        assert train.index[-1] < test.index[0], "look-ahead: training data overlaps the test window"
        train_c = cap_outliers(train)
        for m in models:
            use_annual = annual_seasonal and len(train) >= 540
            fc = make_model(m, use_annual).fit(train_c).predict(len(test))
            out.append(fold_record(sku, m, split, test.index[0], test.values, fc))
    return out
