"""Forecasting models with a common interface.

Every *local* model implements ``fit(y) -> self`` and ``predict(h) -> np.ndarray``
where ``y`` is a daily ``pd.Series`` with a DatetimeIndex. Models only ever see
the training series they are given, which is what makes leakage-free
backtesting possible.

Complexity rank (used by the parsimony rule in model selection):
Naive 0 < SeasonalNaive 1 < MA 2 < WMA 3 < SES 4 = Croston-SBA 4 < TSB 5
< Holt-Winters 6 < SARIMA 7 < RandomForest 8.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", module="statsmodels")
try:  # convergence notes from statsmodels are expected on short/noisy series; the backtest judges the result
    from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=ValueWarning)
except ImportError:  # pragma: no cover
    pass


def cap_outliers(y: pd.Series, k: float = 6.0) -> pd.Series:
    """Winsorise extreme spikes using *training-window* median/MAD only (no look-ahead)."""
    v = y.values.astype(float)
    nz = v[v > 0]
    if len(nz) < 10:
        return y
    med = np.median(nz)
    mad = np.median(np.abs(nz - med)) * 1.4826
    cap = med + k * max(mad, 1.0)
    return pd.Series(np.minimum(v, cap), index=y.index)


class AnnualSeasonalIndex:
    """Classical multiplicative decomposition of annual seasonality.

    ratio_t = y_t / CMA365_t  (centred 365-day moving average = trend-cycle)
    index_w = mean ratio per ISO week-of-year, circularly smoothed, normalised to mean 1.
    Built from training data only.
    """

    def __init__(self, y: pd.Series):
        cma = y.rolling(365, center=True, min_periods=300).mean()
        ratio = (y / cma.replace(0, np.nan)).dropna()
        woy = ratio.index.isocalendar().week.clip(upper=52).astype(int)
        idx = ratio.groupby(woy.values).mean().reindex(range(1, 53))
        idx = idx.interpolate(limit_direction="both").fillna(1.0)
        ext = pd.concat([idx.iloc[-3:], idx, idx.iloc[:3]])
        sm = ext.rolling(5, center=True).mean().iloc[3:-3]
        sm = sm.clip(lower=0.05)
        self.index = sm / sm.mean()
        self.valid = cma.notna().sum() >= 200

    def factors(self, dates: pd.DatetimeIndex) -> np.ndarray:
        woy = dates.isocalendar().week.clip(upper=52).astype(int).values
        return self.index.reindex(woy).values


class BaseForecaster:
    name = "Base"
    complexity = 0

    def fit(self, y: pd.Series) -> "BaseForecaster":
        self.y_ = y.astype(float)
        self.last_date_ = y.index[-1]
        return self

    def future_index(self, h: int) -> pd.DatetimeIndex:
        return pd.date_range(self.last_date_ + pd.Timedelta(days=1), periods=h, freq="D")

    def predict(self, h: int) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError


class Naive(BaseForecaster):
    """Tomorrow = today. The simplest possible benchmark."""

    name, complexity = "Naive", 0

    def predict(self, h):
        return np.full(h, self.y_.iloc[-1])


class SeasonalNaive(BaseForecaster):
    """Same weekday last week – the standard *baseline* for daily retail data."""

    name, complexity = "SeasonalNaive", 1

    def predict(self, h):
        last = self.y_.values[-7:] if len(self.y_) >= 7 else np.full(7, self.y_.mean())
        return np.resize(last, h).astype(float)


class MovingAverage(BaseForecaster):
    name, complexity = "MovingAverage", 2

    def __init__(self, window: int = 28):
        self.window = window

    def predict(self, h):
        return np.full(h, self.y_.iloc[-self.window:].mean())


class WeightedMovingAverage(BaseForecaster):
    """Linearly increasing weights – recent days count more."""

    name, complexity = "WeightedMA", 3

    def __init__(self, window: int = 28):
        self.window = window

    def predict(self, h):
        v = self.y_.values[-self.window:]
        w = np.arange(1, len(v) + 1, dtype=float)
        return np.full(h, float(np.dot(v, w) / w.sum()))


class SES(BaseForecaster):
    """Simple exponential smoothing (level only); alpha optimised by statsmodels."""

    name, complexity = "SES", 4

    def fit(self, y):
        super().fit(y)
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing

        recent = self.y_.values[-365:]
        if np.ptp(recent) == 0:  # constant (e.g. all-zero) history: nothing to smooth
            self.level_ = float(recent[-1]) if len(recent) else 0.0
            return self
        try:
            self.model_ = SimpleExpSmoothing(self.y_.values[-365:], initialization_method="estimated").fit()
            self.level_ = float(self.model_.forecast(1)[0])
        except Exception:  # pragma: no cover - numerical fallback
            self.level_ = float(self.y_.iloc[-28:].mean())
        return self

    def predict(self, h):
        return np.full(h, max(self.level_, 0.0))


class HoltWinters(BaseForecaster):
    """Additive damped trend + additive weekly seasonality (period 7)."""

    name, complexity = "HoltWinters", 6

    def __init__(self, seasonal_periods: int = 7, trend: bool = True):
        self.seasonal_periods = seasonal_periods
        self.trend = trend

    def fit(self, y):
        super().fit(y)
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        train = self.y_.iloc[-540:]  # recent 18 months is plenty for weekly seasonality
        try:
            self.model_ = ExponentialSmoothing(
                train.values, trend="add" if self.trend else None, damped_trend=self.trend,
                seasonal="add", seasonal_periods=self.seasonal_periods, initialization_method="estimated",
            ).fit(optimized=True)
        except Exception:
            self.model_ = None
        return self

    def predict(self, h):
        if self.model_ is None:
            return SeasonalNaive().fit(self.y_).predict(h)
        return np.clip(self.model_.forecast(h), 0, None)


class SARIMA(BaseForecaster):
    """SARIMA(1,1,1)(1,0,1)[7] on the last 365 days (bounded run-time, weekly seasonal terms)."""

    name, complexity = "SARIMA", 7

    def fit(self, y):
        super().fit(y)
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        train = self.y_.iloc[-365:].values
        try:
            self.model_ = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7),
                                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=60)
        except Exception:
            self.model_ = None
        return self

    def predict(self, h):
        if self.model_ is None:
            return SeasonalNaive().fit(self.y_).predict(h)
        fc = np.asarray(self.model_.forecast(h))
        if not np.all(np.isfinite(fc)):
            return SeasonalNaive().fit(self.y_).predict(h)
        return np.clip(fc, 0, None)


class CrostonSBA(BaseForecaster):
    """Croston's method with the Syntetos–Boylan bias correction, for intermittent demand.

    Smooths non-zero demand size (z) and inter-demand interval (p) separately;
    forecast rate = (1 − α/2) · z / p.
    """

    name, complexity = "CrostonSBA", 4

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def fit(self, y):
        super().fit(y)
        v = self.y_.values
        nz = np.flatnonzero(v > 0)
        if len(nz) == 0:
            self.rate_ = 0.0
            return self
        z, p, q = v[nz[0]], float(nz[0] + 1), 1
        for t in range(nz[0] + 1, len(v)):
            if v[t] > 0:
                z = z + self.alpha * (v[t] - z)
                p = p + self.alpha * (q - p)
                q = 1
            else:
                q += 1
        self.rate_ = (1 - self.alpha / 2) * z / p
        return self

    def predict(self, h):
        return np.full(h, self.rate_)


class TSB(BaseForecaster):
    """Teunter–Syntetos–Babai: smooths demand *probability* every period, so it decays for dying items."""

    name, complexity = "TSB", 5

    def __init__(self, alpha: float = 0.1, beta: float = 0.05):
        self.alpha, self.beta = alpha, beta

    def fit(self, y):
        super().fit(y)
        v = self.y_.values
        nz = v[v > 0]
        z = nz[:5].mean() if len(nz) else 0.0
        prob = (v > 0).mean()
        for x in v:
            if x > 0:
                prob = prob + self.beta * (1 - prob)
                z = z + self.alpha * (x - z)
            else:
                prob = prob + self.beta * (0 - prob)
        self.rate_ = prob * z
        return self

    def predict(self, h):
        return np.full(h, self.rate_)


class AnnualSeasonalWrapper(BaseForecaster):
    """Deseasonalise -> forecast with a base model -> reseasonalise (for annual seasonal SKUs)."""

    def __init__(self, base: BaseForecaster):
        self.base = base
        self.name = base.name
        self.complexity = base.complexity

    def fit(self, y):
        super().fit(y)
        self.idx_ = AnnualSeasonalIndex(self.y_)
        f = self.idx_.factors(self.y_.index)
        self.base.fit(pd.Series(self.y_.values / f, index=self.y_.index))
        return self

    def predict(self, h):
        return np.clip(self.base.predict(h) * self.idx_.factors(self.future_index(h)), 0, None)


LOCAL_MODELS = {
    "Naive": Naive,
    "SeasonalNaive": SeasonalNaive,
    "MovingAverage": MovingAverage,
    "WeightedMA": WeightedMovingAverage,
    "SES": SES,
    "HoltWinters": HoltWinters,
    "SARIMA": SARIMA,
    "CrostonSBA": CrostonSBA,
    "TSB": TSB,
}
COMPLEXITY = {**{k: v.complexity for k, v in LOCAL_MODELS.items()}, "RandomForest": 8}
# models that benefit from the annual seasonal wrapper (level models + HW/SARIMA which only model weekly seasonality)
SEASONAL_WRAPPABLE = {"MovingAverage", "WeightedMA", "SES", "HoltWinters", "SARIMA"}


def make_model(name: str, annual_seasonal: bool = False) -> BaseForecaster:
    model = LOCAL_MODELS[name]()
    if annual_seasonal and name in SEASONAL_WRAPPABLE:
        return AnnualSeasonalWrapper(model)
    return model


def forecast_series(y: pd.Series, model_name: str, h: int, annual_seasonal: bool = False) -> np.ndarray:
    """Convenience helper: fit a local model on ``y`` (outliers capped) and forecast ``h`` days."""
    model = make_model(model_name, annual_seasonal)
    return model.fit(cap_outliers(y)).predict(h)
