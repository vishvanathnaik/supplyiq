"""Forecast metrics, rolling-origin splits (no look-ahead), demand characterisation and model selection."""
import numpy as np
import pandas as pd
import pytest

from supplyiq.forecasting import metrics as m
from supplyiq.forecasting.backtest import backtest_local, rolling_origin_splits
from supplyiq.forecasting.characteristics import adi_cv2, detect_trend, profile_demand, sbc_class
from supplyiq.forecasting.selection import candidate_models, pooled_scores, select_model


def test_basic_metrics():
    a, f = np.array([10, 20, 30, 40]), np.array([12, 18, 33, 37])
    assert m.mae(a, f) == pytest.approx(2.5)
    assert m.rmse(a, f) == pytest.approx(np.sqrt((4 + 4 + 9 + 9) / 4))
    assert m.wape(a, f) == pytest.approx(10 / 100)
    assert m.bias(a, f) == pytest.approx(0.0)
    assert m.accuracy(a, f) == pytest.approx(0.9)


def test_bias_sign_convention():
    assert m.bias([10, 10], [12, 12]) == pytest.approx(0.2)  # over-forecast is positive
    assert m.bias([10, 10], [8, 8]) == pytest.approx(-0.2)


def test_wape_and_mape_undefined_cases():
    assert m.wape([0, 0, 0], [1, 2, 3]) is None
    # MAPE not reported for intermittent actuals (division by zero / explosion)
    assert m.mape([0, 0, 5, 0, 0], [1, 1, 4, 1, 1]) is None
    assert m.mape([10, 20], [11, 18]) == pytest.approx((0.1 + 0.1) / 2)


def test_fva():
    assert m.fva(0.5, 0.4) == pytest.approx(0.2)
    assert m.fva(None, 0.4) is None


def test_aggregate_from_sums_equals_pooled_metric():
    a1, f1 = np.array([10., 0, 5]), np.array([8., 1, 5])
    a2, f2 = np.array([20., 30]), np.array([25., 28])
    a, f = np.r_[a1, a2], np.r_[f1, f2]
    sums = [(len(x), x.sum(), np.abs(y - x).sum(), ((y - x) ** 2).sum(), (y - x).sum()) for x, y in ((a1, f1), (a2, f2))]
    tot = [sum(s[i] for s in sums) for i in range(5)]
    agg = m.aggregate_from_sums(*tot)
    assert agg["wape"] == pytest.approx(m.wape(a, f))
    assert agg["rmse"] == pytest.approx(m.rmse(a, f))


def test_rolling_origin_splits_are_chronological_and_non_overlapping():
    splits = rolling_origin_splits(n=400, horizon=28, folds=3)
    assert [s.fold for s in splits] == [1, 2, 3]
    assert splits[-1].test_end == 400
    for s in splits:
        assert s.train_end < s.test_end
        assert s.test_end - s.train_end == 28
    for a, b in zip(splits, splits[1:]):
        assert b.train_end == a.test_end  # expanding window, next origin right after previous test


def test_rolling_origin_skips_folds_without_enough_history():
    assert len(rolling_origin_splits(n=60, horizon=28, folds=3)) == 1


def test_backtest_has_no_leakage(smooth_series):
    """Changing values inside a test window must not change that fold's forecast."""
    y = smooth_series.iloc[:400]
    rec1 = pd.DataFrame(backtest_local("X", y, ["MovingAverage", "SES"], 28, 3))
    y2 = y.copy()
    y2.iloc[-28:] = y2.iloc[-28:] * 10  # tamper with the last test window only
    rec2 = pd.DataFrame(backtest_local("X", y2, ["MovingAverage", "SES"], 28, 3))
    last1, last2 = rec1[rec1.fold == 3], rec2[rec2.fold == 3]
    # forecast = actual + error; forecasts must be identical
    f1 = (last1["error_sum"] + last1["actual_sum"]).to_numpy()
    f2 = (last2["error_sum"] + last2["actual_sum"]).to_numpy()
    assert np.allclose(f1, f2)
    assert rec1[rec1.fold < 3]["error_sum"].tolist() == rec2[rec2.fold < 3]["error_sum"].tolist()


def test_sbc_classification():
    assert sbc_class(1.0, 0.2) == "smooth"
    assert sbc_class(1.0, 0.8) == "erratic"
    assert sbc_class(2.0, 0.2) == "intermittent"
    assert sbc_class(2.0, 0.8) == "lumpy"
    adi, cv2 = adi_cv2(np.array([0, 0, 4, 0, 0, 4, 0, 0, 4]))
    assert adi == pytest.approx(3.0) and cv2 == pytest.approx(0.0)


def test_profile_detects_intermittent_and_smooth(smooth_series, intermittent_series):
    assert profile_demand("A", smooth_series).demand_class == "smooth"
    assert profile_demand("B", intermittent_series).demand_class in ("intermittent", "lumpy")


def test_profile_new_product_and_zero_demand(daily_index):
    new = pd.Series(0.0, index=daily_index)
    new.iloc[-60:] = 5
    assert profile_demand("N", new).demand_class == "new"
    zero = pd.Series(0.0, index=daily_index)
    p = profile_demand("Z", zero)
    assert p.demand_class == "no_demand"


def test_trend_detection(daily_index):
    rng = np.random.default_rng(3)
    t = np.arange(len(daily_index))
    up = pd.Series(rng.poisson(20 + t * 0.05), index=daily_index, dtype=float)
    flat = pd.Series(rng.poisson(20, len(t)), index=daily_index, dtype=float)
    assert detect_trend(up)[0] is True and detect_trend(up)[1] > 0.1
    assert detect_trend(flat)[0] is False


def test_candidate_models_depend_on_profile(smooth_series, intermittent_series):
    smooth = candidate_models(profile_demand("A", smooth_series))
    inter = candidate_models(profile_demand("B", intermittent_series))
    assert "CrostonSBA" in inter and "HoltWinters" not in inter
    assert "HoltWinters" in smooth and "CrostonSBA" not in smooth


def _scores(rows):
    df = pd.DataFrame(rows, columns=["sku_id", "model", "fold", "n_obs", "actual_sum", "abs_error_sum", "sq_error_sum",
                                     "error_sum"])
    return pooled_scores(df)


def test_selection_prefers_simpler_model_within_tolerance():
    s = _scores([("A", "HoltWinters", 1, 28, 1000, 300, 0, 0), ("A", "SES", 1, 28, 1000, 305, 0, 0),
                 ("A", "SeasonalNaive", 1, 28, 1000, 450, 0, 0)])
    model, reason = select_model(s, "SeasonalNaive")
    assert model == "SES"
    assert "simpler" in reason


def test_selection_excludes_heavily_biased_model():
    # Naive forecasts zero -> WAPE 100% but bias -100%: never acceptable; the biased "best" is skipped
    s = _scores([("A", "Naive", 1, 28, 100, 40, 0, -40), ("A", "CrostonSBA", 1, 28, 100, 60, 0, 5)])
    model, reason = select_model(s, "MovingAverage")
    assert model == "CrostonSBA"
    assert "Excluded" in reason


def test_selection_with_no_demand_defaults_safely():
    s = _scores([("A", "SES", 1, 28, 0, 0, 0, 0)])
    assert select_model(s, "MovingAverage")[0] == "MovingAverage"
