"""Forecast models, ABC-XYZ, data generation, validation and censored-demand reconstruction."""
import numpy as np
import pandas as pd
import pytest

from supplyiq.data.generator import generate_dataset, inject_quality_issues
from supplyiq.data.preparation import build_demand_signal
from supplyiq.data.validation import validate_dataset, validate_table
from supplyiq.forecasting.models import LOCAL_MODELS, AnnualSeasonalIndex, cap_outliers, make_model
from supplyiq.inventory.classification import abc_classify, coefficient_of_variation, xyz_class


# ---------------------------------------------------------------- forecasting models
@pytest.mark.parametrize("name", sorted(LOCAL_MODELS))
def test_every_model_produces_finite_non_negative_forecasts(name, smooth_series):
    fc = make_model(name).fit(smooth_series.iloc[:450]).predict(30)
    assert len(fc) == 30
    assert np.all(np.isfinite(fc)) and np.all(fc >= 0)


@pytest.mark.parametrize("name", ["Naive", "MovingAverage", "SES", "CrostonSBA", "TSB"])
def test_models_handle_all_zero_history(name, daily_index):
    fc = make_model(name).fit(pd.Series(0.0, index=daily_index[:100])).predict(14)
    assert np.allclose(fc, 0)


def test_level_models_track_the_mean(smooth_series):
    mean = smooth_series.iloc[-28:].mean()
    assert make_model("MovingAverage").fit(smooth_series).predict(7).mean() == pytest.approx(mean, rel=0.01)


def test_croston_forecasts_demand_rate_for_intermittent(intermittent_series):
    fc = make_model("CrostonSBA").fit(intermittent_series).predict(28)
    rate = intermittent_series.iloc[-365:].mean()
    assert 0.4 * rate < fc.mean() < 1.8 * rate


def test_seasonal_naive_repeats_last_week(smooth_series):
    fc = make_model("SeasonalNaive").fit(smooth_series).predict(14)
    assert np.allclose(fc[:7], smooth_series.iloc[-7:].values)
    assert np.allclose(fc[7:], smooth_series.iloc[-7:].values)


def test_cap_outliers_only_caps_extremes(smooth_series):
    y = smooth_series.copy()
    y.iloc[100] = 10_000
    c = cap_outliers(y)
    assert c.iloc[100] < 1000
    assert (c.drop(c.index[100]) == y.drop(y.index[100])).all()


def test_annual_seasonal_index_recovers_pattern():
    idx = pd.date_range("2023-01-01", periods=3 * 365, freq="D")
    season = 1 + 0.6 * np.sin(2 * np.pi * idx.dayofyear / 365.25)
    y = pd.Series(np.random.default_rng(0).poisson(40 * season), index=idx, dtype=float)
    asi = AnnualSeasonalIndex(y)
    summer = asi.factors(pd.date_range("2026-04-01", periods=30)).mean()
    winter = asi.factors(pd.date_range("2026-10-01", periods=30)).mean()
    assert summer > 1.2 and winter < 0.8


# ---------------------------------------------------------------- ABC-XYZ
def test_abc_classification_thresholds():
    v = pd.Series([700, 150, 80, 40, 20, 10], index=list("abcdef"))
    out = abc_classify(v)
    # cumulative share before item: a=0 b=.70 c=.85 d=.93 e=.97 f=.99
    assert out["abc_class"].to_dict() == dict(a="A", b="A", c="B", d="B", e="C", f="C")
    assert out["value_share"].sum() == pytest.approx(1.0)


def test_abc_zero_value_is_c():
    assert abc_classify(pd.Series([100, 0], index=["x", "y"])).loc["y", "abc_class"] == "C"


def test_xyz():
    assert xyz_class(coefficient_of_variation(np.full(52, 10.0))) == "X"
    assert xyz_class(0.7) == "Y" and xyz_class(1.5) == "Z"
    assert coefficient_of_variation(np.zeros(52)) == float("inf")


# ---------------------------------------------------------------- synthetic data
def test_generator_is_reproducible_and_seed_sensitive():
    a = generate_dataset(seed=7, n_skus=12, start="2025-01-01", end="2025-12-31")
    b = generate_dataset(seed=7, n_skus=12, start="2025-01-01", end="2025-12-31")
    c = generate_dataset(seed=8, n_skus=12, start="2025-01-01", end="2025-12-31")
    pd.testing.assert_frame_equal(a["demand_history"], b["demand_history"])
    pd.testing.assert_frame_equal(a["purchase_orders"], b["purchase_orders"])
    assert not a["demand_history"]["units_sold"].equals(c["demand_history"]["units_sold"])


def test_generator_realism_properties():
    d = generate_dataset(seed=3, n_skus=40, start="2024-06-01", end="2026-05-31")
    dh = d["demand_history"]
    assert dh["sku_id"].nunique() == 40
    assert d["products"]["category"].nunique() >= 5
    assert dh["warehouse_id"].nunique() == 3
    assert 0 < dh["stockout_flag"].mean() < 0.2
    # zero sales on stockout days must not be the whole story: some orders were captured
    so = dh[dh["stockout_flag"] == 1]
    assert (so["units_ordered"] > so["units_sold"]).any()
    po = d["purchase_orders"]
    lt = (pd.to_datetime(po["actual_arrival"]) - pd.to_datetime(po["order_date"])).dt.days.dropna()
    assert lt.std() > 3  # lead times vary
    assert set(po["status"]) >= {"Received", "In Transit"}


# ---------------------------------------------------------------- validation
@pytest.fixture(scope="module")
def small_raw():
    return inject_quality_issues(generate_dataset(seed=11, n_skus=15, start="2025-06-01", end="2026-05-31"), seed=11)


def test_validation_fixes_injected_issues(small_raw):
    clean, reports = validate_dataset(small_raw)
    dh = clean["demand_history"]
    assert not dh.duplicated(["date", "sku_id", "warehouse_id"]).any()
    assert dh["units_sold"].notna().all() and (dh["units_sold"] >= 0).all()
    assert set(dh["sku_id"]) <= set(clean["products"]["sku_id"])  # orphan SKU rejected
    assert (clean["inventory"]["available_stock"] >= 0).all()
    po = clean["purchase_orders"]
    arr = pd.to_datetime(po["actual_arrival"])
    assert not (arr < pd.to_datetime(po["order_date"])).any()
    checks = {i.check_name for r in reports for i in r.issues}
    assert {"duplicate_rows", "missing_values", "negative_values"} <= checks


def test_validation_rejects_missing_required_columns():
    _, rep = validate_table("products", pd.DataFrame({"sku_id": ["SKU-1"]}))
    assert rep.fatal and rep.n_errors >= 1


def test_validation_coerces_bad_types_and_rejects_orphans(small_raw):
    ref = {"products": small_raw["products"], "warehouses": small_raw["warehouses"],
           "suppliers": small_raw["suppliers"]}
    df = small_raw["demand_history"].head(5).copy()
    df["units_sold"] = df["units_sold"].astype(object)
    df.loc[df.index[0], "units_sold"] = "abc"
    df.loc[df.index[1], "sku_id"] = "SKU-00000"
    clean, rep = validate_table("demand_history", df, reference=ref)
    assert "SKU-00000" not in set(clean["sku_id"])
    assert clean["units_sold"].notna().all()
    assert not rep.fatal


def test_validation_purchase_order_status(small_raw):
    po = small_raw["purchase_orders"].head(10).copy()
    po.loc[po.index[0], "status"] = "Lost in space"
    clean, rep = validate_table("purchase_orders", po, reference=small_raw)
    assert "Lost in space" not in set(clean["status"])
    assert rep.n_errors >= 1


# ---------------------------------------------------------------- censored demand
def test_stockout_zero_sales_are_not_treated_as_zero_demand():
    dates = pd.date_range("2026-01-01", periods=70, freq="D")
    sold = np.full(70, 10.0)
    so = np.zeros(70, dtype=int)
    sold[60:65], so[60:65] = 0, 1  # stockout, nothing sold, order book not captured
    df = pd.DataFrame(dict(date=dates, sku_id="S", warehouse_id="W", units_sold=sold, units_ordered=np.nan,
                           stockout_flag=so))
    out = build_demand_signal(df)
    rec = out.loc[out["stockout_flag"] == 1, "demand"]
    assert (rec > 5).all()
    assert out["demand_imputed"].sum() == 5


def test_captured_orders_take_precedence():
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    df = pd.DataFrame(dict(date=dates, sku_id="S", warehouse_id="W", units_sold=10.0, units_ordered=np.nan,
                           stockout_flag=0))
    df.loc[35, ["units_sold", "units_ordered", "stockout_flag"]] = [2, 17, 1]
    out = build_demand_signal(df)
    assert out.loc[35, "demand"] == 17
    assert not out.loc[35, "demand_imputed"]


def test_demand_reconstruction_uses_only_past_data():
    """Future values must not influence a stockout-day estimate (no leakage)."""
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    base = pd.DataFrame(dict(date=dates, sku_id="S", warehouse_id="W", units_sold=10.0, units_ordered=np.nan,
                             stockout_flag=0))
    base.loc[40, ["units_sold", "stockout_flag"]] = [0, 1]
    alt = base.copy()
    alt.loc[45:, "units_sold"] = 500.0
    a, b = build_demand_signal(base), build_demand_signal(alt)
    assert a.loc[40, "demand"] == b.loc[40, "demand"]
