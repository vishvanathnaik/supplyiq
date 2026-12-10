"""Candidate models per demand profile and validated model selection.

Three principles:

1. **Fit-for-purpose candidates** – a model is only tried where its assumptions
   hold (e.g. Croston/TSB only for intermittent demand, SARIMA/Holt-Winters only
   where there is a continuous signal, nothing complex for a 6-week-old SKU).
2. **Bias guard** – WAPE alone rewards forecasting zero for intermittent
   items (WAPE = 100% exactly), which would starve inventory. Models whose
   pooled bias exceeds ±30% are excluded unless every candidate does.
3. **Parsimony** – the winner is the *simplest* model whose pooled backtest
   WAPE is within ``PARSIMONY_TOLERANCE`` (2% relative) of the best one.
   A more complex model must earn its place with measurably lower error.
"""
from __future__ import annotations

import pandas as pd

from supplyiq.forecasting.characteristics import DemandProfile
from supplyiq.forecasting.models import COMPLEXITY

PARSIMONY_TOLERANCE = 0.02
MAX_ABS_BIAS = 0.30  # a model that systematically under/over-forecasts by >30% is not acceptable for inventory

CANDIDATES = {
    "smooth": ["Naive", "SeasonalNaive", "MovingAverage", "WeightedMA", "SES", "HoltWinters", "SARIMA", "RandomForest"],
    "erratic": ["Naive", "SeasonalNaive", "MovingAverage", "WeightedMA", "SES", "HoltWinters", "RandomForest"],
    "intermittent": ["MovingAverage", "SES", "CrostonSBA", "TSB"],
    "lumpy": ["MovingAverage", "CrostonSBA", "TSB"],
    "new": ["Naive", "SeasonalNaive", "MovingAverage", "SES"],
    "no_demand": ["MovingAverage"],
}
BASELINE = {"intermittent": "MovingAverage", "lumpy": "MovingAverage", "no_demand": "MovingAverage"}
DEFAULT_BASELINE = "SeasonalNaive"


def candidate_models(profile: DemandProfile, sarima_allowed: bool = True) -> list[str]:
    cands = list(CANDIDATES[profile.demand_class])
    if not sarima_allowed or profile.history_days < 400:
        cands = [c for c in cands if c != "SARIMA"]
    if profile.history_days < 400:
        cands = [c for c in cands if c != "RandomForest"]
    return cands


def baseline_model(profile: DemandProfile) -> str:
    return BASELINE.get(profile.demand_class, DEFAULT_BASELINE)


def pooled_scores(records: pd.DataFrame) -> pd.DataFrame:
    """Pool fold sums per (sku, model) -> WAPE, bias, MAE, RMSE across all folds."""
    g = records.groupby(["sku_id", "model"]).agg(n=("n_obs", "sum"), a=("actual_sum", "sum"),
                                                 ae=("abs_error_sum", "sum"), se=("sq_error_sum", "sum"),
                                                 e=("error_sum", "sum"), folds=("fold", "nunique")).reset_index()
    g["wape"] = g["ae"] / g["a"].where(g["a"] > 0)
    g["bias"] = g["e"] / g["a"].where(g["a"] > 0)
    g["mae"] = g["ae"] / g["n"]
    g["rmse"] = (g["se"] / g["n"]) ** 0.5
    g["complexity"] = g["model"].map(COMPLEXITY)
    return g


def select_model(scores: pd.DataFrame, baseline: str) -> tuple[str, str]:
    """Pick the model for one SKU. ``scores`` = pooled rows of that SKU. Returns (model, reason)."""
    s = scores.dropna(subset=["wape"])
    if s.empty:
        # no demand in any test window -> fall back to the simplest robust level model
        return "MovingAverage", "No demand in backtest windows; defaulting to 28-day moving average."
    unbiased = s[s["bias"].abs() <= MAX_ABS_BIAS]
    guard_note = ""
    if len(unbiased) and len(unbiased) < len(s):
        guard_note = f" Excluded for |bias| > {MAX_ABS_BIAS:.0%}: {', '.join(sorted(set(s['model']) - set(unbiased['model'])))}."
        s = unbiased
    best = s.loc[s["wape"].idxmin()]
    eligible = s[s["wape"] <= best["wape"] * (1 + PARSIMONY_TOLERANCE)].sort_values(["complexity", "wape"])
    chosen = eligible.iloc[0]
    base = scores[(scores["model"] == baseline) & scores["wape"].notna()]
    base_txt = f"baseline {baseline} WAPE {base['wape'].iloc[0]:.1%}" if len(base) else "baseline n/a"
    if chosen["model"] != best["model"]:
        reason = (f"{chosen['model']} chosen (WAPE {chosen['wape']:.1%}) – within {PARSIMONY_TOLERANCE:.0%} of the "
                  f"most accurate model {best['model']} ({best['wape']:.1%}) but simpler; {base_txt}.")
    else:
        reason = f"{chosen['model']} had the lowest pooled backtest WAPE ({chosen['wape']:.1%}); {base_txt}."
    return str(chosen["model"]), reason + guard_note
