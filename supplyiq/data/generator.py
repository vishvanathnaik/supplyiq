"""Reproducible synthetic supply-chain dataset.

Simulates a fictional European home-improvement & technical-supplies distributor
("NordBuild Distribution" – a made-up company) with three warehouses, ~24
suppliers and 500 SKUs over 30 months of daily history.

What makes the data realistic (and analytically interesting):

* **Demand patterns** – smooth, trending, three kinds of annual seasonality,
  intermittent, lumpy, volatile, newly introduced and phase-out SKUs.
* **Calendar effects** – weekday profiles (B2B vs. DIY retail), public holidays,
  promotions with price discounts and uplift, annual price inflation.
* **A legacy replenishment process** – stock is simulated day by day under a
  naive (s, Q) policy whose parameters come from a trailing 8-week sales average
  and a flat "N days of cover" safety-stock rule. This produces genuine stockouts
  (censored demand) during seasonal ramp-ups, and excess stock after peaks.
* **Supplier behaviour** – stochastic lead times, reliability-driven delays, a
  supplier disruption episode, cancelled purchase orders.

Everything is driven by a single ``numpy.random.Generator`` seeded from the
configuration, so the same seed always produces byte-identical data.

The data is **synthetic**. It is designed to look like real operations but no
figure in it is evidence of real-world business performance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from supplyiq.logging_config import get_logger

log = get_logger("generator")

WAREHOUSES = [
    ("WH-NL", "Rotterdam Hub", "Rotterdam", "NL"),
    ("WH-DE", "Rhine-Ruhr DC", "Duisburg", "DE"),
    ("WH-FR", "Lyon Regional DC", "Lyon", "FR"),
]

# Fictional suppliers: (name, country, avg lead time days, lt std, reliability, MOQ, price index, categories)
SUPPLIERS = [
    ("Rheinwerk Tools GmbH", "DE", 7, 1.5, 0.96, 20, 1.05, ["Power Tools", "Hand Tools"]),
    ("Baltic Hardware Sp. z o.o.", "PL", 9, 2.5, 0.90, 50, 0.92, ["Hand Tools", "Plumbing"]),
    ("Tiger Precision Mfg.", "CN", 45, 8.0, 0.78, 200, 0.70, ["Power Tools", "Hand Tools", "Spare Parts"]),
    ("Lombardia Utensili S.p.A.", "IT", 12, 3.0, 0.88, 30, 1.00, ["Hand Tools", "Garden & Outdoor"]),
    ("GreenLeaf Garden BV", "NL", 5, 1.0, 0.97, 24, 1.08, ["Garden & Outdoor"]),
    ("Anatolia Outdoor A.S.", "TR", 21, 5.0, 0.82, 100, 0.80, ["Garden & Outdoor", "Paint & Decor"]),
    ("Nordic Climate AB", "SE", 10, 2.0, 0.94, 10, 1.12, ["Heating & Climate"]),
    ("Danube Thermal s.r.o.", "CZ", 11, 4.5, 0.80, 20, 0.90, ["Heating & Climate", "Plumbing"]),
    ("Sunvolt Components Ltd.", "CN", 50, 10.0, 0.74, 150, 0.68, ["Solar & Energy", "Electrical"]),
    ("Iberia Solar S.L.", "ES", 14, 3.5, 0.89, 20, 0.98, ["Solar & Energy"]),
    ("Voltaria Elektro GmbH", "DE", 6, 1.2, 0.97, 50, 1.04, ["Electrical"]),
    ("Mekong Electric JSC", "VN", 42, 7.0, 0.81, 300, 0.72, ["Electrical", "Seasonal Lighting"]),
    ("AquaFlow Sanitair NV", "BE", 6, 1.5, 0.95, 20, 1.03, ["Plumbing"]),
    ("Pannonia Pipe Kft.", "HU", 13, 4.0, 0.84, 60, 0.88, ["Plumbing", "Spare Parts"]),
    ("Couleurs de Provence SAS", "FR", 8, 2.0, 0.93, 36, 1.06, ["Paint & Decor"]),
    ("Vistula Coatings S.A.", "PL", 10, 3.0, 0.87, 48, 0.90, ["Paint & Decor"]),
    ("Guardline Safety GmbH", "AT", 7, 1.5, 0.95, 100, 1.02, ["Safety & PPE"]),
    ("Deccan Protective Wear Pvt.", "IN", 38, 9.0, 0.76, 500, 0.65, ["Safety & PPE"]),
    ("Precisa Ricambi S.r.l.", "IT", 16, 6.0, 0.83, 5, 1.10, ["Spare Parts"]),
    ("Saxon Motor Parts GmbH", "DE", 9, 2.5, 0.92, 5, 1.07, ["Spare Parts", "Power Tools"]),
    ("Lumen Festive Co.", "CN", 55, 9.0, 0.79, 400, 0.66, ["Seasonal Lighting"]),
    ("Brabant Lights BV", "NL", 7, 1.5, 0.94, 50, 1.09, ["Seasonal Lighting", "Electrical"]),
    ("Carpathia Metal S.A.", "RO", 15, 5.5, 0.80, 80, 0.85, ["Hand Tools", "Garden & Outdoor"]),
    ("Atlantic Heat Pumps Lda.", "PT", 18, 4.0, 0.86, 5, 0.97, ["Heating & Climate", "Solar & Energy"]),
]
DISRUPTED_SUPPLIER = "SUP-003"  # Tiger Precision – port congestion episode
DISRUPTION_WINDOW = ("2025-10-01", "2026-01-15")
ON_HOLD_SUPPLIER = "SUP-018"  # Deccan Protective Wear – quality hold at snapshot date


@dataclass(frozen=True)
class CategorySpec:
    weight: float
    cost_range: tuple[float, float]
    margin_range: tuple[float, float]
    base_median: float  # network daily units (median of lognormal)
    weekday: str  # "b2b" or "retail"
    patterns: dict[str, float]
    shelf_life: tuple[int, int] | None
    volume_range: tuple[float, float]  # m3 per unit
    noun_pool: tuple[str, ...]


CATEGORIES: dict[str, CategorySpec] = {
    "Power Tools": CategorySpec(0.10, (35, 320), (1.35, 1.8), 3.5, "retail",
                                {"smooth": .35, "trend_up": .15, "volatile": .15, "seasonal_q4": .15, "new": .1, "phase_out": .1},
                                None, (0.004, 0.03), ("Cordless Drill", "Angle Grinder", "Jigsaw", "Impact Driver", "Circular Saw", "Rotary Hammer", "Orbital Sander", "Heat Gun")),
    "Hand Tools": CategorySpec(0.11, (3, 55), (1.6, 2.3), 10, "retail",
                               {"smooth": .55, "volatile": .15, "trend_down": .1, "trend_up": .1, "intermittent": .1},
                               None, (0.0005, 0.004), ("Claw Hammer", "Screwdriver Set", "Spirit Level", "Pliers", "Utility Knife", "Socket Set", "Tape Measure", "Chisel Set")),
    "Garden & Outdoor": CategorySpec(0.11, (6, 180), (1.5, 2.1), 6, "retail",
                                     {"seasonal_summer": .7, "smooth": .1, "volatile": .1, "new": .1},
                                     None, (0.003, 0.08), ("Garden Hose", "Lawn Trimmer", "Hedge Shears", "Sprinkler", "Planter Box", "Leaf Blower", "Patio Light", "Seed Spreader")),
    "Heating & Climate": CategorySpec(0.08, (25, 650), (1.3, 1.7), 2.0, "retail",
                                      {"seasonal_winter": .65, "smooth": .1, "volatile": .1, "trend_up": .15},
                                      None, (0.01, 0.25), ("Oil Radiator", "Fan Heater", "Thermostat Valve", "Heat Pump Controller", "Infrared Panel", "Dehumidifier", "Radiator Valve", "Pipe Insulation")),
    "Solar & Energy": CategorySpec(0.07, (30, 900), (1.25, 1.6), 1.5, "b2b",
                                   {"trend_up": .5, "seasonal_summer": .2, "volatile": .15, "new": .15},
                                   None, (0.005, 0.12), ("PV Connector Kit", "Micro Inverter", "Battery Module", "Mounting Rail", "Charge Controller", "EV Wallbox", "Smart Meter", "Solar Cable Reel")),
    "Electrical": CategorySpec(0.12, (1.5, 45), (1.6, 2.4), 14, "b2b",
                               {"smooth": .6, "volatile": .1, "trend_up": .1, "intermittent": .1, "phase_out": .1},
                               None, (0.0002, 0.003), ("Junction Box", "Cable Tie Pack", "Circuit Breaker", "LED Bulb", "Socket Outlet", "Extension Lead", "Wire Connector", "Dimmer Switch")),
    "Plumbing": CategorySpec(0.09, (2, 90), (1.6, 2.2), 5, "b2b",
                             {"smooth": .55, "intermittent": .2, "volatile": .15, "trend_down": .1},
                             None, (0.0005, 0.01), ("Compression Fitting", "Ball Valve", "Shower Head", "Basin Mixer", "PEX Pipe Coil", "Siphon Trap", "Flexible Hose", "Pipe Clamp")),
    "Paint & Decor": CategorySpec(0.09, (4, 70), (1.7, 2.4), 7, "retail",
                                  {"seasonal_spring": .5, "smooth": .3, "volatile": .1, "phase_out": .1},
                                  (540, 1080), (0.002, 0.012), ("Interior Emulsion 5L", "Wood Stain", "Masking Tape", "Roller Kit", "Primer 2.5L", "Wallpaper Paste", "Floor Varnish", "Filler")),
    "Safety & PPE": CategorySpec(0.09, (1.5, 35), (1.7, 2.5), 22, "b2b",
                                 {"smooth": .6, "volatile": .15, "trend_up": .1, "intermittent": .05, "new": .1},
                                 (720, 1460), (0.0004, 0.004), ("Nitrile Gloves 100pk", "Safety Glasses", "Ear Defenders", "FFP2 Mask 10pk", "Hi-Vis Vest", "Knee Pads", "Hard Hat", "Safety Boots")),
    "Spare Parts": CategorySpec(0.09, (4, 260), (1.8, 2.8), 0.8, "b2b",
                                {"intermittent": .55, "lumpy": .35, "smooth": .1},
                                None, (0.0002, 0.006), ("Carbon Brush Set", "Drive Belt", "Pump Seal Kit", "Gearbox Assembly", "Motor Bearing", "Control Board", "Trigger Switch", "Chuck Key")),
    "Seasonal Lighting": CategorySpec(0.05, (4, 60), (1.8, 2.6), 5, "retail",
                                      {"seasonal_xmas": .9, "new": .1},
                                      None, (0.001, 0.01), ("LED String Lights", "Star Projector", "Window Silhouette", "Outdoor Icicle Lights", "Battery Candle Set", "Light Curtain", "Lantern", "Tree Topper")),
}

QUALIFIERS = ("Pro", "Compact", "XL", "Eco", "Heavy-Duty", "Plus", "Lite", "Max", "Classic", "Smart", "Industrial", "Home")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _easter(year: int) -> pd.Timestamp:
    """Anonymous Gregorian algorithm."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day)


def build_calendar(start: str, end: str) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame({"date": dates})
    cal["dow"] = dates.dayofweek
    cal["doy"] = dates.dayofyear
    cal["month"] = dates.month
    holidays = set()
    for y in range(dates.min().year, dates.max().year + 1):
        e = _easter(y)
        holidays |= {pd.Timestamp(y, 1, 1), e + pd.Timedelta(days=1), pd.Timestamp(y, 5, 1),
                     pd.Timestamp(y, 12, 25), pd.Timestamp(y, 12, 26), e - pd.Timedelta(days=2)}
    cal["is_holiday"] = cal["date"].isin(holidays)
    season_map = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                  6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
    cal["season"] = cal["month"].map(season_map)
    return cal


def _weekday_profile(kind: str) -> np.ndarray:
    prof = np.array([1.05, 1.0, 1.0, 1.05, 1.15, 0.35, 0.15]) if kind == "b2b" else \
        np.array([0.85, 0.85, 0.9, 0.95, 1.15, 1.55, 0.6])
    return prof / prof.mean()


def _annual_shape(pattern: str, doy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    two_pi = 2 * np.pi / 365.25
    if pattern == "seasonal_summer":
        amp = rng.uniform(0.55, 0.85)
        shape = 1 + amp * np.cos(two_pi * (doy - rng.integers(150, 185)))
    elif pattern == "seasonal_winter":
        amp = rng.uniform(0.6, 0.9)
        shape = 1 + amp * np.cos(two_pi * (doy - rng.integers(0, 30)))
    elif pattern == "seasonal_spring":
        amp = rng.uniform(0.3, 0.5)
        shape = 1 + amp * np.cos(two_pi * (doy - rng.integers(95, 125)))
    elif pattern == "seasonal_q4":
        shape = 1 + 0.35 * np.exp(-0.5 * ((doy - 340) / 18) ** 2)
    elif pattern == "seasonal_xmas":
        center = rng.integers(330, 345)
        shape = 0.12 + 3.2 * np.exp(-0.5 * ((doy - center) / 16) ** 2)
    else:
        return np.ones_like(doy, dtype=float)
    shape = np.clip(shape, 0.08, None)
    return shape / shape.mean()


def _nb(rng: np.random.Generator, mean: np.ndarray, k: float) -> np.ndarray:
    """Negative-binomial draw via gamma-Poisson mixture (k = dispersion; large k -> Poisson)."""
    mean = np.clip(mean, 0, None)
    lam = rng.gamma(shape=k, scale=np.where(mean > 0, mean / k, 0.0))
    return rng.poisson(lam).astype(float)


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------
def generate_dataset(seed: int = 42, n_skus: int = 500, start: str = "2024-06-01",
                     end: str = "2026-11-30") -> dict[str, pd.DataFrame]:
    """Generate the full clean dataset as a dict of DataFrames (one per table)."""
    rng = np.random.default_rng(seed)
    cal = build_calendar(start, end)
    T = len(cal)
    dates = cal["date"].to_numpy()
    t_idx = np.arange(T)
    years_elapsed = t_idx / 365.25
    end_ts = pd.Timestamp(end)

    # --- warehouses & suppliers -------------------------------------------------
    warehouses = pd.DataFrame(WAREHOUSES, columns=["warehouse_id", "name", "city", "country"])
    sup_rows = []
    for i, (name, ctry, lt, lts, rel, moq, pidx, _cats) in enumerate(SUPPLIERS, start=1):
        sid = f"SUP-{i:03d}"
        sup_rows.append(dict(supplier_id=sid, supplier_name=name, country=ctry, avg_lead_time_days=float(lt),
                             lead_time_std_days=float(lts), min_order_qty=moq, reliability=rel,
                             unit_cost_index=pidx, is_active=sid != ON_HOLD_SUPPLIER))
    suppliers = pd.DataFrame(sup_rows)
    cat_to_sups: dict[str, list[str]] = {}
    for i, s in enumerate(SUPPLIERS, start=1):
        for c in s[7]:
            cat_to_sups.setdefault(c, []).append(f"SUP-{i:03d}")
    sup_lookup = suppliers.set_index("supplier_id")

    # --- products -----------------------------------------------------------
    cat_names = list(CATEGORIES)
    cat_w = np.array([CATEGORIES[c].weight for c in cat_names])
    cat_w = cat_w / cat_w.sum()
    cats = rng.choice(cat_names, size=n_skus, p=cat_w)
    products, sp_rows, series_meta = [], [], []
    used_names: set[str] = set()
    for i in range(n_skus):
        cat = cats[i]
        spec = CATEGORIES[cat]
        sku = f"SKU-{10001 + i}"
        pats, pw = zip(*spec.patterns.items())
        pattern = rng.choice(pats, p=np.array(pw) / sum(pw))
        noun = rng.choice(spec.noun_pool)
        name = f"{noun} {rng.choice(QUALIFIERS)} {rng.integers(100, 999)}"
        while name in used_names:
            name = f"{noun} {rng.choice(QUALIFIERS)} {rng.integers(100, 999)}"
        used_names.add(name)
        cost = float(np.round(np.exp(rng.uniform(np.log(spec.cost_range[0]), np.log(spec.cost_range[1]))), 2))
        price = float(np.round(cost * rng.uniform(*spec.margin_range), 2))
        primary = rng.choice(cat_to_sups[cat])
        sup = sup_lookup.loc[primary]
        pack = int(rng.choice([1, 1, 2, 4, 5, 6, 10, 12, 20, 24])) if cost < 60 else int(rng.choice([1, 1, 1, 2, 4]))
        # supplier MOQ, relaxed for expensive items (suppliers accept single high-value units)
        moq_units = sup.min_order_qty / (10 if cost > 200 else 3 if cost > 60 else 1)
        moq = int(max(pack, np.ceil(moq_units / pack) * pack))
        shelf = int(rng.integers(*spec.shelf_life)) if spec.shelf_life else None
        intro = pd.Timestamp(start) - pd.Timedelta(days=int(rng.integers(200, 2500)))
        status = "Active"
        if pattern == "new":
            intro = end_ts - pd.Timedelta(days=int(rng.integers(45, 300)))
            status = "New"
        elif pattern == "phase_out":
            status = "Phase-out"
        products.append(dict(sku_id=sku, product_name=name, category=cat, unit_cost=cost, selling_price=price,
                             supplier_id=primary, min_order_qty=moq, pack_size=pack,
                             unit_volume_m3=float(np.round(rng.uniform(*spec.volume_range), 5)),
                             shelf_life_days=shelf, introduction_date=intro.date(), lifecycle_status=status,
                             synthetic_pattern=pattern))
        sp_rows.append(dict(sku_id=sku, supplier_id=primary, unit_purchase_cost=cost,
                            lead_time_days=float(sup.avg_lead_time_days), lead_time_std_days=float(sup.lead_time_std_days),
                            min_order_qty=moq, pack_size=pack, is_primary=True))
        alt_pool = [s for s in cat_to_sups[cat] if s != primary]
        if alt_pool and (primary == ON_HOLD_SUPPLIER or rng.random() < 0.3):
            alt = rng.choice(alt_pool)
            asup = sup_lookup.loc[alt]
            sp_rows.append(dict(sku_id=sku, supplier_id=alt,
                                unit_purchase_cost=float(np.round(cost * asup.unit_cost_index / sup.unit_cost_index * rng.uniform(0.97, 1.08), 2)),
                                lead_time_days=float(asup.avg_lead_time_days), lead_time_std_days=float(asup.lead_time_std_days),
                                min_order_qty=int(max(pack, np.ceil(asup.min_order_qty / pack) * pack)) if cost <= 200 else pack,
                                pack_size=pack, is_primary=False))

        # --- network demand level --------------------------------------------
        base = float(np.exp(rng.normal(np.log(spec.base_median), 0.7)))
        level = np.full(T, base)
        level *= _weekday_profile(spec.weekday)[cal["dow"].to_numpy()]
        level *= _annual_shape(pattern, cal["doy"].to_numpy(), rng)
        drift = rng.normal(0.0, 0.04)
        if pattern == "trend_up":
            drift = rng.uniform(0.15, 0.6)
        elif pattern == "trend_down":
            drift = -rng.uniform(0.12, 0.35)
        if cat == "Solar & Energy" and pattern != "trend_up":
            drift += 0.15
        level *= np.exp(np.log1p(drift) * years_elapsed)
        intro_idx = int(max(0, (pd.Timestamp(intro) - pd.Timestamp(start)).days))
        if pattern == "new":
            tau = rng.uniform(20, 45)
            ramp = np.where(t_idx >= intro_idx, 1 - np.exp(-(t_idx - intro_idx) / tau), 0.0)
            level *= ramp
        if pattern == "phase_out":
            ps = T - int(rng.integers(120, 300))
            tau = rng.uniform(60, 120)
            level *= np.where(t_idx >= ps, np.exp(-(t_idx - ps) / tau), 1.0)
        level *= np.where(cal["is_holiday"].to_numpy(), 0.25, 1.0)

        # promotions (company-wide windows)
        promo = np.zeros(T, dtype=bool)
        uplift = np.ones(T)
        discount = np.zeros(T)
        if pattern not in ("intermittent", "lumpy"):
            for _ in range(int(rng.integers(2, 7))):
                s0 = int(rng.integers(0, T - 10))
                ln = int(rng.integers(7, 12))
                promo[s0:s0 + ln] = True
                uplift[s0:s0 + ln] = rng.uniform(1.25, 1.9)
                discount[s0:s0 + ln] = rng.uniform(0.10, 0.25)
                uplift[s0 + ln:s0 + ln + 7] *= 0.85  # post-promo dip (pantry loading)
        level *= uplift
        price_path = price * (1.03 ** np.floor(years_elapsed + (pd.Timestamp(start).dayofyear / 365.25))) * (1 - discount)

        # warehouse allocation
        n_wh = int(rng.choice([2, 3], p=[0.35, 0.65]))
        whs = sorted(rng.choice([w[0] for w in WAREHOUSES], size=n_wh, replace=False))
        shares = rng.dirichlet(np.full(n_wh, 4.0))
        k_disp = {"smooth": 12.0, "volatile": 1.6, "trend_up": 8.0, "trend_down": 8.0}.get(pattern, 6.0)
        for wh, sh in zip(whs, shares):
            if pattern in ("intermittent", "lumpy"):
                p_occ = rng.uniform(0.04, 0.25) if pattern == "intermittent" else rng.uniform(0.02, 0.10)
                p_t = np.clip(p_occ * _weekday_profile("b2b")[cal["dow"].to_numpy()] * sh * len(whs) / 1.6, 0, 0.9)
                occ = rng.random(T) < p_t
                if pattern == "intermittent":
                    size = 1 + rng.poisson(rng.uniform(0.5, 3.0), T)
                else:
                    size = np.round(np.exp(rng.normal(rng.uniform(1.0, 2.0), 0.9, T))) + 1
                demand = np.where(occ, size, 0).astype(float)
            else:
                demand = _nb(rng, level * sh, k_disp)
                # rare genuine bulk orders (outliers that are real demand)
                spikes = rng.random(T) < 0.0015
                demand = np.where(spikes, demand + np.round(level.mean() * sh * rng.uniform(6, 15, T)), demand)
            demand[:intro_idx] = 0
            series_meta.append(dict(sku_id=sku, warehouse_id=wh, demand=demand, promo=promo, price=price_path,
                                    intro_idx=intro_idx, pattern=pattern, category=cat, supplier_id=primary,
                                    cost=cost, moq=moq, pack=pack))

    products_df = pd.DataFrame(products)
    sp_df = pd.DataFrame(sp_rows)

    # --- inventory simulation under the legacy policy ---------------------------
    inv = _simulate_legacy_replenishment(series_meta, cal, suppliers, rng, start, end)

    # --- demand history ---------------------------------------------------------
    S = len(series_meta)
    rows = []
    for j, m in enumerate(series_meta):
        sl = slice(m["intro_idx"], T)
        n = T - m["intro_idx"]
        sold = inv["sales"][j, sl]
        true_d = m["demand"][sl]
        so = inv["stockout"][j, sl]
        # order capture: B2B order book captures unmet demand; walk-in lost sales are often not captured
        captured = np.where(so, rng.random(n) < 0.45, True)
        ordered = np.where(captured, true_d, np.nan)
        rows.append(pd.DataFrame({
            "date": dates[sl], "sku_id": m["sku_id"], "warehouse_id": m["warehouse_id"],
            "units_sold": sold, "units_ordered": ordered, "stockout_flag": so,
            "promo_flag": m["promo"][sl], "selling_price": np.round(m["price"][sl], 2),
            "season": cal["season"].to_numpy()[sl], "is_holiday": cal["is_holiday"].to_numpy()[sl],
            "_true_demand": true_d,
        }))
    demand = pd.concat(rows, ignore_index=True)

    # --- inventory snapshot -------------------------------------------------
    snap_rows = []
    for j, m in enumerate(series_meta):
        on_hand = float(inv["on_hand_end"][j])
        reserved = float(np.floor(on_hand * rng.uniform(0.0, 0.12)))
        recent_unmet = float(inv["unmet"][j, -7:].sum()) if m["category"] in ("Spare Parts", "Electrical", "Plumbing") else 0.0
        hc_rate = 0.22 + (0.06 if m["category"] in ("Paint & Decor", "Safety & PPE") else 0.0)
        snap_rows.append(dict(sku_id=m["sku_id"], warehouse_id=m["warehouse_id"], snapshot_date=pd.Timestamp(end).date(),
                              available_stock=on_hand - reserved, reserved_stock=reserved,
                              incoming_stock=float(inv["on_order_end"][j]),
                              backorders=float(np.round(recent_unmet * 0.5)) if on_hand <= 0 else 0.0,
                              safety_stock=float(np.round(inv["legacy_ss_end"][j])),
                              holding_cost_per_unit_year=round(m["cost"] * hc_rate, 4)))
    inventory = pd.DataFrame(snap_rows)

    # warehouse capacity: sized so that the network is ~70% utilised at peak
    vol = products_df.set_index("sku_id")["unit_volume_m3"]
    peak = {}
    for j, m in enumerate(series_meta):
        peak.setdefault(m["warehouse_id"], np.zeros(T))
        peak[m["warehouse_id"]] += inv["on_hand_path"][j] * vol[m["sku_id"]]
    warehouses["capacity_m3"] = warehouses["warehouse_id"].map(lambda w: float(np.round(peak[w].max() / 0.72, 0)))

    pos = inv["purchase_orders"]
    log.info("Generated %d SKUs, %d series, %d demand rows, %d POs", n_skus, S, len(demand), len(pos))
    return {
        "warehouses": warehouses,
        "suppliers": suppliers,
        "products": products_df,
        "supplier_products": sp_df,
        "demand_history": demand,
        "inventory": inventory,
        "purchase_orders": pos,
    }


def _simulate_legacy_replenishment(series_meta, cal, suppliers, rng, start, end) -> dict:
    """Day-by-day stock simulation of all SKU-warehouse series under a naive (s, Q) policy.

    Legacy policy (deliberately imperfect – this is the "before" state SupplyIQ improves on):
      mu_t   = trailing 56-day average of *sales* (censored by stockouts, blind to seasonality)
      s_t    = mu_t * (quoted lead time + ss_days)     ss_days = flat 5..14 days of cover
      Q_t    = max(MOQ, mu_t * cover_days) rounded up to pack size
      orders are placed on weekdays when inventory position <= s_t
    """
    S, T = len(series_meta), len(cal)
    sup = suppliers.set_index("supplier_id")
    D = np.vstack([m["demand"] for m in series_meta])
    intro = np.array([m["intro_idx"] for m in series_meta])
    lt_mean = np.array([sup.loc[m["supplier_id"], "avg_lead_time_days"] for m in series_meta])
    lt_std = np.array([sup.loc[m["supplier_id"], "lead_time_std_days"] for m in series_meta])
    rel = np.array([sup.loc[m["supplier_id"], "reliability"] for m in series_meta])
    moq = np.array([m["moq"] for m in series_meta], dtype=float)
    pack = np.array([m["pack"] for m in series_meta], dtype=float)
    cost = np.array([m["cost"] for m in series_meta])
    is_phase_out = np.array([m["pattern"] == "phase_out" for m in series_meta])
    is_disrupted = np.array([m["supplier_id"] == DISRUPTED_SUPPLIER for m in series_meta])
    ss_days = rng.uniform(5, 14, S)
    cover_days = rng.uniform(14, 45, S)
    window = 56
    # warm start: planner's initial estimate from the true early level (with error)
    init_mu = np.array([max(m["demand"][m["intro_idx"]:m["intro_idx"] + 60].mean(), 0.05) for m in series_meta])
    init_mu = np.where(intro > 0, np.maximum(init_mu * 0.5, 0.2), init_mu) * rng.lognormal(0, 0.2, S)
    buf = np.tile(init_mu[:, None], (1, window))
    buf_sum = buf.sum(axis=1)

    horizon_pad = 250
    arrivals = np.zeros((S, T + horizon_pad))
    cancels = np.zeros((S, T + horizon_pad))
    on_hand = np.round(init_mu * (lt_mean + ss_days + cover_days / 2))
    on_hand[intro > 0] = 0
    on_order = np.zeros(S)
    sales = np.zeros((S, T))
    unmet_m = np.zeros((S, T))
    stockout = np.zeros((S, T), dtype=bool)
    on_hand_path = np.zeros((S, T))
    po_records = []
    dows = cal["dow"].to_numpy()
    dates = cal["date"]
    d_start, d_end = (pd.Timestamp(x) for x in DISRUPTION_WINDOW)
    phase_stop = np.where(is_phase_out, T - 100, T + 1)
    s_t = np.zeros(S)

    for t in range(T):
        active = t >= intro
        on_hand += arrivals[:, t]
        on_order -= arrivals[:, t] + cancels[:, t]
        open_stock = on_hand.copy()
        d = D[:, t]
        sold = np.minimum(on_hand, d)
        unmet = d - sold
        on_hand -= sold
        sales[:, t] = sold
        unmet_m[:, t] = unmet
        stockout[:, t] = active & ((unmet > 0) | (open_stock <= 0))
        on_hand_path[:, t] = on_hand
        # legacy planner's trailing average of sales (observed, censored)
        k = t % window
        buf_sum += sold - buf[:, k]
        buf[:, k] = sold
        mu = np.maximum(buf_sum / window, 0.02)
        s_t = np.maximum(mu * (lt_mean + ss_days), 1.0)
        if dows[t] >= 5:
            continue
        ip = on_hand + on_order
        need = active & (ip <= s_t) & (t < phase_stop)
        idx = np.nonzero(need)[0]
        if len(idx) == 0:
            continue
        q = np.maximum(moq[idx], mu[idx] * cover_days[idx])
        q = np.ceil(q / pack[idx]) * pack[idx]
        disrupted = is_disrupted[idx] & (dates.iloc[t] >= d_start) & (dates.iloc[t] <= d_end)
        mean_lt = lt_mean[idx] * np.where(disrupted, 1.6, 1.0)
        lt = np.maximum(1, np.round(rng.normal(mean_lt, lt_std[idx] * np.where(disrupted, 2.0, 1.0))))
        late = rng.random(len(idx)) > rel[idx] * np.where(disrupted, 0.6, 1.0)
        lt = lt + np.where(late, np.round(rng.exponential(0.35 * lt_mean[idx])), 0)
        lt = np.minimum(lt, horizon_pad - 20).astype(int)
        cancelled = rng.random(len(idx)) < 0.015
        on_order[idx] += q
        for n_, j in enumerate(idx):
            if cancelled[n_]:
                cancels[j, t + 10] += q[n_]
            else:
                arrivals[j, t + lt[n_]] += q[n_]
            po_records.append((j, t, q[n_], int(lt[n_]), bool(cancelled[n_])))

    # --- purchase order table -------------------------------------------------
    end_ts = pd.Timestamp(end)
    rows = []
    infl = 1.03
    for n_, (j, t, q, lt, canc) in enumerate(po_records, start=1):
        m = series_meta[j]
        od = dates.iloc[t]
        exp_ = od + pd.Timedelta(days=int(round(lt_mean[j])))
        act = od + pd.Timedelta(days=lt)
        if canc:
            status, act_date = "Cancelled", None
        elif act <= end_ts:
            status, act_date = "Received", act.date()
        elif exp_ < end_ts:
            status, act_date = "Delayed", None
        else:
            status, act_date = "In Transit", None
        rows.append(dict(po_id=f"PO-{n_:07d}", supplier_id=m["supplier_id"], sku_id=m["sku_id"],
                         warehouse_id=m["warehouse_id"], order_qty=float(q),
                         unit_cost=round(m["cost"] * infl ** ((od - pd.Timestamp(start)).days / 365.25), 2),
                         order_date=od.date(), expected_arrival=exp_.date(), actual_arrival=act_date, status=status))
    pos = pd.DataFrame(rows)
    return dict(sales=sales, unmet=unmet_m, stockout=stockout, on_hand_end=on_hand.copy(), on_order_end=on_order.copy(),
                on_hand_path=on_hand_path, legacy_ss_end=np.maximum(buf_sum / window, 0) * ss_days, purchase_orders=pos)


# ---------------------------------------------------------------------------
# raw-layer corruption (so the ETL / validation layer has real work to do)
# ---------------------------------------------------------------------------
def inject_quality_issues(data: dict[str, pd.DataFrame], seed: int = 42) -> dict[str, pd.DataFrame]:
    """Return a copy of the data with realistic, documented data-quality defects.

    Defects injected (all detectable by :mod:`supplyiq.data.validation`):
      demand_history  – 0.03% exact duplicate rows, missing units_sold / selling_price,
                        a few negative quantities, rows for an unknown SKU (orphan FK)
      inventory       – a few negative available_stock values
      purchase_orders – a few actual_arrival dates before the order_date
      products        – a couple of SKUs priced below cost
    """
    rng = np.random.default_rng(seed + 1)
    out = {k: v.copy() for k, v in data.items()}
    d = out["demand_history"].drop(columns=["_true_demand"], errors="ignore")
    n = len(d)
    dup = d.iloc[rng.choice(n, size=max(3, n // 3000), replace=False)]
    miss_idx = rng.choice(n, size=max(3, n // 8000), replace=False)
    d.loc[d.index[miss_idx], "units_sold"] = np.nan
    price_idx = rng.choice(n, size=max(3, n // 10000), replace=False)
    d.loc[d.index[price_idx], "selling_price"] = np.nan
    neg_idx = rng.choice(n, size=max(2, n // 50000), replace=False)
    d.loc[d.index[neg_idx], "units_sold"] = -d.loc[d.index[neg_idx], "units_sold"].abs() - 1
    orphan = d.iloc[:5].copy()
    orphan["sku_id"] = "SKU-99999"
    d = pd.concat([d, dup, orphan], ignore_index=True)
    out["demand_history"] = d

    inv = out["inventory"]
    neg = rng.choice(len(inv), size=3, replace=False)
    inv.loc[inv.index[neg], "available_stock"] = -rng.integers(1, 10, 3).astype(float)
    po = out["purchase_orders"]
    rec = po.index[po["status"] == "Received"]
    bad = rng.choice(rec, size=min(4, len(rec)), replace=False)
    po.loc[bad, "actual_arrival"] = (pd.to_datetime(po.loc[bad, "order_date"]) - pd.Timedelta(days=3)).dt.date
    prod = out["products"]
    cheap = rng.choice(len(prod), size=2, replace=False)
    prod.loc[prod.index[cheap], "selling_price"] = (prod.loc[prod.index[cheap], "unit_cost"] * 0.9).round(2)
    return out


def write_raw_csvs(data: dict[str, pd.DataFrame], directory) -> None:
    from pathlib import Path

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, df in data.items():
        df.drop(columns=["_true_demand"], errors="ignore").to_csv(directory / f"{name}.csv", index=False)
