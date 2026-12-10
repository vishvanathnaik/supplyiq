"""Data validation, cleaning and data-quality reporting.

Every check produces an :class:`Issue` with a severity and the action taken, so
the Data Management page can show planners exactly what happened to their data.

Rules of thumb implemented here:

* **Never silently drop data.** Rows are removed only when they cannot be used
  (exact duplicates, orphan foreign keys); every removal is logged.
* **Zero sales during a stockout is not zero demand.** Validation flags censored
  days; :mod:`supplyiq.data.preparation` reconstructs the demand signal.
* **Outliers are flagged, not deleted.** A bulk order is real demand; the
  forecasting layer decides how to treat it using training data only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from supplyiq.logging_config import get_logger

log = get_logger("validation")

# Table contract: required columns, key, numeric columns that must be >= 0, date columns
SCHEMAS: dict[str, dict] = {
    "warehouses": dict(required=["warehouse_id", "name", "city", "country", "capacity_m3"],
                       key=["warehouse_id"], non_negative=["capacity_m3"], dates=[]),
    "suppliers": dict(required=["supplier_id", "supplier_name", "country", "avg_lead_time_days", "lead_time_std_days",
                                "min_order_qty", "reliability", "unit_cost_index", "is_active"],
                      key=["supplier_id"], non_negative=["avg_lead_time_days", "lead_time_std_days", "min_order_qty"],
                      dates=[]),
    "products": dict(required=["sku_id", "product_name", "category", "unit_cost", "selling_price", "supplier_id",
                               "min_order_qty", "pack_size", "unit_volume_m3", "introduction_date", "lifecycle_status"],
                     key=["sku_id"], non_negative=["unit_cost", "selling_price", "min_order_qty", "pack_size"],
                     dates=["introduction_date"]),
    "supplier_products": dict(required=["sku_id", "supplier_id", "unit_purchase_cost", "lead_time_days",
                                        "lead_time_std_days", "min_order_qty", "pack_size", "is_primary"],
                              key=["sku_id", "supplier_id"], non_negative=["unit_purchase_cost", "lead_time_days"],
                              dates=[]),
    "demand_history": dict(required=["date", "sku_id", "warehouse_id", "units_sold", "units_ordered", "stockout_flag",
                                     "promo_flag", "selling_price"],
                           key=["date", "sku_id", "warehouse_id"], non_negative=["units_sold", "units_ordered"],
                           dates=["date"]),
    "inventory": dict(required=["sku_id", "warehouse_id", "available_stock", "reserved_stock", "incoming_stock",
                                "backorders", "safety_stock", "holding_cost_per_unit_year"],
                      key=["sku_id", "warehouse_id"],
                      non_negative=["available_stock", "reserved_stock", "incoming_stock", "backorders"],
                      dates=["snapshot_date"]),
    "purchase_orders": dict(required=["po_id", "supplier_id", "sku_id", "warehouse_id", "order_qty", "order_date",
                                      "expected_arrival", "status"],
                            key=["po_id"], non_negative=["order_qty"],
                            dates=["order_date", "expected_arrival", "actual_arrival"]),
}

FOREIGN_KEYS = [
    ("products", "supplier_id", "suppliers", "supplier_id"),
    ("supplier_products", "sku_id", "products", "sku_id"),
    ("supplier_products", "supplier_id", "suppliers", "supplier_id"),
    ("demand_history", "sku_id", "products", "sku_id"),
    ("demand_history", "warehouse_id", "warehouses", "warehouse_id"),
    ("inventory", "sku_id", "products", "sku_id"),
    ("inventory", "warehouse_id", "warehouses", "warehouse_id"),
    ("purchase_orders", "sku_id", "products", "sku_id"),
    ("purchase_orders", "supplier_id", "suppliers", "supplier_id"),
    ("purchase_orders", "warehouse_id", "warehouses", "warehouse_id"),
]
LOAD_ORDER = ["warehouses", "suppliers", "products", "supplier_products", "demand_history", "inventory",
              "purchase_orders"]
VALID_PO_STATUS = {"Received", "In Transit", "Delayed", "Cancelled", "Draft"}


@dataclass
class Issue:
    table_name: str
    check_name: str
    severity: str  # ERROR | WARNING | INFO
    record_key: str
    details: str
    action_taken: str


@dataclass
class ValidationReport:
    table: str
    rows_in: int = 0
    rows_out: int = 0
    issues: list[Issue] = field(default_factory=list)
    fatal: bool = False

    def add(self, check, severity, key, details, action):
        self.issues.append(Issue(self.table, check, severity, str(key)[:120], details, action))

    @property
    def n_errors(self) -> int:
        return sum(i.severity == "ERROR" for i in self.issues)

    @property
    def n_warnings(self) -> int:
        return sum(i.severity == "WARNING" for i in self.issues)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(i) for i in self.issues],
                            columns=["table_name", "check_name", "severity", "record_key", "details", "action_taken"])


def _coerce_types(df: pd.DataFrame, table: str, rep: ValidationReport) -> pd.DataFrame:
    spec = SCHEMAS[table]
    for col in spec["dates"]:
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce")
            bad = parsed.isna() & df[col].notna() & (df[col].astype(str).str.strip() != "")
            if bad.any():
                rep.add("date_parse", "ERROR", f"{bad.sum()} rows", f"Unparseable values in {col}", "set to null")
            df[col] = parsed
    for col in spec["non_negative"] + [c for c in df.columns if c in ("unit_cost", "selling_price", "reliability")]:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            coerced = pd.to_numeric(df[col], errors="coerce")
            bad = coerced.isna() & df[col].notna()
            if bad.any():
                rep.add("numeric_parse", "ERROR", f"{bad.sum()} rows", f"Non-numeric values in {col}", "set to null")
            df[col] = coerced
    for col in ("stockout_flag", "promo_flag", "is_holiday", "is_primary", "is_active"):
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].astype(str).str.lower().isin(["true", "1", "yes", "y", "t"])
    return df


def validate_table(table: str, df: pd.DataFrame, reference: dict[str, pd.DataFrame] | None = None) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate and clean one table. ``reference`` holds already-validated parent tables for FK checks."""
    if table not in SCHEMAS:
        raise ValueError(f"Unknown table {table!r}. Expected one of {sorted(SCHEMAS)}")
    rep = ValidationReport(table=table, rows_in=len(df))
    spec = SCHEMAS[table]
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    missing_cols = [c for c in spec["required"] if c not in df.columns]
    if missing_cols:
        rep.add("required_columns", "ERROR", table, f"Missing required columns: {missing_cols}", "table rejected")
        rep.fatal = True
        return df, rep
    if len(df) == 0:
        rep.add("empty_table", "ERROR", table, "Table has no rows", "table rejected")
        rep.fatal = True
        return df, rep

    df = _coerce_types(df, table, rep)

    # 1. exact duplicates
    n_dup = int(df.duplicated().sum())
    if n_dup:
        rep.add("duplicate_rows", "WARNING", f"{n_dup} rows", "Exact duplicate rows detected", "duplicates removed")
        df = df.drop_duplicates()
    # 2. duplicate business keys (conflicting values)
    key_dup = df.duplicated(subset=spec["key"], keep="last")
    if key_dup.any():
        sample = df.loc[key_dup, spec["key"]].head(3).astype(str).agg("|".join, axis=1).tolist()
        rep.add("duplicate_keys", "ERROR", f"{int(key_dup.sum())} rows",
                f"Conflicting rows share the key {spec['key']} (e.g. {sample})", "kept the last occurrence")
        df = df.loc[~key_dup]

    # 3. missing values in required columns
    for col in spec["required"]:
        n_null = int(df[col].isna().sum())
        if n_null and col != "units_ordered":
            sev = "ERROR" if col in spec["key"] else "WARNING"
            rep.add("missing_values", sev, f"{col}: {n_null} rows", f"{n_null} missing values in {col}",
                    "rows dropped" if col in spec["key"] else "imputed (see rules)")
    df = df.dropna(subset=spec["key"])

    # 4. negative values
    for col in spec["non_negative"]:
        if col in df.columns:
            neg = df[col] < 0
            if neg.any():
                keys = df.loc[neg, spec["key"]].head(3).astype(str).agg("|".join, axis=1).tolist()
                rep.add("negative_values", "ERROR", f"{col}: {int(neg.sum())} rows",
                        f"Negative {col} (e.g. {keys})", "set to null then imputed" if table == "demand_history" else "clipped to 0")
                df.loc[neg, col] = np.nan if table == "demand_history" else 0.0

    # 5. table-specific rules
    df = _TABLE_RULES.get(table, lambda d, r, ref: d)(df, rep, reference or {})

    # 6. referential integrity
    if reference:
        for child, col, parent, pcol in FOREIGN_KEYS:
            if child == table and parent in reference and col in df.columns:
                orphan = ~df[col].isin(reference[parent][pcol])
                if orphan.any():
                    vals = sorted(df.loc[orphan, col].astype(str).unique())[:5]
                    rep.add("referential_integrity", "ERROR", f"{col}: {int(orphan.sum())} rows",
                            f"{col} values not found in {parent}: {vals}", "rows rejected")
                    df = df.loc[~orphan]
    rep.rows_out = len(df)
    return df.reset_index(drop=True), rep


# ---------------------------------------------------------------------------
# table-specific rules
# ---------------------------------------------------------------------------
def _rules_demand(df: pd.DataFrame, rep: ValidationReport, ref) -> pd.DataFrame:
    df = df.sort_values(["sku_id", "warehouse_id", "date"])
    # units_sold missing -> use units_ordered when there was no stockout, else series median
    miss = df["units_sold"].isna()
    if miss.any():
        fill_from_orders = miss & df["units_ordered"].notna() & ~df["stockout_flag"].astype(bool)
        df.loc[fill_from_orders, "units_sold"] = df.loc[fill_from_orders, "units_ordered"]
        still = df["units_sold"].isna()
        med = df.groupby(["sku_id", "warehouse_id"])["units_sold"].transform("median")
        df.loc[still, "units_sold"] = med[still].fillna(0).round()
        rep.add("imputation", "INFO", f"{int(miss.sum())} rows",
                f"units_sold imputed: {int(fill_from_orders.sum())} from units_ordered, {int(still.sum())} from series median",
                "imputed")
    # price missing -> forward fill within series, then product list price
    pmiss = df["selling_price"].isna()
    if pmiss.any():
        df["selling_price"] = df.groupby(["sku_id", "warehouse_id"])["selling_price"].transform(lambda s: s.ffill().bfill())
        if "products" in ref:
            lp = df["sku_id"].map(ref["products"].set_index("sku_id")["selling_price"])
            df["selling_price"] = df["selling_price"].fillna(lp)
        rep.add("imputation", "INFO", f"{int(pmiss.sum())} rows", "selling_price imputed by forward-fill within series",
                "imputed")
    # ordered < sold is inconsistent (cannot sell more than ordered)
    inc = df["units_ordered"].notna() & (df["units_ordered"] < df["units_sold"])
    if inc.any():
        rep.add("consistency", "WARNING", f"{int(inc.sum())} rows", "units_ordered < units_sold", "units_ordered set to units_sold")
        df.loc[inc, "units_ordered"] = df.loc[inc, "units_sold"]
    # censored demand
    so = df["stockout_flag"].astype(bool)
    censored_missing = so & df["units_ordered"].isna()
    rep.add("censored_demand", "INFO", f"{int(so.sum())} stockout days",
            f"{int(so.sum())} stockout days; on {int(censored_missing.sum())} of them the order book did not capture "
            "lost demand, so units_sold under-states demand", "demand reconstructed in preparation layer")
    # outliers: robust z-score vs. series median/MAD on non-promo days
    g = df.groupby(["sku_id", "warehouse_id"])["units_sold"]
    med = g.transform("median")
    mad = g.transform(lambda s: (s - s.median()).abs().median())
    scale = (1.4826 * mad).where(mad > 0, df.groupby(["sku_id", "warehouse_id"])["units_sold"].transform("std"))
    z = (df["units_sold"] - med) / scale.replace(0, np.nan)
    out = (z > 8) & ~df["promo_flag"].astype(bool) & (df["units_sold"] > 5)
    if out.any():
        rep.add("outliers", "WARNING", f"{int(out.sum())} rows",
                "Extreme values (robust z > 8, non-promo). Likely bulk orders: kept as genuine demand; "
                "forecast models cap them using training-window statistics", "flagged, kept")
    return df


def _rules_inventory(df, rep, ref):
    incons = (df["backorders"] > 0) & (df["available_stock"] > 0)
    if incons.any():
        rep.add("consistency", "WARNING", f"{int(incons.sum())} rows",
                "Backorders recorded while free stock is available – allocation run may be pending", "kept")
    return df


def _rules_purchase_orders(df, rep, ref):
    bad_status = ~df["status"].isin(VALID_PO_STATUS)
    if bad_status.any():
        rep.add("invalid_status", "ERROR", f"{int(bad_status.sum())} rows",
                f"Unknown status values {sorted(df.loc[bad_status, 'status'].astype(str).unique())[:5]}", "rows rejected")
        df = df.loc[~bad_status]
    if "actual_arrival" in df.columns:
        impossible = df["actual_arrival"].notna() & (df["actual_arrival"] < df["order_date"])
        if impossible.any():
            rep.add("date_logic", "ERROR", ",".join(df.loc[impossible, "po_id"].head(5)),
                    f"{int(impossible.sum())} POs arrive before they were ordered",
                    "actual_arrival nulled; excluded from lead-time statistics")
            df.loc[impossible, "actual_arrival"] = pd.NaT
    exp_bad = df["expected_arrival"] < df["order_date"]
    if exp_bad.any():
        rep.add("date_logic", "ERROR", f"{int(exp_bad.sum())} rows", "expected_arrival before order_date", "rows rejected")
        df = df.loc[~exp_bad]
    return df


def _rules_products(df, rep, ref):
    below = df["selling_price"] < df["unit_cost"]
    if below.any():
        rep.add("margin_check", "WARNING", ",".join(df.loc[below, "sku_id"].head(5)),
                f"{int(below.sum())} SKUs priced below unit cost", "kept – review pricing master data")
    bad_pack = df["pack_size"] < 1
    if bad_pack.any():
        rep.add("pack_size", "ERROR", f"{int(bad_pack.sum())} rows", "pack_size < 1", "set to 1")
        df.loc[bad_pack, "pack_size"] = 1
    return df


def _rules_suppliers(df, rep, ref):
    bad = (df["reliability"] < 0) | (df["reliability"] > 1)
    if bad.any():
        rep.add("range_check", "ERROR", f"{int(bad.sum())} rows", "reliability must be within [0, 1]", "clipped")
        df["reliability"] = df["reliability"].clip(0, 1)
    return df


_TABLE_RULES = {
    "demand_history": _rules_demand,
    "inventory": _rules_inventory,
    "purchase_orders": _rules_purchase_orders,
    "products": _rules_products,
    "suppliers": _rules_suppliers,
}


def validate_dataset(raw: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], list[ValidationReport]]:
    """Validate all tables in dependency order so FK checks use cleaned parents."""
    clean: dict[str, pd.DataFrame] = {}
    reports = []
    for table in LOAD_ORDER:
        if table not in raw:
            continue
        df, rep = validate_table(table, raw[table], reference=clean)
        if rep.fatal:
            raise ValueError(f"Table {table} failed validation: {[i.details for i in rep.issues]}")
        clean[table] = df
        reports.append(rep)
        log.info("Validated %-18s rows in=%-8d out=%-8d errors=%d warnings=%d", table, rep.rows_in, rep.rows_out,
                 rep.n_errors, rep.n_warnings)
    return clean, reports


def quality_summary(reports: list[ValidationReport]) -> pd.DataFrame:
    return pd.DataFrame([dict(table=r.table, rows_in=r.rows_in, rows_out=r.rows_out, errors=r.n_errors,
                              warnings=r.n_warnings, info=sum(i.severity == "INFO" for i in r.issues)) for r in reports])


def missing_value_profile(df: pd.DataFrame) -> pd.DataFrame:
    prof = pd.DataFrame({"missing": df.isna().sum(), "pct_missing": df.isna().mean() * 100, "dtype": df.dtypes.astype(str)})
    return prof.reset_index(names="column")
