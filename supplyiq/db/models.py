"""Relational data model (SQLAlchemy 2.x declarative).

Two groups of tables:

* **Operational master & transactional data** – warehouses, suppliers, products,
  supplier_products, demand_history, inventory, purchase_orders.
* **Analytical outputs** – written by the planning pipeline (forecasts,
  backtest results, model selection, inventory policy, replenishment
  recommendations, data-quality issues, pipeline runs, approval requests).

The schema is portable between PostgreSQL and SQLite (no vendor-specific types).
"""
from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA_VERSION = 1


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Master data
# ---------------------------------------------------------------------------
class Warehouse(Base):
    __tablename__ = "warehouses"
    warehouse_id: Mapped[str] = mapped_column(String(10), primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    city: Mapped[str] = mapped_column(String(60))
    country: Mapped[str] = mapped_column(String(2))
    capacity_m3: Mapped[float] = mapped_column(Float)


class Supplier(Base):
    __tablename__ = "suppliers"
    supplier_id: Mapped[str] = mapped_column(String(10), primary_key=True)
    supplier_name: Mapped[str] = mapped_column(String(80))
    country: Mapped[str] = mapped_column(String(2))
    avg_lead_time_days: Mapped[float] = mapped_column(Float)
    lead_time_std_days: Mapped[float] = mapped_column(Float)
    min_order_qty: Mapped[int] = mapped_column(Integer)
    reliability: Mapped[float] = mapped_column(Float)  # contractual / historical on-time probability
    unit_cost_index: Mapped[float] = mapped_column(Float)  # price level vs. market (1.0 = market)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class Product(Base):
    __tablename__ = "products"
    sku_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    product_name: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(40), index=True)
    unit_cost: Mapped[float] = mapped_column(Float)
    selling_price: Mapped[float] = mapped_column(Float)
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.supplier_id"), index=True)
    min_order_qty: Mapped[int] = mapped_column(Integer)
    pack_size: Mapped[int] = mapped_column(Integer)
    unit_volume_m3: Mapped[float] = mapped_column(Float)
    shelf_life_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    introduction_date: Mapped[date] = mapped_column(Date)
    lifecycle_status: Mapped[str] = mapped_column(String(16))  # New / Active / Phase-out
    # Generator ground truth. Kept for documentation/QA only – the analytics never read it.
    synthetic_pattern: Mapped[str] = mapped_column(String(20))


class SupplierProduct(Base):
    """Approved supplier list: a SKU can be sourced from a primary and optional alternate supplier."""

    __tablename__ = "supplier_products"
    sku_id: Mapped[str] = mapped_column(ForeignKey("products.sku_id"), primary_key=True)
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.supplier_id"), primary_key=True)
    unit_purchase_cost: Mapped[float] = mapped_column(Float)
    lead_time_days: Mapped[float] = mapped_column(Float)
    lead_time_std_days: Mapped[float] = mapped_column(Float)
    min_order_qty: Mapped[int] = mapped_column(Integer)
    pack_size: Mapped[int] = mapped_column(Integer)
    is_primary: Mapped[bool] = mapped_column(Boolean)


# ---------------------------------------------------------------------------
# Transactional data
# ---------------------------------------------------------------------------
class DemandHistory(Base):
    __tablename__ = "demand_history"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[date] = mapped_column(Date)
    sku_id: Mapped[str] = mapped_column(ForeignKey("products.sku_id"))
    warehouse_id: Mapped[str] = mapped_column(ForeignKey("warehouses.warehouse_id"))
    units_sold: Mapped[float] = mapped_column(Float)
    units_ordered: Mapped[float | None] = mapped_column(Float, nullable=True)
    stockout_flag: Mapped[bool] = mapped_column(Boolean)
    promo_flag: Mapped[bool] = mapped_column(Boolean)
    selling_price: Mapped[float] = mapped_column(Float)
    season: Mapped[str] = mapped_column(String(8))
    is_holiday: Mapped[bool] = mapped_column(Boolean)
    __table_args__ = (
        UniqueConstraint("date", "sku_id", "warehouse_id", name="uq_demand_day"),
        Index("ix_demand_sku_date", "sku_id", "date"),
    )


class Inventory(Base):
    __tablename__ = "inventory"
    sku_id: Mapped[str] = mapped_column(ForeignKey("products.sku_id"), primary_key=True)
    warehouse_id: Mapped[str] = mapped_column(ForeignKey("warehouses.warehouse_id"), primary_key=True)
    snapshot_date: Mapped[date] = mapped_column(Date)
    available_stock: Mapped[float] = mapped_column(Float)
    reserved_stock: Mapped[float] = mapped_column(Float)
    incoming_stock: Mapped[float] = mapped_column(Float)
    backorders: Mapped[float] = mapped_column(Float)
    safety_stock: Mapped[float] = mapped_column(Float)  # parameter currently held in the ERP (legacy rule)
    holding_cost_per_unit_year: Mapped[float] = mapped_column(Float)


class PurchaseOrder(Base):
    __tablename__ = "purchase_orders"
    po_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.supplier_id"), index=True)
    sku_id: Mapped[str] = mapped_column(ForeignKey("products.sku_id"), index=True)
    warehouse_id: Mapped[str] = mapped_column(ForeignKey("warehouses.warehouse_id"))
    order_qty: Mapped[float] = mapped_column(Float)
    unit_cost: Mapped[float] = mapped_column(Float)
    order_date: Mapped[date] = mapped_column(Date)
    expected_arrival: Mapped[date] = mapped_column(Date)
    actual_arrival: Mapped[date | None] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String(12))  # Received / In Transit / Delayed / Cancelled / Draft


# ---------------------------------------------------------------------------
# Analytical outputs
# ---------------------------------------------------------------------------
class PipelineRun(Base):
    __tablename__ = "pipeline_runs"
    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    status: Mapped[str] = mapped_column(String(16))
    as_of_date: Mapped[date] = mapped_column(Date)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class Forecast(Base):
    __tablename__ = "forecasts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(32), index=True)
    sku_id: Mapped[str] = mapped_column(String(12))
    warehouse_id: Mapped[str] = mapped_column(String(10))  # 'ALL' = network level
    date: Mapped[date] = mapped_column(Date)
    horizon_day: Mapped[int] = mapped_column(Integer)
    model: Mapped[str] = mapped_column(String(24))
    forecast: Mapped[float] = mapped_column(Float)
    lower_80: Mapped[float | None] = mapped_column(Float, nullable=True)
    upper_80: Mapped[float | None] = mapped_column(Float, nullable=True)
    lower_95: Mapped[float | None] = mapped_column(Float, nullable=True)
    upper_95: Mapped[float | None] = mapped_column(Float, nullable=True)
    __table_args__ = (Index("ix_fc_sku_wh", "sku_id", "warehouse_id"),)


class BacktestResult(Base):
    __tablename__ = "backtest_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(32), index=True)
    sku_id: Mapped[str] = mapped_column(String(12), index=True)
    model: Mapped[str] = mapped_column(String(24))
    fold: Mapped[int] = mapped_column(Integer)
    origin_date: Mapped[date] = mapped_column(Date)
    n_obs: Mapped[int] = mapped_column(Integer)
    actual_sum: Mapped[float] = mapped_column(Float)
    abs_error_sum: Mapped[float] = mapped_column(Float)
    sq_error_sum: Mapped[float] = mapped_column(Float)
    error_sum: Mapped[float] = mapped_column(Float)
    mae: Mapped[float] = mapped_column(Float)
    rmse: Mapped[float] = mapped_column(Float)
    wape: Mapped[float | None] = mapped_column(Float, nullable=True)
    mape: Mapped[float | None] = mapped_column(Float, nullable=True)
    bias: Mapped[float | None] = mapped_column(Float, nullable=True)


class ModelSelection(Base):
    __tablename__ = "model_selection"
    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    sku_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    demand_class: Mapped[str] = mapped_column(String(16))
    adi: Mapped[float] = mapped_column(Float)
    cv2: Mapped[float] = mapped_column(Float)
    has_trend: Mapped[bool] = mapped_column(Boolean)
    trend_slope_pct: Mapped[float] = mapped_column(Float)
    weekly_seasonality: Mapped[bool] = mapped_column(Boolean)
    annual_seasonality: Mapped[bool] = mapped_column(Boolean)
    history_days: Mapped[int] = mapped_column(Integer)
    candidate_models: Mapped[str] = mapped_column(String(200))
    selected_model: Mapped[str] = mapped_column(String(24))
    baseline_model: Mapped[str] = mapped_column(String(24))
    wape_selected: Mapped[float | None] = mapped_column(Float, nullable=True)
    wape_baseline: Mapped[float | None] = mapped_column(Float, nullable=True)
    bias_selected: Mapped[float | None] = mapped_column(Float, nullable=True)
    mae_selected: Mapped[float | None] = mapped_column(Float, nullable=True)
    rmse_selected: Mapped[float | None] = mapped_column(Float, nullable=True)
    fva_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_std_daily: Mapped[float] = mapped_column(Float)
    selection_reason: Mapped[str] = mapped_column(Text)


class InventoryPolicy(Base):
    __tablename__ = "inventory_policy"
    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    sku_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    warehouse_id: Mapped[str] = mapped_column(String(10), primary_key=True)
    abc_class: Mapped[str] = mapped_column(String(1))
    xyz_class: Mapped[str] = mapped_column(String(1))
    segment: Mapped[str] = mapped_column(String(2))
    policy_name: Mapped[str] = mapped_column(String(60))
    service_level: Mapped[float] = mapped_column(Float)
    review_period_days: Mapped[int] = mapped_column(Integer)
    avg_daily_forecast: Mapped[float] = mapped_column(Float)
    sigma_daily: Mapped[float] = mapped_column(Float)
    lead_time_days: Mapped[float] = mapped_column(Float)
    lead_time_std_days: Mapped[float] = mapped_column(Float)
    safety_stock: Mapped[float] = mapped_column(Float)
    reorder_point: Mapped[float] = mapped_column(Float)
    eoq: Mapped[float] = mapped_column(Float)
    order_up_to: Mapped[float] = mapped_column(Float)
    inventory_position: Mapped[float] = mapped_column(Float)
    on_hand: Mapped[float] = mapped_column(Float)
    days_of_cover: Mapped[float | None] = mapped_column(Float, nullable=True)
    stockout_probability: Mapped[float] = mapped_column(Float)
    expected_fill_rate: Mapped[float] = mapped_column(Float)
    excess_units: Mapped[float] = mapped_column(Float)
    excess_value: Mapped[float] = mapped_column(Float)
    inventory_value: Mapped[float] = mapped_column(Float)
    legacy_safety_stock: Mapped[float] = mapped_column(Float)


class ReplenishmentRecommendation(Base):
    __tablename__ = "replenishment_recommendations"
    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    sku_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    warehouse_id: Mapped[str] = mapped_column(String(10), primary_key=True)
    action: Mapped[str] = mapped_column(String(16))  # ORDER / MONITOR / NO_ACTION / EXPEDITE
    urgency: Mapped[str] = mapped_column(String(10))  # Critical / High / Medium / Low
    recommended_qty: Mapped[float] = mapped_column(Float)
    recommended_order_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    expected_stockout_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    expected_arrival_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    supplier_id: Mapped[str] = mapped_column(String(10))
    supplier_reason: Mapped[str] = mapped_column(Text)
    unit_cost: Mapped[float] = mapped_column(Float)
    estimated_cost: Mapped[float] = mapped_column(Float)
    inventory_position: Mapped[float] = mapped_column(Float)
    projected_inventory_after: Mapped[float] = mapped_column(Float)
    constraint_notes: Mapped[str] = mapped_column(Text)
    rationale: Mapped[str] = mapped_column(Text)


class DataQualityIssue(Base):
    __tablename__ = "data_quality_issues"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(32), index=True)
    table_name: Mapped[str] = mapped_column(String(40))
    check_name: Mapped[str] = mapped_column(String(60))
    severity: Mapped[str] = mapped_column(String(10))  # ERROR / WARNING / INFO
    record_key: Mapped[str] = mapped_column(String(120))
    details: Mapped[str] = mapped_column(Text)
    action_taken: Mapped[str] = mapped_column(String(120))


class ApprovalRequest(Base):
    """Human-in-the-loop queue: the AI assistant may only *propose* consequential actions."""

    __tablename__ = "approval_requests"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    action_type: Mapped[str] = mapped_column(String(40))
    payload_json: Mapped[str] = mapped_column(Text)
    rationale: Mapped[str] = mapped_column(Text)
    requested_by: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(12), default="PENDING")  # PENDING / APPROVED / REJECTED
    decided_by: Mapped[str | None] = mapped_column(String(40), nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    result_reference: Mapped[str | None] = mapped_column(String(40), nullable=True)


class SchemaVersion(Base):
    __tablename__ = "schema_version"
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    applied_at: Mapped[datetime] = mapped_column(DateTime)


OPERATIONAL_TABLES = [
    "warehouses",
    "suppliers",
    "products",
    "supplier_products",
    "demand_history",
    "inventory",
    "purchase_orders",
]
ANALYTICAL_TABLES = [
    "forecasts",
    "backtest_results",
    "model_selection",
    "inventory_policy",
    "replenishment_recommendations",
    "data_quality_issues",
    "pipeline_runs",
]
