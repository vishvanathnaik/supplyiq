"""SupplyIQ REST API (FastAPI).

Exposes the same service layer the Streamlit app uses, so integrations (ERP,
BI tools, schedulers) get identical numbers. Interactive docs at ``/docs``.

Run:  uvicorn api.main:app --reload
"""
from __future__ import annotations

import io
import json
import math
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from supplyiq import __version__
from supplyiq.ai import approvals
from supplyiq.ai.assistant import PlanningAssistant
from supplyiq.ai.llm import provider_status
from supplyiq.config import get_settings
from supplyiq.data.validation import SCHEMAS, validate_table
from supplyiq.db.database import backend_name
from supplyiq.logging_config import configure_logging, get_logger
from supplyiq.scenarios.engine import compare_scenarios, preset_scenarios
from supplyiq.services import analytics as an

configure_logging(get_settings().log_level)
log = get_logger("api")
app = FastAPI(title="SupplyIQ API", version=__version__,
              description="Demand forecasting & inventory optimisation – synthetic demonstration data.")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _json(obj):
    """Make pandas/numpy output JSON-safe (NaN/inf -> null, timestamps -> ISO)."""
    if isinstance(obj, pd.DataFrame):
        return json.loads(obj.replace([np.inf, -np.inf], np.nan).to_json(orient="records", date_format="iso"))
    if isinstance(obj, dict):
        return {k: _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def _ctx():
    try:
        return an.get_context()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health():
    run = an.latest_run()
    return {"status": "ok", "version": __version__, "database": backend_name(),
            "latest_run": _json(run) if run else None, "ai_mode": provider_status()["active"]}


@app.get("/kpis")
def kpis():
    return _json(an.executive_kpis(_ctx()))


@app.get("/skus")
def skus(category: str | None = None, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
    p = _ctx().products
    if category:
        p = p[p["category"].str.lower() == category.lower()]
    return {"total": int(len(p)), "items": _json(p.iloc[offset: offset + limit].drop(columns=["synthetic_pattern"]))}


@app.get("/skus/{sku_id}")
def sku(sku_id: str):
    try:
        return _json(an.sku_overview(_ctx(), sku_id.upper()))
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/forecast/{sku_id}")
def forecast(sku_id: str, warehouse_id: str = "ALL", horizon: int = Query(30, description="7, 14, 30, 60 or 90")):
    if horizon not in (7, 14, 30, 60, 90):
        raise HTTPException(422, "horizon must be one of 7, 14, 30, 60, 90")
    ctx = _ctx()
    sku_id = sku_id.upper()
    sel = ctx.selection[ctx.selection["sku_id"] == sku_id]
    if sel.empty:
        raise HTTPException(404, f"No forecast for {sku_id}")
    fc = ctx.forecasts[(ctx.forecasts["sku_id"] == sku_id) & (ctx.forecasts["warehouse_id"] == warehouse_id.upper())
                       & (ctx.forecasts["horizon_day"] <= horizon)]
    return {"sku_id": sku_id, "warehouse_id": warehouse_id.upper(), "horizon_days": horizon,
            "selection": _json(sel.iloc[0].to_dict()),
            "total_by_model": _json(fc.groupby("model")["forecast"].sum().round(2).to_dict()),
            "daily": _json(fc[["date", "model", "forecast", "lower_80", "upper_80", "lower_95", "upper_95"]])}


@app.get("/backtest/summary")
def backtest_summary():
    ctx = _ctx()
    return {"overall": _json(an.forecast_accuracy_summary(ctx)), "by_model": _json(an.model_leaderboard(ctx)),
            "by_demand_class": _json(an.accuracy_by(ctx, "demand_class"))}


@app.get("/inventory/policy")
def inventory_policy(segment: str | None = None, warehouse_id: str | None = None,
                     limit: int = Query(200, ge=1, le=5000)):
    pol = _ctx().policy
    if segment:
        pol = pol[pol["segment"] == segment.upper()]
    if warehouse_id:
        pol = pol[pol["warehouse_id"] == warehouse_id.upper()]
    return {"total": int(len(pol)), "items": _json(pol.head(limit))}


@app.get("/replenishment")
def replenishment(action: str | None = None, urgency: str | None = None, limit: int = Query(200, ge=1, le=5000)):
    rec = _ctx().recommendations
    if action:
        rec = rec[rec["action"] == action.upper()]
    if urgency:
        rec = rec[rec["urgency"].str.lower() == urgency.lower()]
    return {"total": int(len(rec)), "total_cost": float(rec["estimated_cost"].sum()), "items": _json(rec.head(limit))}


@app.get("/suppliers")
def suppliers():
    return _json(an.supplier_scorecard(_ctx()))


class ScenarioRequest(BaseModel):
    demand_change_pct: float = Field(0, ge=-90, le=300)
    demand_volatility_change_pct: float = Field(0, ge=-90, le=300)
    lead_time_change_pct: float = Field(0, ge=-90, le=300)
    lead_time_variability_change_pct: float = Field(0, ge=-90, le=500)
    service_level: float | None = Field(None, ge=0.5, lt=1.0)
    unit_cost_change_pct: float = Field(0, ge=-90, le=300)
    holding_rate: float | None = Field(None, gt=0, le=1)
    ordering_cost: float | None = Field(None, ge=0, le=10000)
    inventory_change_pct: float = Field(0, ge=-100, le=500)
    include_presets: bool = True


@app.post("/scenarios/run")
def run_scenario(req: ScenarioRequest):
    ctx = _ctx()
    base = ctx.default_params()
    custom = base.with_(demand_multiplier=1 + req.demand_change_pct / 100,
                        demand_volatility_multiplier=1 + req.demand_volatility_change_pct / 100,
                        lead_time_multiplier=1 + req.lead_time_change_pct / 100,
                        lead_time_std_multiplier=1 + req.lead_time_variability_change_pct / 100,
                        service_level_override=req.service_level,
                        unit_cost_multiplier=1 + req.unit_cost_change_pct / 100,
                        holding_rate=req.holding_rate or base.holding_rate,
                        ordering_cost=req.ordering_cost if req.ordering_cost is not None else base.ordering_cost,
                        inventory_multiplier=1 + req.inventory_change_pct / 100)
    scen = preset_scenarios(base) if req.include_presets else {"Baseline": base}
    scen["Custom"] = custom
    frame, F = ctx.planning_frame
    return _json(compare_scenarios(frame, F, scen).reset_index())


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[dict] = Field(default_factory=list)


@app.post("/assistant/ask")
def ask(req: AskRequest):
    ans = PlanningAssistant(_ctx()).ask(req.question, req.history)
    return _json({"answer": ans.text, "mode": ans.mode, "warnings": ans.warnings,
                  "unverified_numbers": ans.unverified_numbers, "pending_approvals": ans.pending_approvals,
                  "tool_calls": [{"name": c["name"], "args": c["args"], "result": c["result"]} for c in ans.tool_calls]})


@app.get("/assistant/status")
def assistant_status():
    return provider_status()


@app.get("/approvals")
def list_approvals(status: str | None = None):
    return _json(approvals.list_requests(status.upper() if status else None))


class Decision(BaseModel):
    approve: bool
    decided_by: str = Field(..., min_length=2, max_length=40)


@app.post("/approvals/{request_id}/decision")
def decide(request_id: int, d: Decision):
    try:
        res = approvals.decide(request_id, d.approve, d.decided_by)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    an.clear_cache()
    return res


@app.get("/data-quality")
def data_quality():
    return _json(_ctx().dq_issues)


@app.post("/data/validate/{table}")
async def validate_upload(table: str, file: UploadFile = File(...)):
    if table not in SCHEMAS:
        raise HTTPException(400, f"Unknown table {table}; expected one of {sorted(SCHEMAS)}")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 50 MB)")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(400, f"Could not parse CSV: {exc}") from exc
    ctx = an.get_context()
    ref = {"products": ctx.products, "suppliers": ctx.suppliers, "warehouses": ctx.warehouses}
    clean, rep = validate_table(table, df, reference=ref)
    return JSONResponse(_json({"table": table, "rows_in": rep.rows_in, "rows_out": rep.rows_out,
                               "accepted": not rep.fatal and rep.n_errors == 0, "fatal": rep.fatal, "errors": rep.n_errors,
                               "warnings": rep.n_warnings, "issues": rep.to_frame()}))
