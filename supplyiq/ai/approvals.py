"""Human-in-the-loop approval queue.

The AI assistant (and any automated process) may only *propose* consequential
actions. Approval by a named human converts a proposal into a **Draft**
purchase order; rejection leaves operational data untouched. Every decision is
time-stamped and attributed.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import func, select

from supplyiq.db.database import read_sql, session_scope
from supplyiq.db.models import ApprovalRequest, PurchaseOrder


def create_request(action_type: str, payload: dict, rationale: str, requested_by: str) -> int:
    with session_scope() as s:
        req = ApprovalRequest(created_at=datetime.now(), action_type=action_type, payload_json=json.dumps(payload),
                              rationale=rationale[:2000], requested_by=requested_by, status="PENDING")
        s.add(req)
        s.flush()
        return int(req.id)


def list_requests(status: str | None = None) -> pd.DataFrame:
    q = "SELECT * FROM approval_requests"
    params = {}
    if status:
        q += " WHERE status = :st"
        params["st"] = status
    return read_sql(q + " ORDER BY id DESC", params)


def decide(request_id: int, approve: bool, decided_by: str) -> dict:
    """Approve or reject. Approval creates a Draft PO (status 'Draft'), never a released order."""
    if not decided_by or not decided_by.strip():
        raise ValueError("decided_by (the approving person) is required")
    with session_scope() as s:
        req = s.get(ApprovalRequest, request_id)
        if req is None:
            raise KeyError(f"Approval request {request_id} not found")
        if req.status != "PENDING":
            raise ValueError(f"Request {request_id} already {req.status}")
        req.status = "APPROVED" if approve else "REJECTED"
        req.decided_by = decided_by.strip()[:40]
        req.decided_at = datetime.now()
        if approve and req.action_type == "CREATE_PURCHASE_ORDER":
            p = json.loads(req.payload_json)
            n = s.execute(select(func.count()).select_from(PurchaseOrder).where(PurchaseOrder.status == "Draft")).scalar()
            po_id = f"PO-D{int(n) + 1:06d}"
            today = datetime.now().date()
            lt = int(p.get("lead_time_days", 14))
            s.add(PurchaseOrder(po_id=po_id, supplier_id=p["supplier_id"], sku_id=p["sku_id"],
                                warehouse_id=p["warehouse_id"], order_qty=float(p["quantity"]),
                                unit_cost=float(p["unit_cost"]), order_date=today,
                                expected_arrival=today + timedelta(days=lt), actual_arrival=None, status="Draft"))
            req.result_reference = po_id
        return dict(id=req.id, status=req.status, decided_by=req.decided_by, result_reference=req.result_reference)
