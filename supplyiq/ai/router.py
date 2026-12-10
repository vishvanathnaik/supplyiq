"""Deterministic intent router – maps a planner's question to analytical tool calls.

Used (a) as the complete fallback when no LLM is configured and (b) as a
safety net if the LLM call fails. Pure keyword/regex logic: transparent,
testable, and it never guesses numbers.
"""
from __future__ import annotations

import re

SKU_RE = re.compile(r"\bSKU-?\s?(\d{5})\b", re.I)
WH_RE = re.compile(r"\b(?:WH-)?(NL|DE|FR)\b|\b(rotterdam|duisburg|lyon)\b", re.I)
PCT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", re.I)
DAYS_RE = re.compile(r"(\d+)\s*(?:days?|d\b)", re.I)
CITY = {"rotterdam": "WH-NL", "duisburg": "WH-DE", "lyon": "WH-FR"}


def extract_sku(q: str) -> str | None:
    m = SKU_RE.search(q)
    return f"SKU-{m.group(1)}" if m else None


def extract_warehouse(q: str) -> str | None:
    m = WH_RE.search(q)
    if not m:
        return None
    if m.group(1):
        return f"WH-{m.group(1).upper()}"
    return CITY[m.group(2).lower()]


def extract_pct(q: str) -> float | None:
    m = PCT_RE.search(q)
    if not m:
        return None
    v = float(m.group(1))
    if re.search(r"\b(decrease|drop|fall|decline|reduc|lower|down)\w*", q, re.I) and v > 0:
        v = -v
    return v


def route(question: str) -> list[tuple[str, dict]]:
    q = question.lower()
    sku = extract_sku(question)
    wh = extract_warehouse(question)
    pct = extract_pct(question)
    calls: list[tuple[str, dict]] = []

    if re.search(r"\b(order|purchase order|po)\b.*\b(create|place|raise|propose|approve)\b|"
                 r"\b(create|place|raise|propose)\b.*\b(order|po)\b", q) and sku:
        args = {"sku_id": sku, "warehouse_id": wh or "WH-NL"}
        return [("propose_purchase_order", args)]
    if any(w in q for w in ("what if", "what-if", "scenario", "simulate", "would a", "impact of", "how would")) or (
            pct is not None and any(w in q for w in ("demand", "lead time", "lead-time", "cost", "price"))):
        args: dict = {}
        if "lead" in q and "variab" in q:
            args["lead_time_variability_change_pct"] = pct if pct is not None else 50
        elif "lead" in q or "supplier delay" in q or "disruption" in q:
            args["lead_time_change_pct"] = pct if pct is not None else 50
        elif "cost" in q or "price" in q or "inflation" in q:
            args["unit_cost_change_pct"] = pct if pct is not None else 10
        elif "service" in q:
            m = re.search(r"(\d{2}(?:\.\d+)?)\s*%", q)
            args["service_level"] = float(m.group(1)) if m else 99
        else:
            args["demand_change_pct"] = pct if pct is not None else 20
        return [("run_scenario", args)]
    if sku and any(w in q for w in ("why", "forecast", "increase", "decrease", "explain")):
        return [("explain_forecast", {"sku_id": sku})]
    if sku:
        return [("get_sku_details", {"sku_id": sku})]
    if "forecast" in q and any(w in q for w in ("increase", "grow", "rise", "up", "higher")):
        return [("get_forecast_changes", {"direction": "increase"})]
    if "forecast" in q and any(w in q for w in ("decrease", "drop", "fall", "down", "lower")):
        return [("get_forecast_changes", {"direction": "decrease"})]
    if any(w in q for w in ("supplier", "vendor", "lead-time risk", "lead time risk", "delivery")):
        calls.append(("get_supplier_risk", {"limit": 5}))
    if any(w in q for w in ("excess", "overstock", "too much", "slow moving", "slow-moving", "dead stock", "ageing", "aging")):
        calls.append(("get_excess_inventory", {"limit": 10, **({"warehouse_id": wh} if wh else {})}))
    if any(w in q for w in ("replenish", "reorder", "re-order", "order this week", "need to order", "purchase",
                            "buy", "orders due", "this week")):
        m = DAYS_RE.search(q)
        days = int(m.group(1)) if m else (7 if "week" in q else 14 if "fortnight" in q else 7)
        calls.append(("get_replenishment_due", {"days": days, **({"warehouse_id": wh} if wh else {})}))
    if any(w in q for w in ("stockout", "stock-out", "stock out", "run out", "out of stock", "shortage", "at risk")):
        calls.append(("get_stockout_risk", {"limit": 10, **({"warehouse_id": wh} if wh else {})}))
    if any(w in q for w in ("attention", "priorit", "urgent", "immediate", "focus", "today")):
        calls.append(("get_attention_list", {"limit": 10}))
    if not calls and any(w in q for w in ("kpi", "overview", "summary", "how are we", "status", "accuracy", "turnover",
                                          "inventory value", "health")):
        calls.append(("get_kpi_summary", {}))
    return calls
