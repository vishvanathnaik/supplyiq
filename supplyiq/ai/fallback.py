"""Deterministic narrative generation – the assistant's voice when no LLM is available.

Templates only restate numbers that are present in the tool result, so the
fallback is grounded by construction.
"""
from __future__ import annotations


def _eur(v) -> str:
    return "n/a" if v is None else f"EUR {v:,.0f}"


def _pct(v, digits=0) -> str:
    return "n/a" if v is None else f"{v:.{digits}%}"


def narrate(tool: str, r: dict) -> str:
    if "error" in r:
        return f"I could not complete that request: {r['error']}"
    fn = _NARRATORS.get(tool)
    return fn(r) if fn else "Results are shown in the table below."


def _kpis(r):
    k = r["kpis"]
    return (f"As of {k['as_of']}: {k['total_skus']} SKUs across {k['sku_locations']} SKU-warehouse locations hold "
            f"{_eur(k['inventory_value'])} of stock (turnover {k['inventory_turnover']:.1f}×/year). "
            f"{k['stockout_risk_count']} locations have a >50% stockout probability and {k['stockouts_next_14d']} are "
            f"projected to run out within 14 days. Forecast accuracy (1 − WAPE) is {_pct(k['forecast_accuracy'], 1)} vs "
            f"{_pct(k['baseline_accuracy'], 1)} for the naive baseline. {k['orders_due']} order lines worth "
            f"{_eur(k['orders_value'])} are due now; {k['high_risk_suppliers']} suppliers are rated high risk.")


def _stockout(r):
    top = r["top"][:5]
    lines = "; ".join(f"{t['sku_id']} @ {t['warehouse_id']} ({_pct(t['stockout_probability'])}"
                      + (f", stockout ~{t['expected_stockout_date']}" if t.get("expected_stockout_date") else "") + ")"
                      for t in top)
    return (f"{r['n_at_risk_over_50pct']} of {r['n_evaluated']} SKU-warehouses have more than a 50% probability of "
            f"stocking out before replenishment can arrive. Highest risk: {lines}. "
            "Probability is based on the backtested forecast error and supplier lead-time variability.")


def _replen(r):
    if r["n_lines"] == 0:
        return f"No order lines are due in the next {r['window_days']} days."
    urg = ", ".join(f"{v} {k}" for k, v in r["by_urgency"].items())
    top = "; ".join(f"{l['sku_id']} @ {l['warehouse_id']}: {l['recommended_qty']:,.0f} units from "
                    f"{l['supplier_name']} ({_eur(l['estimated_cost'])}, {l['urgency']})" for l in r["lines"][:5])
    return (f"{r['n_lines']} order lines are due within {r['window_days']} days ({urg}), total estimated cost "
            f"{_eur(r['total_estimated_cost_eur'])}. Top lines: {top}.")


def _explain(r):
    ch = r.get("change_pct")
    direction = "up" if (ch or 0) > 0 else "down"
    txt = (f"{r['sku_id']} ({r['product_name']}) is forecast with {r['selected_model']} "
           f"(backtest WAPE {_pct(r['backtest_wape'])}). Next 28 days: {r['next_28d_forecast']:,.0f} units "
           f"(80% interval {r['next_28d_80pct_interval'][0]:,.0f}–{r['next_28d_80pct_interval'][1]:,.0f}) vs "
           f"{r['last_28d_units_sold']:,.0f} sold in the last 28 days")
    txt += f" ({direction} {abs(ch):.0%}). " if ch is not None else ". "
    return txt + "Drivers: " + " ".join(r["drivers"])


def _changes(r):
    top = "; ".join(f"{s['sku_id']} ({s['product_name']}): {s['recent_daily']:.1f} → {s['next28_daily']:.1f}/day "
                    f"({s['change_pct']:+.0%})" for s in r["skus"][:5])
    return f"Largest forecast {r['direction']}s ({r['comparison']}): {top}. Ask about a SKU for the drivers."


def _excess(r):
    top = "; ".join(f"{t['sku_id']} @ {t['warehouse_id']}: {t['excess_units']:,.0f} units ({_eur(t['excess_value'])}, "
                    f"{t['lifecycle_status']})" for t in r["top"][:5])
    return (f"{r['n_lines']} SKU-warehouses carry excess stock worth {_eur(r['total_excess_value_eur'])} in total "
            f"({r['definition']}) Largest: {top}.")


def _suppliers(r):
    top = "; ".join(f"{s['supplier_name']} (risk {s['risk_score']:.0f}, on-time {_pct(s['on_time_rate'])}, "
                    f"avg lead time {s['avg_lead_time']:.0f}±{(s['lead_time_std'] or 0):.0f} d"
                    + (", ON HOLD" if not s["is_active"] else "") + ")" for s in r["suppliers"][:5])
    return f"Suppliers creating the greatest lead-time risk: {top}."


def _scenario(r):
    d = r["delta_pct"]
    b, s = r["Baseline"], r["Scenario"]
    a = r["assumptions"]
    labels = {"demand_change_pct": "demand", "lead_time_change_pct": "supplier lead time",
              "lead_time_variability_change_pct": "lead-time variability", "unit_cost_change_pct": "unit cost"}
    changes = [f"{labels[k]} {v:+g}%" for k, v in a.items() if k in labels and v]
    if a.get("service_level") not in (None, "segment targets"):
        changes.append(f"uniform service level {a['service_level']:.1%}")
    desc = ", ".join(changes) or "no change"
    note = f" ({r['note']})" if r.get("note") else ""
    return (f"Scenario ({desc}){note} vs today's plan: safety stock value {_eur(b['safety_stock_value'])} → "
            f"{_eur(s['safety_stock_value'])} ({d.get('safety_stock_value', 0):+.1%}); working capital "
            f"{_eur(b['working_capital'])} → {_eur(s['working_capital'])} ({d.get('working_capital', 0):+.1%}); annual "
            f"holding cost {d.get('annual_holding_cost', 0):+.1%}; locations at >50% stockout risk on current stock "
            f"{b['skus_at_risk']:.0f} → {s['skus_at_risk']:.0f}.")


def _attention(r):
    top = "; ".join(f"{i['sku_id']} @ {i['warehouse_id']} ({i['why']})" for i in r["items"][:6])
    return f"Items needing attention first (score = {r['scoring']}): {top}."


def _sku(r):
    pol = r["policy_by_warehouse"]
    parts = "; ".join(f"{p['warehouse_id']}: on hand {p['on_hand']:,.0f}, ROP {p['reorder_point']:,.0f}, SS "
                      f"{p['safety_stock']:,.0f}, stockout risk {_pct(p['stockout_probability'])}" for p in pol)
    rec = "; ".join(f"{x['warehouse_id']}: {x['action']} {x['recommended_qty']:,.0f}" for x in r["recommendations"])
    return (f"{r['sku_id']} {r['product_name']} ({r['category']}, {r['lifecycle_status']}), forecast model "
            f"{r['forecast_model']}. {parts}. Recommendations – {rec}.")


def _propose(r):
    return (f"Purchase-order proposal #{r['approval_request_id']} created for {r['payload']['quantity']:,.0f} units of "
            f"{r['payload']['sku_id']} at {r['payload']['warehouse_id']} ({_eur(r['payload']['estimated_cost'])}). "
            "Status: PENDING – it must be approved by a planner on the Replenishment page; no order has been placed.")


_NARRATORS = {"get_kpi_summary": _kpis, "get_stockout_risk": _stockout, "get_replenishment_due": _replen,
              "explain_forecast": _explain, "get_forecast_changes": _changes, "get_excess_inventory": _excess,
              "get_supplier_risk": _suppliers, "run_scenario": _scenario, "get_attention_list": _attention,
              "get_sku_details": _sku, "propose_purchase_order": _propose}
