import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import fdate, SERIES, STATUS, URGENCY_ICON, context, download_button, eur, fig_style, num, page_header, synthetic_banner
from supplyiq.ai import approvals
from supplyiq.ai.tools import propose_purchase_order
from supplyiq.inventory.replenishment import project_inventory, scheduled_receipts

page_header("Replenishment Planning", "What to order, how much, from whom and by when – with MOQ, pack-size, "
            "supplier-availability and warehouse-capacity constraints applied.")
synthetic_banner()
ctx = context()
rec = ctx.recommendations.copy()
rec["urgency_label"] = rec["urgency"].map(lambda u: f"{URGENCY_ICON[u]} {u}")

f = st.columns(4)
actions = f[0].multiselect("Action", ["EXPEDITE", "ORDER", "MONITOR", "NO_ACTION"], default=["EXPEDITE", "ORDER"])
whs = f[1].multiselect("Warehouse", sorted(rec["warehouse_id"].unique()))
sups = f[2].multiselect("Supplier", sorted(rec["supplier_name"].dropna().unique()))
search = f[3].text_input("Search SKU / product")
view = rec[rec["action"].isin(actions)] if actions else rec
if whs:
    view = view[view["warehouse_id"].isin(whs)]
if sups:
    view = view[view["supplier_name"].isin(sups)]
if search:
    view = view[view["sku_id"].str.contains(search, case=False) | view["product_name"].str.contains(search, case=False)]
view = view.assign(_u=view["urgency"].map({"Critical": 0, "High": 1, "Medium": 2, "Low": 3})).sort_values(
    ["_u", "estimated_cost"], ascending=[True, False])

m = st.columns(5)
m[0].metric("Order lines", f"{int((view['recommended_qty'] > 0).sum()):,}")
m[1].metric("Estimated purchase value", eur(view["estimated_cost"].sum()))
m[2].metric("⛔ Critical (expedite)", f"{int((view['urgency'] == 'Critical').sum())}")
m[3].metric("Need planner approval (AZ)", f"{int(view['constraint_notes'].str.contains('approval').sum())}")
m[4].metric("Capacity-adjusted lines", f"{int(view['constraint_notes'].str.contains('capacity').sum())}")

st.dataframe(view[["urgency_label", "action", "sku_id", "warehouse_id", "product_name", "recommended_qty",
                   "recommended_order_date", "expected_stockout_date", "expected_arrival_date", "supplier_name",
                   "unit_cost", "estimated_cost", "inventory_position", "projected_inventory_after", "constraint_notes",
                   "supplier_reason"]],
             hide_index=True, use_container_width=True, height=380,
             column_config={"urgency_label": "Urgency",
                            **{c: st.column_config.DateColumn(c.replace("_", " ").capitalize(), format="YYYY-MM-DD")
                               for c in ("recommended_order_date", "expected_stockout_date", "expected_arrival_date")}, "recommended_qty": st.column_config.NumberColumn("Qty", format="%d"),
                            "estimated_cost": st.column_config.NumberColumn("Est. cost", format="euro"),
                            "unit_cost": st.column_config.NumberColumn(format="€%.2f"),
                            "projected_inventory_after": st.column_config.NumberColumn("IP after arrival", format="%.0f"),
                            "inventory_position": st.column_config.NumberColumn("IP now", format="%.0f")})
download_button(view.drop(columns=["_u", "urgency_label", "run_id"]), "Download purchase-order recommendations (CSV)",
                "po_recommendations.csv")

st.markdown("---")
c1, c2 = st.columns([1.5, 1])
with c1:
    st.markdown("##### Projected stock for one SKU-warehouse")
    keys = (view["sku_id"] + " @ " + view["warehouse_id"]).tolist() or (rec["sku_id"] + " @ " + rec["warehouse_id"]).tolist()
    key = st.selectbox("SKU-warehouse", keys)
    sku, wh = key.split(" @ ")
    r = rec[(rec["sku_id"] == sku) & (rec["warehouse_id"] == wh)].iloc[0]
    p = ctx.policy[(ctx.policy["sku_id"] == sku) & (ctx.policy["warehouse_id"] == wh)].iloc[0]
    sel_model = ctx.selection.set_index("sku_id").at[sku, "selected_model"]
    fc = ctx.forecasts[(ctx.forecasts["sku_id"] == sku) & (ctx.forecasts["warehouse_id"] == wh)
                       & (ctx.forecasts["model"] == sel_model)].sort_values("horizon_day")
    F = fc["forecast"].to_numpy()
    sched = scheduled_receipts(ctx.purchase_orders, ctx.as_of, len(F)).get((sku, wh), np.zeros(len(F)))
    inv = ctx.inventory[(ctx.inventory["sku_id"] == sku) & (ctx.inventory["warehouse_id"] == wh)].iloc[0]
    free = max(inv["available_stock"], 0)
    base = project_inventory(free, sched, F)
    with_order = base.copy()
    if r["recommended_qty"] > 0 and pd.notna(r["expected_arrival_date"]):
        arr = (pd.Timestamp(r["expected_arrival_date"]) - ctx.as_of).days
        if 0 < arr <= len(F):
            add = np.zeros(len(F))
            add[arr - 1] = r["recommended_qty"]
            with_order = project_inventory(free, sched + add, F)
    dates = pd.to_datetime(fc["date"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=base, name="Without new order", line=dict(color="#9c9c9c", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=dates, y=with_order, name="With recommended order", line=dict(color=SERIES[0], width=2)))
    fig.add_hline(y=p["safety_stock"], line=dict(color=STATUS["serious"], width=1, dash="dash"),
                  annotation_text="Safety stock", annotation_position="top left")
    fig.add_hline(y=0, line=dict(color=STATUS["critical"], width=1))
    if sched.sum() > 0:
        sd = dates[sched > 0]
        fig.add_trace(go.Scatter(x=sd, y=with_order[sched > 0], mode="markers", name="Open PO receipt",
                                 marker=dict(size=10, symbol="triangle-up", color=SERIES[2], line=dict(color="white", width=1))))
    fig.update_yaxes(title="Projected free stock (units)")
    st.plotly_chart(fig_style(fig, 360, f"{sku} @ {wh} – 90-day projection"), use_container_width=True)
    st.caption(r["rationale"])
with c2:
    st.markdown("##### Recommendation")
    st.markdown(f"**{URGENCY_ICON[r['urgency']]} {r['urgency']} – {r['action']}**")
    st.markdown(f"- Order **{num(r['recommended_qty'])} units** on **{fdate(r['recommended_order_date'])}**\n"
                f"- Supplier: **{r['supplier_name']}** – {r['supplier_reason']}\n"
                f"- Expected arrival: {fdate(r['expected_arrival_date'])}; expected stockout without action: "
                f"{fdate(r['expected_stockout_date'], 'none within 90 days')}\n"
                f"- Estimated cost: **{eur(r['estimated_cost'], 2)}**\n"
                f"- Constraints: {r['constraint_notes'] or 'none'}")
    if r["recommended_qty"] > 0:
        if st.button("Submit for approval", type="primary", key=f"prop_{key}"):
            res = propose_purchase_order(ctx, sku, wh, reason="Planner submitted from Replenishment page")
            if "error" in res:
                st.error(res["error"])
            else:
                st.success(f"Approval request #{res['approval_request_id']} created – see the queue below.")

st.markdown("---")
st.markdown("##### Human approval queue")
st.caption("Proposals from the AI assistant or planners. Nothing changes in purchasing data until a named person "
           "approves; approval creates a **Draft** purchase order for release in the ERP.")
q = approvals.list_requests()
if q.empty:
    st.info("No approval requests yet. Ask the AI assistant to propose an order, or submit one above.")
else:
    q["payload"] = q["payload_json"].map(json.loads)
    q["sku"] = q["payload"].map(lambda p: f"{p.get('sku_id')} @ {p.get('warehouse_id')}")
    q["qty"] = q["payload"].map(lambda p: p.get("quantity"))
    q["value"] = q["payload"].map(lambda p: p.get("estimated_cost"))
    st.dataframe(q[["id", "created_at", "status", "requested_by", "sku", "qty", "value", "decided_by",
                    "result_reference", "rationale"]], hide_index=True, use_container_width=True)
    pending = q[q["status"] == "PENDING"]
    if len(pending):
        a1, a2, a3, a4 = st.columns([1, 1.4, 0.8, 0.8])
        rid = a1.selectbox("Request", pending["id"].tolist())
        who = a2.text_input("Your name (required)", key="approver")
        if a3.button("Approve", type="primary"):
            try:
                st.success(approvals.decide(int(rid), True, who))
            except ValueError as e:
                st.error(str(e))
        if a4.button("Reject"):
            try:
                st.warning(approvals.decide(int(rid), False, who))
            except ValueError as e:
                st.error(str(e))

st.markdown("##### Purchase value by supplier (lines due now)")
due = rec[rec["action"].isin(["ORDER", "EXPEDITE"])].groupby("supplier_name")["estimated_cost"].sum().sort_values()
fig = go.Figure(go.Bar(x=due.values, y=due.index, orientation="h", marker=dict(color=SERIES[0], cornerradius=4),
                       hovertemplate="%{y}: €%{x:,.0f}<extra></extra>"))
fig.update_layout(hovermode="closest")
fig.update_xaxes(title="EUR")
st.plotly_chart(fig_style(fig, 460), use_container_width=True)
