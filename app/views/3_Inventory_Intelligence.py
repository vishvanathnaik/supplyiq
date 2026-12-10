import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import SEQ, SERIES, STATUS, context, download_button, eur, fig_style, num, page_header, pct, synthetic_banner
from supplyiq.inventory.classification import segment_matrix
from supplyiq.inventory.optimisation import eoq, safety_stock, total_annual_cost, z_score
from supplyiq.inventory.planner import inventory_ageing, list_policies

page_header("Inventory Intelligence", "ABC-XYZ segmentation, safety stock and reorder points, ageing, excess and "
            "stockout risk – per SKU and warehouse.")
synthetic_banner()
ctx = context()
pol = ctx.policy.copy()

f1, f2, _ = st.columns([1, 1, 2])
wh = f1.selectbox("Warehouse", ["All"] + sorted(pol["warehouse_id"].unique()))
cat = f2.selectbox("Category", ["All"] + sorted(pol["category"].unique()))
if wh != "All":
    pol = pol[pol["warehouse_id"] == wh]
if cat != "All":
    pol = pol[pol["category"] == cat]

m = st.columns(5)
m[0].metric("Inventory value", eur(pol["inventory_value"].sum()))
m[1].metric("Recommended safety stock", eur((pol["safety_stock"] * pol["unit_cost"]).sum()),
            f"legacy {eur((pol['legacy_safety_stock'] * pol['unit_cost']).sum())}", delta_color="off")
m[2].metric("Excess stock", eur(pol["excess_value"].sum()), f"{int((pol['excess_units'] > 0).sum())} locations",
            delta_color="off")
cover = pol.loc[pol["avg_daily_forecast"] > 0, "days_of_cover"]
m[3].metric("Median days of cover", num(cover.median()))
m[4].metric("Locations >50% stockout risk", f"{int((pol['stockout_probability'] > 0.5).sum())}",
            f"of {len(pol)}", delta_color="off")

tab_seg, tab_ss, tab_age, tab_risk = st.tabs(["ABC-XYZ segmentation", "Safety stock & reorder points",
                                              "Ageing & excess", "Stockout risk"])

with tab_seg:
    cls = pol.drop_duplicates("sku_id").copy()
    cls["annual_value"] = pol.groupby("sku_id").apply(
        lambda g: (g["avg_daily_forecast"] * 365 * g["unit_cost"]).sum()).reindex(cls["sku_id"]).values
    counts, share = segment_matrix(cls)
    c1, c2 = st.columns([1.1, 1])
    with c1:
        text = [[f"<b>{counts.loc[a, x]}</b> SKUs<br>{share.loc[a, x]:.0%} of value" for x in "XYZ"] for a in "ABC"]
        fig = go.Figure(go.Heatmap(z=share.values, x=["X – stable", "Y – variable", "Z – erratic"],
                                   y=["A – high value", "B – medium", "C – low value"], text=text,
                                   texttemplate="%{text}", colorscale=[[0, SEQ[0]], [0.5, SEQ[3]], [1, SEQ[6]]],
                                   showscale=False, xgap=3, ygap=3,
                                   hovertemplate="%{y} / %{x}<br>%{text}<extra></extra>"))
        fig.update_layout(hovermode="closest")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_style(fig, 380, "ABC-XYZ matrix – SKU count and share of annual value"),
                        use_container_width=True)
        st.caption("ABC: cumulative share of annual consumption value (80% / 95% cut-offs). XYZ: coefficient of "
                   "variation of weekly demand over 52 weeks (0.5 / 1.0). Seasonal items land in Y/Z even when they "
                   "are well forecast – a known limitation of raw-demand CV.")
    with c2:
        st.markdown("##### Differentiated policies")
        st.dataframe(list_policies()[["segment", "name", "service_level", "review_period_days", "min_cover_days",
                                      "planner_review"]], hide_index=True, use_container_width=True, height=360,
                     column_config={"service_level": st.column_config.NumberColumn("Service", format="percent"),
                                    "review_period_days": st.column_config.NumberColumn("Review (d)"),
                                    "min_cover_days": st.column_config.NumberColumn("Min lot (days)")})
    pick = st.selectbox("Explore a segment", ["AX", "AY", "AZ", "BX", "BY", "BZ", "CX", "CY", "CZ"],
                        help="High-value stable (AX), high-value unpredictable (AZ), low-value stable (CX), "
                             "low-value intermittent (CZ)…")
    from supplyiq.inventory.policies import policy_for
    st.caption(f"**{pick} guidance:** {policy_for(pick).guidance}")
    seg = pol[pol["segment"] == pick]
    st.dataframe(seg[["sku_id", "warehouse_id", "product_name", "category", "service_level", "avg_daily_forecast",
                      "safety_stock", "reorder_point", "eoq", "on_hand", "days_of_cover", "inventory_value"]].round(1)
                 .sort_values("inventory_value", ascending=False), hide_index=True, use_container_width=True,
                 height=300, column_config={"service_level": st.column_config.NumberColumn(format="percent")})

with tab_ss:
    st.dataframe(pol[["sku_id", "warehouse_id", "product_name", "segment", "service_level", "avg_daily_forecast",
                      "sigma_daily", "lead_time_days", "lead_time_std_days", "review_period_days", "safety_stock",
                      "legacy_safety_stock", "reorder_point", "eoq", "order_up_to", "inventory_position"]]
                 .round(1), hide_index=True, use_container_width=True, height=320,
                 column_config={"service_level": st.column_config.NumberColumn(format="percent")})
    download_button(pol.drop(columns=["run_id"]), "Download inventory policy (CSV)", "inventory_policy.csv")

    st.markdown("##### Explain one SKU-warehouse")
    c1, c2 = st.columns([2, 1])
    key = c1.selectbox("SKU-warehouse", (pol["sku_id"] + " @ " + pol["warehouse_id"]).tolist())
    r = pol[(pol["sku_id"] + " @ " + pol["warehouse_id"]) == key].iloc[0]
    sl = c2.slider("Service level", 0.80, 0.995, float(r["service_level"]), 0.005, format="%.3f")
    d, sd, L, sL, R = r["avg_daily_forecast"], r["sigma_daily"], r["lead_time_days"], r["lead_time_std_days"], r["review_period_days"]
    z = z_score(sl)
    demand_term, lt_term = (L + R) * sd ** 2, d ** 2 * sL ** 2
    ss = safety_stock(sl, sd, L, sL, d, R)
    k = st.columns(4)
    k[0].metric("z (safety factor)", f"{z:.2f}")
    k[1].metric("Safety stock", num(ss, 1), f"{ss - r['safety_stock']:+.1f} vs policy", delta_color="off")
    k[2].metric("Reorder point", num(d * (L + R) + ss, 1), help="≈ forecast over lead time + review period + SS "
                "(the pipeline uses the day-by-day forecast, so seasonal SKUs differ slightly)")
    k[3].metric("Uncertainty from lead time", pct(lt_term / (demand_term + lt_term) if demand_term + lt_term else 0, 0))
    st.latex(r"SS = z\sqrt{(L+R)\,\sigma_d^2 + \bar d^{\,2}\sigma_L^2} = " +
             f"{z:.2f}" + r"\sqrt{(" + f"{L:.1f}+{R:.0f})\\cdot{sd:.2f}^2 + {d:.2f}^2\\cdot{sL:.2f}^2" + r"} = " + f"{ss:.1f}")
    c1, c2 = st.columns(2)
    with c1:
        levels = np.linspace(0.80, 0.995, 40)
        ss_curve = [safety_stock(x, sd, L, sL, d, R) * r["unit_cost"] for x in levels]
        fig = go.Figure(go.Scatter(x=levels, y=ss_curve, line=dict(color=SERIES[0], width=2), name="Safety stock value",
                                   hovertemplate="Service %{x:.1%}: €%{y:,.0f}<extra></extra>"))
        fig.add_vline(x=sl, line=dict(color="#999", dash="dash", width=1))
        fig.update_xaxes(title="Cycle service level", tickformat=".0%")
        fig.update_yaxes(title="Safety stock value (EUR)")
        st.plotly_chart(fig_style(fig, 320, "Service level vs safety stock – the curve steepens near 100%"),
                        use_container_width=True)
    with c2:
        hold = r["unit_cost"] * 0.22
        S = 85 * (2.1 if r["lead_time_days"] > 25 else 1)
        D = d * 365
        q_star = eoq(D, S, hold) if D > 0 else 0
        qs = np.linspace(max(q_star * 0.2, 1), max(q_star * 3, 10), 60)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=qs, y=[D / q * S for q in qs], name="Ordering cost", line=dict(color=SERIES[1], width=2)))
        fig.add_trace(go.Scatter(x=qs, y=[q / 2 * hold for q in qs], name="Holding cost", line=dict(color=SERIES[2], width=2)))
        fig.add_trace(go.Scatter(x=qs, y=[total_annual_cost(q, D, S, hold) for q in qs], name="Total",
                                 line=dict(color="#191919", width=2)))
        if q_star:
            fig.add_vline(x=q_star, line=dict(color="#999", dash="dash", width=1))
        fig.update_xaxes(title="Order quantity (units)")
        fig.update_yaxes(title="EUR / year")
        st.plotly_chart(fig_style(fig, 320, f"EOQ = √(2DS/H) = {q_star:,.0f} units"), use_container_width=True)
        st.caption(f"D = {D:,.0f} units/yr (forecast), S = €{S:.0f}/order, H = €{hold:.2f}/unit/yr (22% of cost). "
                   "The policy then applies MOQ, pack size and shelf-life caps.")

with tab_age:
    @st.cache_data(show_spinner="Computing FIFO ageing…")
    def _ageing(run_id):
        return inventory_ageing(ctx.inventory, ctx.purchase_orders, ctx.as_of)

    age = _ageing(ctx.run_id).merge(ctx.products[["sku_id", "category", "unit_cost"]], on="sku_id")
    if wh != "All":
        age = age[age["warehouse_id"] == wh]
    if cat != "All":
        age = age[age["category"] == cat]
    buckets = ["0-30", "31-60", "61-90", "91-180", "181-365", ">365"]
    val = age[buckets].multiply(age["unit_cost"], axis=0).groupby(age["category"]).sum()
    ramp = [SEQ[1], SEQ[2], SEQ[3], SEQ[4], SEQ[5], SEQ[6]]
    fig = go.Figure()
    for b, col in zip(buckets, ramp):
        fig.add_trace(go.Bar(y=val.index, x=val[b], name=f"{b} days", orientation="h",
                             marker=dict(color=col, line=dict(color="white", width=1)),
                             hovertemplate="%{y} · " + b + " d: €%{x:,.0f}<extra></extra>"))
    fig.update_layout(barmode="stack", hovermode="closest")
    fig.update_xaxes(title="Inventory value (EUR)")
    st.plotly_chart(fig_style(fig, 400, "Inventory ageing by category (FIFO from receipts)"), use_container_width=True)
    tot = age[buckets].multiply(age["unit_cost"], axis=0).sum()
    st.caption(f"{tot[['91-180', '181-365', '>365']].sum() / max(tot.sum(), 1):.0%} of stock value is older than 90 days. "
               "FIFO assumption: on-hand stock consists of the most recent receipts.")
    st.markdown("##### Excess inventory")
    ex = pol[pol["excess_units"] > 0].sort_values("excess_value", ascending=False)
    st.dataframe(ex[["sku_id", "warehouse_id", "product_name", "lifecycle_status", "on_hand", "order_up_to",
                     "avg_daily_forecast", "days_of_cover", "excess_units", "excess_value"]].round(1),
                 hide_index=True, use_container_width=True)
    st.caption("Excess = on-hand above max(order-up-to level, 90 days of forecast demand).")

with tab_risk:
    risk = pol.merge(ctx.recommendations[["sku_id", "warehouse_id", "expected_stockout_date", "action"]],
                     on=["sku_id", "warehouse_id"])
    risk = risk.sort_values("stockout_probability", ascending=False)
    bins = pd.cut(risk["stockout_probability"], [-0.01, 0.05, 0.25, 0.5, 1.0],
                  labels=["Low (<5%)", "Moderate (5–25%)", "Elevated (25–50%)", "High (>50%)"])
    cnt = bins.value_counts().reindex(["Low (<5%)", "Moderate (5–25%)", "Elevated (25–50%)", "High (>50%)"])
    colors = [STATUS["good"], STATUS["warning"], STATUS["serious"], STATUS["critical"]]
    fig = go.Figure(go.Bar(x=cnt.index, y=cnt.values, marker=dict(color=colors, cornerradius=4), text=cnt.values,
                           textposition="outside", hovertemplate="%{x}: %{y} locations<extra></extra>"))
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(title="SKU-warehouse locations")
    st.plotly_chart(fig_style(fig, 300, "Stockout probability before replenishment can arrive"), use_container_width=True)
    st.dataframe(risk[["sku_id", "warehouse_id", "product_name", "abc_class", "stockout_probability", "on_hand",
                       "inventory_position", "reorder_point", "days_of_cover", "expected_stockout_date", "action"]].head(200).round(1),
                 hide_index=True, use_container_width=True,
                 column_config={"expected_stockout_date": st.column_config.DateColumn("Expected stockout", format="YYYY-MM-DD"),
                                "stockout_probability": st.column_config.ProgressColumn("Stockout prob.", format="percent",
                                                                                         min_value=0, max_value=1)})
    st.caption("P(stockout) = 1 − Φ((IP − μ_P) / σ_P): μ_P is forecast demand over lead time + review period, σ_P "
               "combines forecast error and lead-time variability.")
