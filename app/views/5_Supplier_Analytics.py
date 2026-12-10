import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import SERIES, STATUS, context, download_button, eur, fig_style, page_header, pct, synthetic_banner
from supplyiq.services import analytics as an

page_header("Supplier Analytics", "Delivery reliability, lead-time behaviour and procurement exposure – the supply "
            "side of the service-level equation.")
synthetic_banner()
ctx = context()
sc = an.supplier_scorecard(ctx)

m = st.columns(5)
w = sc["receipts"].fillna(0)
m[0].metric("Active suppliers", f"{int(sc['is_active'].sum())} / {len(sc)}")
m[1].metric("On-time delivery (12m, ±2 d)", pct((sc["on_time_rate"] * w).sum() / w.sum()))
m[2].metric("Spend, last 12 months", eur(sc["spend_12m"].sum()))
m[3].metric("Open PO value", eur(sc["open_po_value"].sum()), f"{int(sc['overdue_pos'].sum())} POs overdue",
            delta_color="off")
m[4].metric("High-risk suppliers", f"{int((sc['risk_level'] == 'High').sum())}")
if (~sc["is_active"].astype(bool)).any():
    names = ", ".join(sc.loc[~sc["is_active"].astype(bool), "supplier_name"])
    st.warning(f"⚠ On hold: **{names}** – replenishment automatically switches its SKUs to approved alternates.")

st.markdown("##### Supplier performance ranking")
st.dataframe(sc[["performance_rank", "supplier_name", "country", "risk_level", "risk_score", "on_time_rate",
                 "avg_lead_time", "lead_time_std", "lead_time_cv", "avg_delay_when_late", "cancel_rate", "spend_12m",
                 "spend_share", "open_po_value", "overdue_pos", "skus_primary", "single_sourced_skus", "is_active"]]
             .sort_values("performance_rank", ascending=False), hide_index=True, use_container_width=True, height=360,
             column_config={"risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.0f"),
                            "on_time_rate": st.column_config.NumberColumn("On-time", format="percent"),
                            "spend_share": st.column_config.NumberColumn("Spend share", format="percent"),
                            "cancel_rate": st.column_config.NumberColumn("Cancel rate", format="percent"),
                            "spend_12m": st.column_config.NumberColumn("Spend 12m", format="euro"),
                            "open_po_value": st.column_config.NumberColumn("Open POs", format="euro"),
                            "avg_lead_time": st.column_config.NumberColumn("Avg LT (d)", format="%.1f"),
                            "lead_time_std": st.column_config.NumberColumn("LT σ (d)", format="%.1f"),
                            "lead_time_cv": st.column_config.NumberColumn("LT CV", format="%.2f"),
                            "avg_delay_when_late": st.column_config.NumberColumn("Avg delay if late", format="%.1f"),
                            "performance_rank": "Rank (1 = best)"})
with st.expander("How the risk score is built"):
    st.write(pd.DataFrame({"component": list(an.SUPPLIER_RISK_WEIGHTS), "max points": list(an.SUPPLIER_RISK_WEIGHTS.values())}))
    st.caption("Transparent additive score, capped at 100. High ≥ 45, Medium 30–45, Low < 30. Weights are a planning "
               "judgement, not a statistical estimate – adjust them to your category strategy.")
download_button(sc, "Download supplier scorecard (CSV)", "supplier_scorecard.csv")

c1, c2 = st.columns(2)
with c1:
    fig = go.Figure()
    for lvl, col, sym in (("Low", STATUS["good"], "circle"), ("Medium", STATUS["warning"], "diamond"),
                          ("High", STATUS["critical"], "triangle-up")):
        g = sc[sc["risk_level"] == lvl]
        fig.add_trace(go.Scatter(x=g["avg_lead_time"], y=g["on_time_rate"], mode="markers", name=f"{lvl} risk",
                                 marker=dict(size=(g["spend_share"] * 120).clip(8, 45), color=col, opacity=0.85, symbol=sym,
                                             line=dict(color="white", width=2)),
                                 text=g["supplier_name"],
                                 hovertemplate="%{text}<br>Avg LT %{x:.0f} d · on-time %{y:.0%}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Average actual lead time (days)")
    fig.update_yaxes(title="On-time delivery rate", tickformat=".0%")
    st.plotly_chart(fig_style(fig, 400, "Reliability vs lead time (bubble size = spend share)"), use_container_width=True)
with c2:
    po = ctx.purchase_orders.copy()
    po = po[(po["status"] == "Received") & po["actual_arrival"].notna()]
    po["lt"] = (pd.to_datetime(po["actual_arrival"]) - pd.to_datetime(po["order_date"])).dt.days
    po["month"] = pd.to_datetime(po["order_date"]).dt.to_period("M").dt.to_timestamp()
    # Right-censoring: orders placed recently that already arrived are the fast ones, so recent months would
    # look artificially short. Only show order months old enough for (almost) all orders to have arrived.
    po = po[pd.to_datetime(po["order_date"]) <= ctx.as_of - pd.Timedelta(days=90)]
    default = sc.sort_values("risk_score", ascending=False)["supplier_name"].head(3).tolist()
    picks = st.multiselect("Suppliers", sc["supplier_name"].tolist(), default=default, max_selections=3)
    ids = sc.set_index("supplier_name").loc[picks, "supplier_id"].tolist() if picks else []
    fig = go.Figure()
    for i, (name, sid) in enumerate(zip(picks, ids)):
        g = po[po["supplier_id"] == sid].groupby("month")["lt"].mean()
        fig.add_trace(go.Scatter(x=g.index, y=g.values, name=name, line=dict(color=SERIES[i], width=2)))
    fig.update_yaxes(title="Average lead time (days)", rangemode="tozero")
    st.plotly_chart(fig_style(fig, 340, "Monthly average lead time by order month"), use_container_width=True)
    st.caption("Received orders only; the last 90 days of order months are hidden because only fast deliveries have "
               "arrived yet (right-censoring). Tiger Precision Mfg. shows the simulated Q4-2025 port-congestion episode.")

st.markdown("##### Procurement exposure")
c1, c2 = st.columns(2)
with c1:
    sh = sc.sort_values("spend_12m", ascending=True).tail(12)
    fig = go.Figure(go.Bar(x=sh["spend_12m"], y=sh["supplier_name"], orientation="h",
                           marker=dict(color=SERIES[0], cornerradius=4),
                           hovertemplate="%{y}: €%{x:,.0f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Spend, last 12 months (EUR)")
    st.plotly_chart(fig_style(fig, 380, "Top-12 suppliers by spend"), use_container_width=True)
with c2:
    ss = ctx.supplier_products.groupby("sku_id")["supplier_id"].nunique()
    single = int((ss == 1).sum())
    st.metric("Single-sourced SKUs", f"{single} / {len(ss)}", f"{single / len(ss):.0%} of the range", delta_color="off")
    exp = ctx.policy.merge(ctx.suppliers[["supplier_id", "supplier_name", "country"]], on="supplier_id")
    exp["region"] = exp["country"].map(lambda c: "Asia (sea freight)" if c in ("CN", "VN", "IN") else "Europe")
    reg = exp.groupby("region").agg(inventory_value=("inventory_value", "sum"),
                                    at_risk=("stockout_probability", lambda s: (s > 0.5).sum()),
                                    locations=("sku_id", "count"))
    reg["at_risk_share"] = reg["at_risk"] / reg["locations"]
    st.dataframe(reg.reset_index(), hide_index=True, use_container_width=True,
                 column_config={"inventory_value": st.column_config.NumberColumn(format="euro"),
                                "at_risk_share": st.column_config.NumberColumn("Share >50% risk", format="percent")})
    asia, eu = reg.loc["Asia (sea freight)"], reg.loc["Europe"]
    st.caption(f"Asian-sourced locations hold {asia['inventory_value'] / reg['inventory_value'].sum():.0%} of inventory "
               f"value; {asia['at_risk_share']:.0%} are above 50% stockout risk vs {eu['at_risk_share']:.0%} for "
               "European-sourced. Long lead times mean any shortfall takes 6–8 weeks to fix, which is why the policy "
               "adds lead-time-variability protection there.")
