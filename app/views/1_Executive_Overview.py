import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import (GRID, INK2, SERIES, URGENCY_COLOR, URGENCY_ICON, context, eur, fig_style, kpi_card, num, page_header,
                pct, synthetic_banner)
from supplyiq.ai.tools import get_attention_list
from supplyiq.services import analytics as an

page_header("Executive Overview", "Network health at a glance – inventory, service risk, forecast quality and "
            "the decisions due this week.")
synthetic_banner()
ctx = context()
k = an.executive_kpis(ctx)

c = st.columns(6)
kpi_card(c[0], "SKUs / locations", f"{k['total_skus']:,}", f"{k['sku_locations']:,} SKU-warehouse locations")
kpi_card(c[1], "Inventory value", eur(k["inventory_value"]),
         f"Turnover {k['inventory_turnover']:.1f}× · {k['days_inventory']:.0f} days on hand")
kpi_card(c[2], "Stockout risk", f"{k['stockout_risk_count']:,}",
         f"locations >50% risk · {k['stockouts_next_14d']} projected out ≤14 d")
kpi_card(c[3], "Forecast accuracy", pct(k["forecast_accuracy"]),
         f"vs {pct(k['baseline_accuracy'])} baseline · FVA {pct(k['fva'], 0)}")
kpi_card(c[4], "Orders due now", f"{k['orders_due']:,}", f"{eur(k['orders_value'])} · {k['expedite_count']} to expedite")
kpi_card(c[5], "High-risk suppliers", f"{k['high_risk_suppliers']}",
         ", ".join(k["high_risk_supplier_names"][:2]) + ("…" if k["high_risk_suppliers"] > 2 else ""))

st.write("")
left, right = st.columns([1.6, 1])

with left:
    # Network demand: last 52 weeks actual + 13-week forecast (selected models, network level)
    cd = ctx.category_daily
    hist = cd.groupby("date")["demand"].sum()
    hist = hist[hist.index > ctx.as_of - pd.Timedelta(days=364)].resample("W").sum().iloc[1:-1]
    fc = ctx.forecasts[(ctx.forecasts["warehouse_id"] == "ALL")].merge(
        ctx.selection[["sku_id", "selected_model"]], left_on=["sku_id", "model"], right_on=["sku_id", "selected_model"])
    fcw = fc.groupby("date")[["forecast", "lower_80", "upper_80"]].sum()
    fcw.index = pd.to_datetime(fcw.index)
    fcw = fcw.resample("W").sum().iloc[1:-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(fcw.index) + list(fcw.index[::-1]),
                             y=list(fcw["upper_80"]) + list(fcw["lower_80"][::-1]), fill="toself",
                             fillcolor="rgba(244,114,48,0.15)", line=dict(width=0), name="80% interval (sum of SKU bands)",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Actual demand", line=dict(color=SERIES[0], width=2)))
    fig.add_trace(go.Scatter(x=fcw.index, y=fcw["forecast"], name="Forecast", line=dict(color=SERIES[1], width=2)))
    fig.update_yaxes(title="Units / week")
    st.plotly_chart(fig_style(fig, 340, "Network demand – last 52 weeks and 13-week forecast"), use_container_width=True)
    st.caption("Interval is the sum of SKU-level 80% bands – conservative, because SKU errors partly offset.")

with right:
    rec = ctx.recommendations
    order = ["Critical", "High", "Medium", "Low"]
    cnt = rec["urgency"].value_counts().reindex(order, fill_value=0)
    val = rec.groupby("urgency")["estimated_cost"].sum().reindex(order, fill_value=0)
    fig = go.Figure(go.Bar(x=cnt.values, y=[f"{URGENCY_ICON[u]} {u}" for u in order], orientation="h",
                           marker=dict(color=[URGENCY_COLOR[u] for u in order], cornerradius=4),
                           text=[f"{n:,} · {eur(v)}" for n, v in zip(cnt.values, val.values)],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x} locations<extra></extra>"))
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="SKU-warehouse locations")
    st.plotly_chart(fig_style(fig, 340, "Replenishment urgency"), use_container_width=True)

left, right = st.columns([1, 1.6])
with left:
    inv = ctx.policy.groupby("category")["inventory_value"].sum().sort_values()
    fig = go.Figure(go.Bar(x=inv.values, y=inv.index, orientation="h", marker=dict(color=SERIES[0], cornerradius=4),
                           hovertemplate="%{y}: €%{x:,.0f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Inventory value (EUR)")
    st.plotly_chart(fig_style(fig, 380, "Inventory value by category"), use_container_width=True)
with right:
    st.markdown("##### Needs planner attention")
    att = pd.DataFrame(get_attention_list(ctx, limit=12)["items"])
    st.dataframe(att[["sku_id", "warehouse_id", "product_name", "urgency", "abc_class", "stockout_probability",
                      "expected_stockout_date", "recommended_qty", "why"]],
                 column_config={"stockout_probability": st.column_config.ProgressColumn("Stockout prob.", format="percent",
                                                                                         min_value=0, max_value=1),
                                "recommended_qty": st.column_config.NumberColumn("Rec. qty", format="%d")},
                 hide_index=True, use_container_width=True, height=380)

st.markdown("##### Key findings")
pol = ctx.policy
below = (pol["inventory_position"] <= pol["reorder_point"])
overseas_share = pol.merge(ctx.suppliers[["supplier_id", "country"]], on="supplier_id")["country"].isin(["CN", "VN", "IN"])
ss_delta = k["safety_stock_value"] - k["legacy_safety_stock_value"]
f1, f2, f3 = st.columns(3)
f1.info(f"**{below.mean():.0%} of locations sit at or below the new reorder point.** The legacy rule set safety stock "
        f"as flat days of cover and ignored lead-time variability and review periods. "
        f"{below[overseas_share.values].mean():.0%} of overseas-sourced locations are below ROP vs "
        f"{below[~overseas_share.values].mean():.0%} of EU-sourced.")
f2.info(f"**Recommended safety stock is {eur(k['safety_stock_value'])} vs {eur(k['legacy_safety_stock_value'])} "
        f"today ({ss_delta / k['legacy_safety_stock_value']:+.0%}).** The increase is concentrated on long, "
        f"variable lead-time suppliers; see Business Impact for the cost/service trade-off.")
f3.info(f"**Validated forecasts cut volume-weighted WAPE from {pct(1 - k['baseline_accuracy'])} to "
        f"{pct(1 - k['forecast_accuracy'])}** in walk-forward backtests (FVA {pct(k['fva'], 0)}). "
        f"Bias {pct(k['forecast_bias'])} – close to neutral.")
