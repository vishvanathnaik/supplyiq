import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ui import SERIES, context, download_button, eur, fig_style, page_header, pct, synthetic_banner
from supplyiq.scenarios.engine import (PRESET_DESCRIPTIONS, compare_scenarios, explain_assumptions, preset_scenarios,
                                       service_level_curve)

page_header("Scenario Planning", "What-if simulation: change demand, lead times, service targets and costs and see "
            "the impact on safety stock, working capital, costs and stockout risk.")
synthetic_banner()
ctx = context()
frame, F = ctx.planning_frame
base = ctx.default_params()

with st.container(border=True):
    st.markdown("##### Custom scenario")
    c = st.columns(5)
    demand = c[0].slider("Demand growth", -50, 100, 0, 5, format="%d%%")
    vol = c[1].slider("Demand volatility", -50, 150, 0, 10, format="%d%%")
    lt = c[2].slider("Supplier lead time", -50, 150, 0, 10, format="%d%%")
    ltv = c[3].slider("Lead-time variability", -50, 300, 0, 10, format="%d%%")
    inv = c[4].slider("Available inventory", -80, 100, 0, 10, format="%d%%")
    c = st.columns(5)
    sl_mode = c[0].radio("Service level", ["Segment targets", "Uniform"], horizontal=True)
    sl = c[1].slider("Uniform target", 0.85, 0.995, 0.95, 0.005, format="%.3f", disabled=sl_mode != "Uniform")
    cost = c[2].slider("Unit purchase cost", -20, 50, 0, 1, format="%d%%")
    hold = c[3].slider("Holding cost rate (% of cost / yr)", 10, 40, int(base.holding_rate * 100), 1, format="%d%%")
    order_cost = c[4].slider("Ordering cost per PO (EUR, EU)", 20, 300, int(base.ordering_cost), 5)
    scope = st.multiselect("Limit scope to categories (empty = whole network)", sorted(frame["category"].unique()))

custom = base.with_(demand_multiplier=1 + demand / 100, demand_volatility_multiplier=1 + vol / 100,
                    lead_time_multiplier=1 + lt / 100, lead_time_std_multiplier=1 + ltv / 100,
                    inventory_multiplier=1 + inv / 100, service_level_override=sl if sl_mode == "Uniform" else None,
                    unit_cost_multiplier=1 + cost / 100, holding_rate=hold / 100, ordering_cost=float(order_cost))
mask = frame["category"].isin(scope).to_numpy() if scope else None
scen = preset_scenarios(base)
scen.pop("Service level 99%")
scen["Custom"] = custom


@st.cache_data(show_spinner="Running scenarios…")
def run(run_id, scen_items, mask_key):
    return compare_scenarios(frame, F, dict(scen_items), mask)


cmp = run(ctx.run_id, tuple(scen.items()), tuple(scope))
st.markdown("##### Side-by-side comparison")
show = pd.DataFrame({
    "Safety stock value": cmp["safety_stock_value"].map(eur),
    "Working capital (avg inventory)": cmp["working_capital"].map(eur),
    "Δ working capital": cmp["working_capital_delta_pct"].map(lambda v: f"{v:+.1%}"),
    "Annual holding cost": cmp["annual_holding_cost"].map(eur),
    "Annual ordering cost": cmp["annual_ordering_cost"].map(eur),
    "Annual procurement cost": cmp["annual_procurement_cost"].map(eur),
    "Locations >50% stockout risk": cmp["skus_at_risk"],
    "Avg stockout probability": cmp["avg_stockout_probability"].map(pct),
    "Expected fill rate": cmp["expected_fill_rate"].map(lambda v: f"{v:.2%}"),
    "Service target (weighted)": cmp["weighted_service_level"].map(pct),
})
st.dataframe(show, use_container_width=True)
download_button(cmp.reset_index(), "Download scenario comparison (CSV)", "scenario_comparison.csv")

names = list(cmp.index)
fig = make_subplots(rows=1, cols=3, subplot_titles=("Working capital", "Annual holding + ordering cost",
                                                    "Locations >50% stockout risk"), horizontal_spacing=0.08)
vals = [cmp["working_capital"], cmp["total_inventory_cost"], cmp["skus_at_risk"]]
for i, v in enumerate(vals, start=1):
    fig.add_trace(go.Bar(x=names, y=v, marker=dict(color=[SERIES[0]] + ["#9dc8f7"] * (len(names) - 2) + [SERIES[1]],
                                                    cornerradius=4), showlegend=False,
                         hovertemplate="%{x}: %{y:,.0f}<extra></extra>"), row=1, col=i)
fig.update_layout(hovermode="closest")
st.plotly_chart(fig_style(fig, 360), use_container_width=True)
st.caption("Baseline in blue, custom scenario in orange. Each panel has its own scale – compare within a panel.")

c1, c2 = st.columns([1, 1])
with c1:
    st.markdown("##### What each scenario assumes")
    for name, p in scen.items():
        desc = PRESET_DESCRIPTIONS.get(name, "Your settings above.")
        st.markdown(f"**{name}** – {desc}  \n<small>{'; '.join(explain_assumptions(p))}</small>", unsafe_allow_html=True)
    st.info("How to read it: safety stock rises with the square root of the protection period for demand uncertainty "
            "but **linearly** with lead-time variability (the d̄·σ_L term) – which is why supplier disruption hurts "
            "more than a moderate demand increase. Stockout risk is measured on *today's* stock before any "
            "replenishment, so it shows how exposed the current position is to the new conditions.")
with c2:
    @st.cache_data(show_spinner=False)
    def curve(run_id, mask_key):
        return service_level_curve(frame, F, base, mask=mask)

    cv = curve(ctx.run_id, tuple(scope))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cv["service_level"], y=cv["safety_stock_value"], name="Safety stock value",
                             mode="lines+markers", line=dict(color=SERIES[0], width=2), marker=dict(size=8)))
    fig.update_xaxes(title="Uniform cycle service level", tickformat=".1%")
    fig.update_yaxes(title="Safety stock value (EUR)")
    st.plotly_chart(fig_style(fig, 330, "Service-level comparison: cost of availability"), use_container_width=True)
    cv2 = cv.assign(safety_stock_value=cv["safety_stock_value"].map(eur), working_capital=cv["working_capital"].map(eur),
                    annual_holding_cost=cv["annual_holding_cost"].map(eur),
                    expected_fill_rate=cv["expected_fill_rate"].map(lambda v: f"{v:.2%}"),
                    service_level=cv["service_level"].map(lambda v: f"{v:.1%}"),
                    stockout_risk_per_cycle=cv["stockout_risk_per_cycle"].map(lambda v: f"{v:.1%}"))
    st.dataframe(cv2, hide_index=True, use_container_width=True)
