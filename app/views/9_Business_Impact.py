import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import SERIES, context, eur, fig_style, page_header, pct, synthetic_banner
from supplyiq.impact.roi import ROIAssumptions, compute_roi
from supplyiq.inventory.planner import compute_policy

page_header("Business Impact & ROI", "Transparent, assumption-driven estimate of what the SupplyIQ policy changes – "
            "every line shows its calculation, its type and its caveats.")
synthetic_banner()
st.warning("**Modelled, not measured.** These figures compare two calculations on synthetic data: the simulated "
           "company's legacy planning rule vs. the SupplyIQ policy. They show *how* the value case is built; they are "
           "not evidence of savings at any real business.")
ctx = context()
frame, F = ctx.planning_frame

with st.expander("Assumptions (edit to test sensitivity)", expanded=False):
    c = st.columns(4)
    a = ROIAssumptions(
        holding_rate=c[0].slider("Holding cost rate", 0.10, 0.40, 0.22, 0.01),
        planner_hourly_cost=c[1].number_input("Planner cost (EUR/h)", 20.0, 200.0, 55.0, 5.0),
        minutes_per_sku_review_legacy=c[2].number_input("Legacy review min / location / week", 1.0, 20.0, 6.0, 0.5),
        exception_share_supplyiq=c[3].slider("Share needing manual review with SupplyIQ", 0.05, 1.0, 0.25, 0.05),
        implementation_cost=c[0].number_input("Implementation cost (one-off, EUR)", 0.0, 2e6, 150_000.0, 10_000.0),
        annual_running_cost=c[1].number_input("Running cost (EUR/yr)", 0.0, 1e6, 40_000.0, 5_000.0),
        realisation_factor=c[2].slider("Benefit realisation factor", 0.1, 1.0, 0.6, 0.05,
                                       help="Share of modelled benefit expected to materialise in practice"),
    )

pol = compute_policy(frame, F, ctx.default_params().with_(holding_rate=a.holding_rate))
r = compute_roi(pol, ctx.selection, ctx.backtest, ctx.measured_lost_margin, a)

m = st.columns(5)
m[0].metric("Net annual benefit (realised)", eur(r["net_annual_benefit"]))
m[1].metric("Additional holding cost", eur(r["additional_annual_cost"]))
m[2].metric("Working-capital change", eur(r["working_capital_change"]),
            help="Positive = SupplyIQ recommends holding MORE stock than today")
m[3].metric("Payback", f"{r['payback_months']:.1f} months" if r["payback_months"] else "n/a")
m[4].metric("3-year ROI", pct(r["roi_3yr"], 0) if r["roi_3yr"] is not None else "n/a")

lines = r["lines"].copy()


def fmt(v, unit):
    if v is None or pd.isna(v):
        return "–"
    return pct(v) if unit == "%" else (f"{v:,.0f} h" if unit.startswith("hours") else eur(v))


lines["Baseline (legacy)"] = [fmt(v, u) for v, u in zip(lines["baseline"], lines["unit"])]
lines["SupplyIQ"] = [fmt(v, u) for v, u in zip(lines["proposed"], lines["unit"])]
lines["Annual value"] = lines["annual_value_eur"].map(lambda v: "–" if pd.isna(v) else eur(v))
st.dataframe(lines[["benefit", "type", "Baseline (legacy)", "SupplyIQ", "Annual value", "explanation"]],
             hide_index=True, use_container_width=True,
             column_config={"explanation": st.column_config.TextColumn(width="large")})

SHORT = {"Working capital in inventory (policy change)": "Extra<br>holding cost",
         "Stockout exposure (lost gross margin)": "Fewer<br>stockouts", "Manual planning effort": "Planner<br>time"}
c1, c2 = st.columns(2)
with c1:
    val = lines.dropna(subset=["annual_value_eur"])
    fig = go.Figure(go.Waterfall(
        x=[SHORT.get(b, b) for b in val["benefit"]] + ["Realisation<br>haircut", "Running<br>cost", "Net"],
        y=list(val["annual_value_eur"]) + [-(r["gross_annual_benefit"] * (1 - a.realisation_factor)),
                                           -a.annual_running_cost, 0],
        measure=["relative"] * (len(val) + 2) + ["total"],
        increasing=dict(marker=dict(color=SERIES[2])), decreasing=dict(marker=dict(color=SERIES[7])),
        totals=dict(marker=dict(color=SERIES[0])), connector=dict(line=dict(color="#ccc", width=1)),
        hovertemplate="%{x}: €%{y:,.0f}<extra></extra>"))
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(title="EUR / year")
    st.plotly_chart(fig_style(fig, 420, "Annual value bridge"), use_container_width=True)
with c2:
    seg = pol.assign(legacy=pol["legacy_safety_stock"] * pol["unit_cost"]).groupby("segment")[
        ["legacy", "safety_stock_value"]].sum()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=seg.index, y=seg["legacy"], name="Legacy rule", marker=dict(color="#b8b8b8", cornerradius=4)))
    fig.add_trace(go.Bar(x=seg.index, y=seg["safety_stock_value"], name="SupplyIQ", marker=dict(color=SERIES[0], cornerradius=4)))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(title="Safety stock value (EUR)")
    st.plotly_chart(fig_style(fig, 420, "Safety stock by ABC-XYZ segment – legacy vs SupplyIQ"), use_container_width=True)

if r["roi_3yr"] is not None and r["roi_3yr"] > 3:
    st.info("**Why is the ROI so high?** The synthetic company was deliberately built with a weak legacy rule (flat "
            "days-of-cover safety stock that ignores lead-time variability), so there is a lot of avoidable stockout "
            "margin to recover. In a business that already plans well, the same calculation would give a much smaller "
            "number – lower the realisation factor or raise the implementation cost above to stress-test it.")
st.markdown("##### Reading the result honestly")
st.markdown(f"""
- **SupplyIQ does not simply cut inventory here.** The legacy rule ignored lead-time variability, so for long-lead-time
  overseas suppliers it under-protected and the simulated history shows the result: margin on unfilled recorded demand
  of {eur(ctx.measured_lost_margin)} in the last 12 months. The same expected-shortage model applied to the legacy
  policy gives a similar figure, which is why it is used (like-for-like) for both sides. The recommended policy invests
  {eur(r['working_capital_change'])} more working capital to buy that service back.
- **Better forecasting reduces the cost of that protection** – the memo line shows the safety stock that would be
  needed for the same service with the naive forecast error.
- **Planner time** is an assumption-based capacity gain, not necessarily a cash saving.
- Before any real business case: measure the baseline on real data, pilot on one category, and compare against a
  control group.
""")
