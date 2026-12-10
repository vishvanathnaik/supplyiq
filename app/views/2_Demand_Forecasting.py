import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import kpi_card, SERIES, context, download_button, fig_style, num, page_header, pct, synthetic_banner
from supplyiq.data.preparation import build_demand_signal
from supplyiq.forecasting.backtest import backtest_local
from supplyiq.forecasting.characteristics import ADI_CUTOFF, CV2_CUTOFF
from supplyiq.forecasting.models import forecast_series
from supplyiq.services import analytics as an

page_header("Demand Forecasting", "SKU-level forecasts chosen by walk-forward backtesting – compare actuals, the "
            "naive baseline and the selected model with uncertainty bands.")
synthetic_banner()
ctx = context()
prods = ctx.products.merge(ctx.selection, on="sku_id")

tab_sku, tab_port, tab_agg = st.tabs(["SKU forecast", "Portfolio accuracy", "Category & warehouse view"])

with tab_sku:
    f1, f2, f3, f4 = st.columns([1.1, 2.2, 1, 1])
    cat = f1.selectbox("Category", ["All"] + sorted(prods["category"].unique()))
    pool = prods if cat == "All" else prods[prods["category"] == cat]
    pool = pool.sort_values("sku_id")
    label = pool["sku_id"] + " · " + pool["product_name"] + " (" + pool["demand_class"] + ")"
    default_idx = int(np.argmax(pool["sku_id"].values == "SKU-10042")) if "SKU-10042" in pool["sku_id"].values else 0
    choice = f2.selectbox("SKU", label.tolist(), index=default_idx)
    sku = choice.split(" · ")[0]
    whs = ["ALL"] + sorted(ctx.policy.loc[ctx.policy["sku_id"] == sku, "warehouse_id"].unique())
    wh = f3.selectbox("Warehouse", whs, format_func=lambda w: "Network (all)" if w == "ALL" else w)
    horizon = f4.selectbox("Forecast horizon", [7, 14, 30, 60, 90], index=2, format_func=lambda h: f"{h} days")
    s = ctx.selection.set_index("sku_id").loc[sku]

    m = st.columns(6)
    kpi_card(m[0], "Demand class", s["demand_class"].title(), f"ADI {s['adi']:.2f} · CV² {s['cv2']:.2f}")
    kpi_card(m[1], "Selected model", s["selected_model"], f"baseline {s['baseline_model']}")
    kpi_card(m[2], "Backtest WAPE", pct(s["wape_selected"]), f"baseline {pct(s['wape_baseline'])}")
    kpi_card(m[3], "Forecast value added", pct(s["fva_pct"], 0) if pd.notna(s["fva_pct"]) else "–",
             "(WAPE base − WAPE model) / WAPE base")
    kpi_card(m[4], "Bias", pct(s["bias_selected"]), "Σ(F − A)/ΣA · + = over-forecast")
    kpi_card(m[5], "Seasonality", ("Annual + " if s["annual_seasonality"] else "") +
             ("Weekly" if s["weekly_seasonality"] else "None"),
             f"trend {s['trend_slope_pct']:+.0%}/yr" + (" (significant)" if s["has_trend"] else " (n.s.)"))
    st.caption(f"**Why this model:** {s['selection_reason']}")

    hist = ctx.demand_history(sku, None if wh == "ALL" else wh)
    sig = build_demand_signal(hist)
    daily = sig.groupby("date").agg(sold=("units_sold", "sum"), demand=("demand", "sum"),
                                    stockout=("stockout_flag", "max"), promo=("promo_flag", "max"))
    fc = ctx.forecasts[(ctx.forecasts["sku_id"] == sku) & (ctx.forecasts["warehouse_id"] == wh)
                       & (ctx.forecasts["horizon_day"] <= horizon)]
    gran = st.radio("Granularity", ["Daily", "Weekly"], horizontal=True, label_visibility="collapsed")
    window = daily[daily.index > ctx.as_of - pd.Timedelta(days=210)]
    sel_fc = fc[fc["model"] == s["selected_model"]].set_index("date")
    base_fc = fc[fc["model"] == s["baseline_model"]].set_index("date")
    if gran == "Weekly":
        window = window.resample("W").agg({"sold": "sum", "demand": "sum", "stockout": "max", "promo": "max"}).iloc[1:]
        agg = lambda d: d[["forecast", "lower_80", "upper_80", "lower_95", "upper_95"]].resample("W").sum()  # noqa
        sel_fc, base_fc = agg(sel_fc), agg(base_fc)
        st.caption("Weekly bands are summed daily bands (conservative).")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(sel_fc.index) + list(sel_fc.index[::-1]),
                             y=list(sel_fc["upper_95"]) + list(sel_fc["lower_95"][::-1]), fill="toself",
                             fillcolor="rgba(244,114,48,0.10)", line=dict(width=0), name="95% interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=list(sel_fc.index) + list(sel_fc.index[::-1]),
                             y=list(sel_fc["upper_80"]) + list(sel_fc["lower_80"][::-1]), fill="toself",
                             fillcolor="rgba(244,114,48,0.22)", line=dict(width=0), name="80% interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=window.index, y=window["sold"], name="Units sold", line=dict(color=SERIES[0], width=2)))
    imp = window[window["demand"] > window["sold"] + 0.01]
    if len(imp):
        fig.add_trace(go.Scatter(x=imp.index, y=imp["demand"], mode="markers", name="Reconstructed demand (stockout)",
                                 marker=dict(color=SERIES[6], size=8, symbol="diamond", line=dict(color="white", width=1))))
    fig.add_trace(go.Scatter(x=base_fc.index, y=base_fc["forecast"], name=f"Baseline ({s['baseline_model']})",
                             line=dict(color="#9c9c9c", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=sel_fc.index, y=sel_fc["forecast"], name=f"Selected ({s['selected_model']})",
                             line=dict(color=SERIES[1], width=2)))
    fig.add_vline(x=ctx.as_of, line=dict(color="#bbb", width=1, dash="dash"))
    fig.update_yaxes(title="Units", rangemode="tozero")
    st.plotly_chart(fig_style(fig, 420, f"{sku} – actuals and {horizon}-day forecast "
                                        f"({'network' if wh == 'ALL' else wh})"), use_container_width=True)
    t1, t2, t3 = st.columns(3)
    t1.metric(f"Forecast next {horizon} days", num(sel_fc["forecast"].sum()) + " units")
    t2.metric("80% range", f"{num(sel_fc['lower_80'].sum())} – {num(sel_fc['upper_80'].sum())}")
    t3.metric(f"Baseline next {horizon} days", num(base_fc["forecast"].sum()) + " units")

    st.markdown("##### Model comparison (rolling-origin backtest, 3 folds × 28 days)")
    bt = ctx.backtest[ctx.backtest["sku_id"] == sku]
    g = bt.groupby("model").agg(folds=("fold", "nunique"), n=("n_obs", "sum"), a=("actual_sum", "sum"),
                                ae=("abs_error_sum", "sum"), se=("sq_error_sum", "sum"), e=("error_sum", "sum"),
                                mape=("mape", "mean")).reset_index()
    g["MAE"], g["RMSE"] = g["ae"] / g["n"], np.sqrt(g["se"] / g["n"])
    g["WAPE"] = g["ae"] / g["a"].replace(0, np.nan)
    g["Bias"] = g["e"] / g["a"].replace(0, np.nan)
    g["Accuracy"] = (1 - g["WAPE"]).clip(lower=0)
    g["Role"] = np.where(g["model"] == s["selected_model"], "✅ selected",
                         np.where(g["model"] == s["baseline_model"], "baseline", ""))
    g = g.sort_values("WAPE")
    st.dataframe(g[["model", "Role", "MAE", "RMSE", "WAPE", "mape", "Bias", "Accuracy", "folds"]].rename(
        columns={"mape": "MAPE"}), hide_index=True, use_container_width=True,
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["MAE", "RMSE"]} |
                      {c: st.column_config.NumberColumn(format="percent") for c in ["WAPE", "MAPE", "Bias", "Accuracy"]})
    st.caption("MAPE is shown only when ≥80% of test days have non-zero demand – otherwise it is mathematically "
               "unstable. WAPE is the selection metric; |bias| > 30% disqualifies a model.")

    with st.expander("Replay the last backtest fold (local models, recomputed live)"):
        y = daily["demand"].astype(float)
        y = y.reindex(pd.date_range(y.index.min(), y.index.max()), fill_value=0)
        cands = [c for c in s["candidate_models"].split(",") if c != "RandomForest"]
        if st.button("Run replay"):
            last_fold_start = y.index[-28]
            train = y[y.index < last_fold_start]
            fig = go.Figure(go.Scatter(x=y.index[-28:], y=y.values[-28:], name="Actual", line=dict(color="#191919", width=2)))
            for i, mname in enumerate(cands[:7]):
                f = forecast_series(train, mname, 28, bool(s["annual_seasonality"]) and len(train) >= 540)
                fig.add_trace(go.Scatter(x=y.index[-28:], y=f, name=mname, line=dict(width=2, color=SERIES[i % 8])))
            st.plotly_chart(fig_style(fig, 360, "Last fold: training data ends the day before the first test day"),
                            use_container_width=True)
            st.caption("Random Forest is a global model trained across all SKUs; its fold results come from the "
                       "pipeline run and are in the table above.")

with tab_port:
    acc = an.forecast_accuracy_summary(ctx)
    m = st.columns(4)
    m[0].metric("Accuracy (1 − WAPE), selected", pct(acc["accuracy_selected"]))
    m[1].metric("Accuracy, naive baseline", pct(acc["accuracy_baseline"]))
    m[2].metric("Forecast value added", pct(acc["fva"], 0))
    m[3].metric("Bias, selected", pct(acc["bias_selected"]))
    st.caption("Volume-weighted, pooled across all SKUs and folds (Σ|error| / Σ actual) at daily granularity. "
               "Daily accuracy is naturally lower than weekly or monthly accuracy.")
    c1, c2 = st.columns(2)
    lb = an.model_leaderboard(ctx)
    with c1:
        fig = go.Figure(go.Bar(x=lb["wape"], y=lb["model"], orientation="h", marker=dict(color=SERIES[0], cornerradius=4),
                               text=[f"{w:.0%} · chosen {n}×" for w, n in zip(lb["wape"], lb["times_selected"])],
                               textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: WAPE %{x:.1%}<extra></extra>"))
        fig.update_layout(hovermode="closest")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Pooled WAPE on the SKUs where the model was a candidate", tickformat=".0%")
        st.plotly_chart(fig_style(fig, 380, "Model leaderboard"), use_container_width=True)
        st.caption("Leaderboard WAPE is not like-for-like: Croston/TSB only run on intermittent SKUs, which are "
                   "inherently harder to forecast.")
    with c2:
        by = an.accuracy_by(ctx, "demand_class")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=by["demand_class"], y=by["wape_baseline"], name="Baseline", marker=dict(color="#b8b8b8", cornerradius=4)))
        fig.add_trace(go.Bar(x=by["demand_class"], y=by["wape_selected"], name="Selected model", marker=dict(color=SERIES[0], cornerradius=4)))
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
        fig.update_yaxes(title="WAPE", tickformat=".0%")
        st.plotly_chart(fig_style(fig, 380, "WAPE by demand class – baseline vs selected"), use_container_width=True)
    c3, c4 = st.columns(2)
    with c3:
        sel = ctx.selection.copy()
        sel["adi_c"] = sel["adi"].clip(upper=8)
        fig = go.Figure()
        symbols = {"smooth": "circle", "erratic": "diamond", "intermittent": "square", "lumpy": "x", "new": "triangle-up"}
        for i, (cls, g2) in enumerate(sel.groupby("demand_class")):
            fig.add_trace(go.Scatter(x=g2["adi_c"], y=g2["cv2"].clip(upper=3), mode="markers", name=cls,
                                     marker=dict(size=8, symbol=symbols.get(cls, "circle"), color=SERIES[i % 8],
                                                 opacity=0.8, line=dict(color="white", width=1)),
                                     text=g2["sku_id"], hovertemplate="%{text}<br>ADI %{x:.2f} · CV² %{y:.2f}<extra></extra>"))
        fig.add_vline(x=ADI_CUTOFF, line=dict(color="#999", dash="dash", width=1))
        fig.add_hline(y=CV2_CUTOFF, line=dict(color="#999", dash="dash", width=1))
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title="ADI – average inter-demand interval (days, capped at 8)")
        fig.update_yaxes(title="CV² of non-zero demand (capped at 3)")
        st.plotly_chart(fig_style(fig, 400, "Demand classification (Syntetos–Boylan)"), use_container_width=True)
    with c4:
        cat_acc = an.accuracy_by(ctx, "category").sort_values("wape_selected")
        st.markdown("##### Accuracy by category")
        st.dataframe(cat_acc, hide_index=True, use_container_width=True, height=380,
                     column_config={c: st.column_config.NumberColumn(format="percent")
                                    for c in ["wape_selected", "wape_baseline", "bias_selected", "fva"]})
    download_button(ctx.selection.drop(columns=["run_id"]), "Download model selection (CSV)", "model_selection.csv")

with tab_agg:
    cats = sorted(ctx.products["category"].unique())
    pick = st.selectbox("Category (bottom-up aggregation of SKU forecasts)", cats)
    cd = ctx.category_daily[ctx.category_daily["category"] == pick].set_index("date")["demand"]
    cd = cd[cd.index > ctx.as_of - pd.Timedelta(days=730)].resample("W").sum().iloc[1:]
    skus = ctx.products.loc[ctx.products["category"] == pick, "sku_id"]
    fc = ctx.forecasts[(ctx.forecasts["warehouse_id"] == "ALL") & ctx.forecasts["sku_id"].isin(skus)].merge(
        ctx.selection[["sku_id", "selected_model"]], left_on=["sku_id", "model"], right_on=["sku_id", "selected_model"])
    fw = fc.groupby("date")["forecast"].sum()
    fw.index = pd.to_datetime(fw.index)
    fw = fw.resample("W").sum().iloc[1:-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cd.index, y=cd.values, name="Actual demand", line=dict(color=SERIES[0], width=2)))
    fig.add_trace(go.Scatter(x=fw.index, y=fw.values, name="Forecast (sum of SKUs)", line=dict(color=SERIES[1], width=2)))
    fig.update_yaxes(title="Units / week", rangemode="tozero")
    st.plotly_chart(fig_style(fig, 380, f"{pick} – weekly demand, 2 years history + 13-week forecast"),
                    use_container_width=True)

    st.markdown("##### Warehouse level: top-down split vs direct warehouse forecast")
    st.caption("SupplyIQ forecasts each SKU at network level (more signal, less noise) and splits it to warehouses by "
               "their 90-day demand share. Here you can compare that with fitting the same model directly on one "
               "warehouse's history.")
    w1, w2 = st.columns([2, 1])
    sku2 = w1.selectbox("SKU", sorted(ctx.policy["sku_id"].unique()), key="wh_sku")
    wh2 = w2.selectbox("Warehouse", sorted(ctx.policy.loc[ctx.policy["sku_id"] == sku2, "warehouse_id"].unique()))
    s2 = ctx.selection.set_index("sku_id").loc[sku2]
    h2 = build_demand_signal(ctx.demand_history(sku2, wh2)).set_index("date")["demand"]
    h2 = h2.reindex(pd.date_range(h2.index.min(), h2.index.max()), fill_value=0)
    model2 = s2["selected_model"] if s2["selected_model"] != "RandomForest" else "HoltWinters"
    direct = forecast_series(h2, model2, 28, bool(s2["annual_seasonality"]) and len(h2) >= 540)
    td = ctx.forecasts[(ctx.forecasts["sku_id"] == sku2) & (ctx.forecasts["warehouse_id"] == wh2)
                       & (ctx.forecasts["model"] == s2["selected_model"]) & (ctx.forecasts["horizon_day"] <= 28)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Last 28 days demand", num(h2.iloc[-28:].sum()))
    c2.metric(f"Top-down forecast ({s2['selected_model']})", num(td["forecast"].sum()))
    c3.metric(f"Direct warehouse forecast ({model2})", num(direct.sum()))
