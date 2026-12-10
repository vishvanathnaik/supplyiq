import io
import zipfile

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import SERIES, STATUS, context, download_button, fig_style, page_header, synthetic_banner
from supplyiq.config import get_settings
from supplyiq.data.validation import SCHEMAS, missing_value_profile, validate_table
from supplyiq.db.database import backend_name, read_table
from supplyiq.services import analytics as an

page_header("Data Management", "Upload and validate CSV files, inspect data quality, download analytical results "
            "and reset the demonstration dataset.")
synthetic_banner()
ctx = context()

tab_q, tab_up, tab_dl, tab_reset = st.tabs(["Data quality", "Upload & validate", "Download results", "Reset demo data"])

with tab_q:
    dq = ctx.dq_issues
    m = st.columns(4)
    m[0].metric("Database backend", backend_name())
    m[1].metric("Errors (fixed or rejected)", int((dq["severity"] == "ERROR").sum()))
    m[2].metric("Warnings", int((dq["severity"] == "WARNING").sum()))
    m[3].metric("Info", int((dq["severity"] == "INFO").sum()))
    sev_icon = {"ERROR": "⛔ ERROR", "WARNING": "▲ WARNING", "INFO": "ℹ INFO"}
    st.dataframe(dq.assign(severity=dq["severity"].map(sev_icon))[["table_name", "check_name", "severity", "record_key",
                                                                    "details", "action_taken"]],
                 hide_index=True, use_container_width=True, height=360)
    st.caption("The raw synthetic files deliberately contain duplicates, missing values, negative quantities, an "
               "orphan SKU, impossible PO dates and below-cost prices so the validation layer is exercised on every run.")
    st.markdown("##### Table profile")
    t = st.selectbox("Table", ["products", "suppliers", "warehouses", "supplier_products", "inventory", "purchase_orders"])
    df = read_table(t)
    st.caption(f"{len(df):,} rows × {df.shape[1]} columns")
    st.dataframe(missing_value_profile(df), hide_index=True, use_container_width=True)

with tab_up:
    st.markdown("Upload a CSV for one of the operational tables. It is validated against the same contract as the "
                "pipeline (required columns, types, duplicates, negatives, business rules and referential integrity "
                "against the loaded master data). **Validation does not modify the database.**")
    table = st.selectbox("Target table", list(SCHEMAS))
    st.caption("Required columns: " + ", ".join(f"`{c}`" for c in SCHEMAS[table]["required"]))
    tmpl = read_table(table).head(5)
    download_button(tmpl.drop(columns=[c for c in tmpl.columns if c in ("id", "synthetic_pattern")]),
                    "Download a template (first 5 rows)", f"{table}_template.csv", key="tmpl")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        if up.size > 50 * 1024 * 1024:
            st.error("File too large (max 50 MB).")
        else:
            try:
                raw = pd.read_csv(up)
            except Exception as e:
                st.error(f"Could not parse CSV: {e}")
                st.stop()
            ref = {"products": ctx.products, "suppliers": ctx.suppliers, "warehouses": ctx.warehouses}
            clean, rep = validate_table(table, raw, reference=ref)
            c = st.columns(4)
            c[0].metric("Rows in", f"{rep.rows_in:,}")
            c[1].metric("Rows accepted", f"{rep.rows_out:,}")
            c[2].metric("Errors", rep.n_errors)
            c[3].metric("Warnings", rep.n_warnings)
            if rep.fatal:
                st.error("File rejected – see issues below.")
            elif rep.n_errors:
                st.warning("File accepted after corrections – review the issues.")
            else:
                st.success("File passed validation.")
            st.dataframe(rep.to_frame(), hide_index=True, use_container_width=True)
            if not rep.fatal:
                st.dataframe(clean.head(50), use_container_width=True)
                download_button(clean, "Download cleaned file", f"{table}_validated.csv", key="clean")

with tab_dl:
    st.markdown("Download the analytical outputs of the latest planning run.")
    outputs = {
        "replenishment_recommendations": ctx.recommendations.drop(columns=["run_id"]),
        "inventory_policy": ctx.policy.drop(columns=["run_id"]),
        "model_selection": ctx.selection.drop(columns=["run_id"]),
        "backtest_results": ctx.backtest.drop(columns=["run_id", "id"]),
        "supplier_scorecard": an.supplier_scorecard(ctx),
        "forecasts_network": ctx.forecasts[ctx.forecasts["warehouse_id"] == "ALL"].drop(columns=["run_id", "id"]),
        "data_quality_issues": ctx.dq_issues.drop(columns=["run_id", "id"]),
    }
    cols = st.columns(3)
    for i, (name, df) in enumerate(outputs.items()):
        with cols[i % 3]:
            download_button(df, f"⬇ {name}.csv ({len(df):,} rows)", f"{name}.csv", key=f"dl_{name}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in outputs.items():
            z.writestr(f"{name}.csv", df.to_csv(index=False))
    st.download_button("⬇ Download everything (ZIP)", buf.getvalue(), "supplyiq_results.zip", "application/zip")

with tab_reset:
    s = get_settings()
    st.markdown(f"Regenerates the synthetic dataset (seed **{s.random_seed}**, **{s.n_skus} SKUs**, "
                f"{s.history_start} → {s.history_end}), re-runs validation, forecasting with backtesting, "
                "classification, optimisation and replenishment. The same seed always reproduces the same data.")
    fast = st.checkbox("Fast mode (skip SARIMA and Random Forest – about 1 minute instead of ~4)", value=True)
    if st.button("Reset demonstration data", type="primary"):
        from supplyiq.services.pipeline import run_full_pipeline

        with st.spinner("Running the full planning pipeline…"):
            run_id = run_full_pipeline(regenerate=True, fast=fast)
        an.clear_cache()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success(f"Pipeline run {run_id} completed. Reloading…")
        st.rerun()
