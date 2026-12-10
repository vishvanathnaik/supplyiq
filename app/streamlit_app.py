"""SupplyIQ – Streamlit entry point. Run: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SupplyIQ", page_icon="📦", layout="wide", initial_sidebar_state="expanded")

PAGES = {
    "Planning": [
        st.Page("views/1_Executive_Overview.py", title="Executive Overview", icon=":material/dashboard:", default=True),
        st.Page("views/2_Demand_Forecasting.py", title="Demand Forecasting", icon=":material/insights:"),
        st.Page("views/3_Inventory_Intelligence.py", title="Inventory Intelligence", icon=":material/inventory_2:"),
        st.Page("views/4_Replenishment_Planning.py", title="Replenishment Planning", icon=":material/local_shipping:"),
        st.Page("views/5_Supplier_Analytics.py", title="Supplier Analytics", icon=":material/factory:"),
        st.Page("views/6_Scenario_Planning.py", title="Scenario Planning", icon=":material/tune:"),
    ],
    "Intelligence": [
        st.Page("views/7_AI_Planning_Assistant.py", title="AI Planning Assistant", icon=":material/smart_toy:"),
        st.Page("views/9_Business_Impact.py", title="Business Impact & ROI", icon=":material/trending_up:"),
    ],
    "Administration": [
        st.Page("views/8_Data_Management.py", title="Data Management", icon=":material/database:"),
        st.Page("views/10_AI_Configuration.py", title="AI Configuration", icon=":material/settings:"),
    ],
}

with st.sidebar:
    st.markdown("### 📦 SupplyIQ")
    st.caption("Demand forecasting & inventory optimisation")

nav = st.navigation(PAGES)

with st.sidebar:
    from supplyiq.services.analytics import latest_run

    run = latest_run()
    if run:
        st.caption(f"Data as of **{run['as_of_date']}**  \nRun `{run['run_id']}`")
    st.caption("Synthetic demonstration data")

nav.run()
