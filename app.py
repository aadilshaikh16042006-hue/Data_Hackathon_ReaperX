"""Finance Copilot — Streamlit webpage (the "webpage" deliverable).

Run:  python -m streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from data_processing import (
    load_dataset, monthly_totals, detect_anomalies,
    forecast_month, realistic_budgets, savings_target, category_monthly_stats,
)
from copilot import CopilotAgent
from ml_model import train, load_model, load_metrics, METRICS_PATH, MODEL_PATH

st.set_page_config(page_title="Finance Copilot · ReaperX Code602", layout="wide")

# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_dataset()

@st.cache_data(show_spinner=False)
def get_agent() -> CopilotAgent:
    return CopilotAgent(get_dataset())

def ensure_model():
    """Train automatically on first run so the ML pairing is never 'missing'."""
    if not METRICS_PATH.exists() or not MODEL_PATH.exists():
        with st.spinner("Training categorizer (one-off job…)"):
            model, metrics = train()
        st.success("Model trained — accuracy "
                   f"{metrics['accuracy']:.1%}")
        return metrics
    return load_metrics()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("ReaperX · Code602")
    st.caption("Fintech — Financial inclusion & digital commerce")
    df = get_dataset()
    st.metric("Transactions", f"{len(df):,}")
    st.metric("History span", f"{df['month'].min()} → {df['month'].max()}")
    st.metric("Total spend", f"${df['amount'].sum():,.0f}")
    st.divider()
    if st.button("Retrain model", use_container_width=True):
        with st.spinner("Retraining…"):
            model, metrics = train()
        st.cache_data.clear()
        st.success(f"Retrained — accuracy {metrics['accuracy']:.1%}")
    st.caption("Models: RandomForest(80) on day/hour/month/amount")

# ---------------------------------------------------------------- header
st.title("Hyper-Personalized Savings & Expense Copilot")
st.caption("Trained-ML spending categories · recurring-leak detection · end-of-month cash-flow forecast · "
           "personalized budgets & savings targets")

metrics = ensure_model()
agent = get_agent()
fcast = agent.forecast

# ---------------------------------------------------------------- KPIs
c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("Avg monthly spend", f"${agent.savings['avg_monthly_spend']:,.2f}")
with c2:
    st.metric("Projected end-of-month", f"${fc['projected_month_end']:,.2f}" if fc else "—")
with c3:
    st.metric("Actual so far", f"${fc['actual_so_far']:,.2f}" if fc else "—")
with c4:
    st.metric("Savings target/mo", f"${agent.savings['target_20pct']:,.2f}")

st.divider()

tab_overview, tab_ml, tab_anomalies, tab_forecast, tab_copilot = st.tabs(
    ["Overview", "ML Categorizer", "Recurring Leaks", "Cash-Flow Forecast", "Copilot Agent"]
)

# ---------------------------------------------------------------- overview
with tab_overview:
    st.subheader("Monthly spend")
    monthly = monthly_totals(df)
    st.bar_chart(monthly["total_spend"], height=300)
    st.subheader("Top categories (6-month avg)")
    st.dataframe(category_monthly_stats(df).head(10), use_container_width=True)

# ---------------------------------------------------------------- ML
with tab_ml:
    st.subheader("Trained categorizer")
    if metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        m2.metric("Train", f"{metrics['n_train']:,}")
        m3.metric("Test", f"{metrics['n_test']:,}")
        st.caption("Weak categories (lowest F1): " + ", ".join(metrics.get("weak_categories", [])))
    st.divider()
    st.subheader("Classify a transaction")
    with st.form("classify"):
        col1, col2 = st.columns(2)
        day_of_week = col1.selectbox("Day of week", range(7), format_func=lambda i: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][i])
        hour = col1.number_input("Hour of day (0-23)", 0, 23, 12)
        month_num = col2.slider("Month of year", 1, 12, 3)
        amount = col2.number_input("Amount ($)", 0.0, 10_000.0, 25.0)
        submitted = st.form_submit_button("Classify")
    if submitted:
        try:
            model = load_model()
            is_weekend = 1 if day_of_week in (5, 6) else 0
            X = pd.DataFrame(
                [[day_of_week, hour, month_num, amount, is_weekend, float(np.log1p(amount))]],
                columns=["day_of_week", "hour", "month_num", "amount", "is_weekend", "log_amount"],
            )
            pred = model.predict(X)[0]
            st.success(f"Predicted category: **{pred}**")
        except Exception as e:
            st.error(f"Model not ready: {e}")

# ---------------------------------------------------------------- anomalies
with tab_anomalies:
    st.subheader("Recurring spending leaks")
    st.caption("A category is flagged when monthly spend exceeds its recent mean + 2σ. "
               "Flagged in ≥2 months → marked *recurring*.")
    anoms = detect_anomalies(df)
    if anoms.empty:
        st.info("No anomalies detected in the last 6 months.")
    else:
        st.dataframe(anoms, use_container_width=True, hide_index=True)
        rec = anoms[anoms["recurring"]]
        st.metric("Recurring flagged categories", int(rec["category"].nunique()) if not rec.empty else 0)

# ---------------------------------------------------------------- forecast
with tab_forecast:
    st.subheader(f"Cash-flow forecast — {fc['month'] if fc else 'latest month'}")
    if not fc:
        st.warning("No data available.")
    else:
        a1, a2, a3 = st.columns(3)
        a1.metric("Actual so far", f"${fc['actual_so_far']:,.2f}")
        a2.metric("Projected remaining", f"${fc['projected_remaining']:,.2f}")
        a3.metric("End-of-month projected", f"${fc['projected_month_end']:,.2f}")

        st.write("Per-category projection")
        cats = pd.DataFrame(fc["per_category"]).T.rename(columns={"actual": "Actual", "projected_month_end": "Projected"})
        st.dataframe(cats, use_container_width=True)

        chart = pd.Series(fc["series"])
        st.line_chart(chart, height=260)
        st.caption("Daily spend, actual in-month days (the forecast model projects the remaining days)")

# ---------------------------------------------------------------- copilot
with tab_copilot:
    st.subheader("Copilot recommendation cards")
    for rec in agent.recommendations():
        with st.container(border=True):
            st.markdown(f"**{rec['title']}** — {rec['value']}")
            st.caption(rec["detail"])
    st.divider()
    st.subheader("Ask the copilot")
    st.caption("Budgets · savings targets · anomalies · forecast · top categories")
    q = st.text_input("Your question", placeholder="e.g. where am I leaking money?", label_visibility="collapsed")
    if st.button("Ask", type="primary") and q:
        st.chat_message("assistant").markdown(agent.ask(q))
