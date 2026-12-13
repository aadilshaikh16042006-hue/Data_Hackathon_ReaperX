
import streamlit as st
import pandas as pd

from core.analytics import (
    load_data, monthly_totals, category_budgets, savings_target,
    detect_anomalies, forecast_month
)
from core.copilot import answer_question

st.set_page_config(
    page_title="ReaperX Finance Copilot",
    page_icon="💸",
    layout="wide"
)

# Improve readability
st.markdown("""
<style>
html, body, [class*="css"] {
    font-size: 17px !important;
}
.stMarkdown, .stText, label, p, li {
    font-size: 17px !important;
}
h1 { font-size: 2.2rem !important; }
h2 { font-size: 1.7rem !important; }
h3 { font-size: 1.35rem !important; }
[data-testid="stMetricValue"] {
    font-size: 1.8rem !important;
}
</style>
""", unsafe_allow_html=True)

st.title("💸 ReaperX | Finance Copilot")
st.caption(
    "TEAM08 · CODE602 | Hyper-Personalized Savings & Expense Copilot Agent"
)

# Automatically load the project dataset
try:
    df = load_data("data/transactions.csv")

    required = {"date", "amount", "category"}
    missing = required - set(df.columns)

    if missing:
        st.error(f"Missing columns: {', '.join(sorted(missing))}")
        st.stop()

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce", utc=True
    )
    df["amount"] = pd.to_numeric(
        df["amount"], errors="coerce"
    )
    df["category"] = df["category"].astype("string").str.strip()

    if df[["date", "amount", "category"]].isna().any().any():
        st.error("Invalid or missing values found in the dataset.")
        st.stop()

    if (df["category"] == "").any():
        st.error("Some transactions have empty categories.")
        st.stop()

    df = df.sort_values("date").reset_index(drop=True)

except Exception as exc:
    st.error(f"Could not load project dataset: {exc}")
    st.stop()

# Dataset information
st.sidebar.header("Project Dataset")
st.sidebar.success(f"{len(df):,} transactions loaded")
st.sidebar.caption(
    f"From {df['date'].min():%d %b %Y} "
    f"to {df['date'].max():%d %b %Y}"
)
st.sidebar.caption("Source: data/transactions.csv")

# Financial analytics
budgets = category_budgets(df)
average, target = savings_target(df)
anomalies = detect_anomalies(df)
forecast = forecast_month(df)

if (
    pd.Timestamp.now(tz="UTC").normalize()
    - df["date"].max().normalize()
).days > 45:
    st.warning(
        f"Historical data: latest transaction is "
        f"{df['date'].max():%d %b %Y}. "
        "Forecasts use historical data."
    )

# Key metrics
k1, k2, k3, k4 = st.columns(4)

k1.metric("Transactions", f"{len(df):,}")
k2.metric("Average monthly spend", f"${average:,.2f}")
k3.metric("Suggested savings target", f"${target:,.2f}")
k4.metric(
    "Month-end estimate",
    f"${forecast['projected']:,.2f}" if forecast else "N/A"
)

overview, categorizer, leaks, cashflow, copilot = st.tabs([
    "Overview",
    "ML Categorizer",
    "Spending Leaks",
    "Cash-Flow Forecast",
    "Copilot"
])

# Overview
with overview:
    left, right = st.columns(2)

    with left:
        st.subheader("Monthly spending")
        st.bar_chart(monthly_totals(df))

    with right:
        st.subheader("Spending by category")
        st.bar_chart(
            df.groupby("category")["amount"]
            .sum()
            .sort_values(ascending=False)
        )

    st.subheader("Suggested category budgets")
    st.dataframe(
        budgets.rename("Monthly budget"),
        use_container_width=True
    )

    st.subheader("Recent transactions")

    columns = ["date", "category", "amount"]

    if "description" in df.columns:
        columns.insert(1, "description")

    st.dataframe(
        df[columns].tail(15).sort_values(
            "date", ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

# ML Categorizer
with categorizer:
    st.subheader("Transaction Categorizer")

    st.info(
        "The current dataset contains date, amount and category, "
        "but no transaction descriptions."
    )

    st.write(
        "The existing description-based ML model needs to be "
        "adapted to use the available dataset features before "
        "training and prediction can be enabled."
    )

# Spending leaks
with leaks:
    st.subheader("Unusual category spending")

    if anomalies.empty:
        st.info("No unusual spending spikes found.")
    else:
        st.dataframe(
            anomalies,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "A statistical alert is not proof of waste "
        "or a recurring subscription."
    )

# Cash-flow forecast
with cashflow:
    st.subheader("Latest data-month projection")

    if forecast:
        a, b, c = st.columns(3)

        a.metric("Spent so far", f"${forecast['actual']:,.2f}")
        b.metric("Estimated remaining", f"${forecast['remaining']:,.2f}")
        c.metric("Projected month-end", f"${forecast['projected']:,.2f}")

        st.caption(
            "Baseline pace estimate using elapsed calendar days. "
            "It is not a trained forecasting model or a bank balance."
        )
    else:
        st.info("Not enough data to forecast.")

# Copilot
with copilot:
    st.subheader("Financial Wellness Copilot")

    question = st.text_input(
        "Ask about budgets, savings, spending leaks or forecast"
    )

    if st.button("Ask Copilot") and question.strip():
        st.write(
            answer_question(
                question, budgets, target, forecast, anomalies
            )
        )

    st.divider()

    st.subheader("Suggested Savings Plan")

    st.write(
        f"Consider setting aside up to ${target:,.2f} per month, "
        "subject to your income and essential obligations."
    )

    st.caption(
        "The app does not access bank accounts or move money."
    )
