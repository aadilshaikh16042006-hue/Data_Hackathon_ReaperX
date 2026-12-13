import pandas as pd


def load_data(source="data/transactions.csv"):
    df = pd.read_csv(source)
    required = {"date", "amount", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_convert(None)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["date", "amount", "category"])
    df = df[df["amount"] > 0].copy()
    df["category"] = df["category"].astype(str).str.strip().replace("", "Uncategorized")
    if "description" not in df:
        df["description"] = ""
    df["description"] = df["description"].fillna("").astype(str)
    df["month"] = df["date"].dt.strftime("%Y-%m")
    df["day_of_month"] = df["date"].dt.day
    return df.sort_values("date").reset_index(drop=True)


def monthly_totals(df):
    return df.groupby("month")["amount"].sum().sort_index().round(2)


def category_budgets(df):
    table = df.groupby(["month", "category"])["amount"].sum().unstack(fill_value=0).tail(6)
    return (table.mean() * 1.10).round(2)


def savings_target(df):
    monthly = monthly_totals(df)
    average = float(monthly.tail(6).mean()) if len(monthly) else 0.0
    return round(average, 2), round(average * 0.20, 2)


def detect_anomalies(df):
    table = df.groupby(["month", "category"])["amount"].sum().unstack(fill_value=0).tail(6)
    alerts = []
    if len(table) < 3:
        return pd.DataFrame(columns=["Month", "Category", "Spend", "Baseline", "Excess"])
    for category in table.columns:
        history = table[category].iloc[:-1]
        baseline = history.mean()
        spread = history.std(ddof=0)
        current = table[category].iloc[-1]
        threshold = baseline + 2 * spread
        if baseline > 0 and current > threshold:
            alerts.append({
                "Month": table.index[-1], "Category": category,
                "Spend": round(float(current), 2),
                "Baseline": round(float(baseline), 2),
                "Excess": round(float(current - baseline), 2)
            })
    return pd.DataFrame(alerts)


def forecast_month(df):
    month = df["month"].max()
    current = df[df["month"] == month]
    if current.empty:
        return None
    elapsed = int(current["day_of_month"].max())
    days = pd.Period(month).days_in_month
    spent = float(current["amount"].sum())
    daily = spent / max(elapsed, 1)
    return {
        "month": month, "actual": round(spent, 2),
        "remaining": round(daily * max(days - elapsed, 0), 2),
        "projected": round(daily * days, 2)
    }
