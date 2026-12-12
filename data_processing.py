"""Load + clean raw transactions and derive the analytics the copilot needs.

This module ONLY handles data. The model lives in ml_model.py, the agent in
copilot.py, the webpage in app.py. Keep the layers separate on purpose.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_NAMES = ["11 march 2025.csv", "budget_data.csv", "budjet (2).csv"]
RAW_DIR = Path(__file__).resolve().parent.parent / "uploads"
DATA_DIR = Path(__file__).resolve().parent / "data"
MERGED_CSV = DATA_DIR / "transactions.csv"

# Known typos / label drift in the raw data -> clean label
TYPOS = {
    "restuarant": "Restaurant",
    "coffe": "Coffee",
    "joy": "Fun",
    "market": "Groceries",
    "business lunch": "Business Lunch",
}


def load_raw() -> pd.DataFrame:
    """Merge every raw CSV, de-duplicate, clean. The 3 files overlap heavily,
    so de-duplicating gives the union (4,597 rows)."""
    frames = []
    for name in RAW_NAMES:
        path = RAW_DIR / name
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"No raw transaction files found in {RAW_DIR}")
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["date", "category", "amount"]).copy()
    return _derive_features(_clean(df))


def build_dataset(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Create / overwrite data/transactions.csv with the merged, clean dataset."""
    if df is None:
        df = load_raw()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(MERGED_CSV, index=False)
    return df


def load_dataset() -> pd.DataFrame:
    """Load the committed merged dataset, or build it on the first run."""
    if MERGED_CSV.exists():
        df = pd.read_csv(MERGED_CSV, parse_dates=["date"])
        return _derive_features(_clean_copy(df))
    return build_dataset()


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.dropna(subset=["date"])
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").round(2)
    df = df.dropna(subset=["amount"])
    df["category"] = df["category"].astype(str).str.strip().str.lower()
    df["category"] = df["category"].map(lambda c: TYPOS.get(c, c.title()))
    return df.sort_values("date").reset_index(drop=True)


def _clean_copy(df: pd.DataFrame) -> pd.DataFrame:
    return _clean(df)


def _derive_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    df["day_of_week"] = df["date"].dt.dayofweek
    df["hour"] = df["date"].dt.hour
    df["day_of_month"] = df["date"].dt.day
    df["month_num"] = df["date"].dt.month
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- analytics

def monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby("month")["amount"].agg(total_spend="sum", transactions="count")
    out["avg_per_transaction"] = (out["total_spend"] / out["transactions"]).round(2)
    return out.round(2)


def category_monthly_stats(df: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    """Per-category spend over the last n months -> personal budget base."""
    spend = df.groupby(["month", "category"])["amount"].sum().unstack(fill_value=0.0)
    recent = spend.tail(n)
    avg = recent.mean().round(2)
    std = recent.std(ddof=0).round(2).fillna(0.0)
    return pd.DataFrame({"avg_monthly": avg, "std_monthly": std}).sort_values("avg_monthly", ascending=False)


def realistic_budgets(df: pd.DataFrame, n: int = 6, buffer: float = 0.10) -> pd.Series:
    """Hyper-personalized budget per category = 6-month average + 10% buffer."""
    stats = category_monthly_stats(df, n)
    return (stats["avg_monthly"] * (1.0 + buffer)).round(2)


def detect_anomalies(df: pd.DataFrame, n: int = 6, k: float = 2.0) -> pd.DataFrame:
    """Flag (month, category) where spend exceeds its own recent mean + 2σ.
    Categories flagged in >=2 months are marked recurring."""
    spend = df.groupby(["month", "category"])["amount"].sum().unstack(fill_value=0.0)
    recent = spend.tail(n)
    rows = []
    for cat in recent.columns:
        hist = recent[cat]
        if len(hist) < 3 or hist.mean() <= 0:
            continue
        mu, sd = hist.mean(), hist.std(ddof=0)
        for month, value in hist.items():
            if sd > 0 and value > mu + k * sd:
                rows.append({
                    "category": cat,
                    "month": month,
                    "spend": round(float(value), 2),
                    "expected": round(float(mu), 2),
                    "excess": round(float(value - mu), 2),
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        flagged = out.groupby("category")["month"].count()
        out["recurring"] = out["category"].isin(flagged[flagged >= 2].index)
        out = out.sort_values(["recurring", "excess"], ascending=[False, False]).reset_index(drop=True)
    return out


def forecast_month(df: pd.DataFrame, month: str) -> dict | None:
    """Project end-of-month spend using a linear trend on the observed daily totals."""
    sub = df[df["month"] == month]
    if sub.empty:
        return None
    days_in_month = pd.Period(month).days_in_month
    per_day = sub.groupby("day_of_month")["amount"].sum()
    last_day = int(per_day.index.max())
    actual = float(per_day.sum())

    remaining = list(range(last_day + 1, days_in_month + 1))
    if len(per_day) >= 3:
        x = per_day.index.astype(float).values
        y = per_day.values.astype(float)
        slope, intercept = np.polyfit(x, y, 1)
        projected = [max(0.0, slope * d + intercept) for d in remaining]
    elif len(per_day) >= 1:
        avg_daily = float(per_day.values.astype(float).mean())
        projected = [avg_daily] * len(remaining)
    else:
        projected = []

    per_cat = {}
    for cat, g in sub.groupby("category"):
        avg_daily = g["amount"].sum() / max(last_day, 1)
        per_cat[cat] = {
            "actual": round(float(g["amount"].sum()), 2),
            "projected_month_end": round(float(g["amount"].sum() + avg_daily * len(remaining)), 2),
        }

    return {
        "month": month,
        "days_in_month": days_in_month,
        "last_day_observed": last_day,
        "actual_so_far": round(actual, 2),
        "projected_remaining": round(float(sum(projected)), 2),
        "projected_month_end": round(actual + float(sum(projected)), 2),
        "avg_daily_spend": round(actual / max(last_day, 1), 2),
        "per_category": per_cat,
        "series": {str(d): round(float(v), 2) for d, v in per_day.items()},
        "remaining_days": len(remaining),
    }


def savings_target(df: pd.DataFrame) -> dict:
    """Automated savings target: 20% of the trailing 6-month average monthly spend
    (realistic, simple heuristic — not advice)."""
    monthly = df.groupby("month")["amount"].sum()
    recent = monthly.tail(6)
    avg = float(recent.mean()) if len(recent) else 0.0
    return {
        "avg_monthly_spend": round(avg, 2),
        "target_20pct": round(avg * 0.20, 2),
        "window_months": len(recent),
    }
