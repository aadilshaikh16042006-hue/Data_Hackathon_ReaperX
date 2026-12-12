"""Finance Copilot — ONE-file prototype (TEAM ReaperX · Code602).

Hyper-Personalized Savings & Expense Copilot Agent:
  ML categorizer → recurring-leak detection → end-of-month cash-flow forecast
  → personalized budgets & savings targets, wrapped in a Streamlit webpage.

Run:  python -m streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- setup
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
MERGED_CSV = DATA_DIR / "transactions.csv"
MODEL_PATH = DATA_DIR / "categorizer.joblib"
METRICS_PATH = DATA_DIR / "metrics.json"
UPLOADS_DIR = BASE.parent / "uploads"          # the source raw CSVs (optional)
FALLBACK_RAW = ["11 march 2025.csv", "budget_data.csv", "budjet (2).csv"]

TYPOS = {"restuarant": "Restaurant", "coffe": "Coffee", "joy": "Fun",
         "market": "Groceries", "business lunch": "Business Lunch"}
FEATURES = ["day_of_week", "hour", "month_num", "amount", "is_weekend", "log_amount"]
TARGET = "category"
MIN_SAMPLES = 5

# ---------------------------------------------------------------- data
def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.dropna(subset=["date"])
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").round(2)
    df = df.dropna(subset=["amount"])
    cat = df["category"].astype(str).str.strip().str.lower()
    df["category"] = cat.map(lambda c: TYPOS.get(c, c.title()))
    df["month"] = df["date"].dt.strftime("%Y-%m")
    df["day_of_week"] = df["date"].dt.dayofweek
    df["hour"] = df["date"].dt.hour
    df["day_of_month"] = df["date"].dt.day
    df["month_num"] = df["date"].dt.month
    return df.sort_values("date").reset_index(drop=True)


def load_dataset() -> pd.DataFrame:
    """Merged, clean transactions. Uses the committed CSV; builds it from the
    raw uploads folder only if the committed file is missing."""
    if MERGED_CSV.exists():
        return _clean(pd.read_csv(MERGED_CSV, parse_dates=["date"]))
    frames = []
    for name in FALLBACK_RAW:
        p = UPLOADS_DIR / name
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        raise FileNotFoundError("data/transactions.csv missing and no raw uploads folder found")
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["date", "category", "amount"]).copy()
    df = _clean(df)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(MERGED_CSV, index=False)
    return df


# ---------------------------------------------------------------- analytics
def monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby("month")["amount"].agg(total_spend="sum", transactions="count")
    return out.round(2)


def category_monthly_stats(df: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    spend = df.groupby(["month", "category"])["amount"].sum().unstack(fill_value=0.0)
    recent = spend.tail(n)
    return pd.DataFrame({"avg_monthly": recent.mean().round(2),
                         "std_monthly": recent.std(ddof=0).round(2).fillna(0.0)}).sort_values("avg_monthly", ascending=False)


def realistic_budgets(df: pd.DataFrame, n: int = 6, buffer: float = 0.10) -> pd.Series:
    return (category_monthly_stats(df, n)["avg_monthly"] * (1.0 + buffer)).round(2)


def savings_target(df: pd.DataFrame) -> dict:
    monthly = df.groupby("month")["amount"].sum()
    avg = float(monthly.tail(6).mean())
    return {"avg_monthly_spend": round(avg, 2), "target_20pct": round(avg * 0.20, 2),
            "window_months": int(monthly.tail(6).shape[0])}


def detect_anomalies(df: pd.DataFrame, n: int = 6, k: float = 2.0) -> pd.DataFrame:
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
                rows.append({"category": cat, "month": month, "spend": round(float(value), 2),
                             "expected": round(float(mu), 2), "excess": round(float(value - mu), 2)})
    out = pd.DataFrame(rows)
    if not out.empty:
        flagged = out.groupby("category")["month"].count()
        out["recurring"] = out["category"].isin(flagged[flagged >= 2].index)
        out = out.sort_values(["recurring", "excess"], ascending=[False, False]).reset_index(drop=True)
    return out


def forecast_month(df: pd.DataFrame, month: str):
    """Project end-of-month at the current pace (mean daily spend over observed days)."""
    sub = df[df["month"] == month]
    if sub.empty:
        return None
    days_in_month = pd.Period(month).days_in_month
    per_day = sub.groupby("day_of_month")["amount"].sum()
    last_day = int(per_day.index.max())
    actual = float(per_day.sum())
    remaining = list(range(last_day + 1, days_in_month + 1))
    avg_daily = float(per_day.values.astype(float).mean()) if len(per_day) else 0.0

    per_cat = {}
    for cat, g in sub.groupby("category"):
        cat_avg_daily = g["amount"].sum() / max(last_day, 1)
        per_cat[cat] = {"actual": round(float(g["amount"].sum()), 2),
                        "projected_month_end": round(float(g["amount"].sum() + cat_avg_daily * len(remaining)), 2)}

    return {"month": month, "days_in_month": days_in_month, "last_day_observed": last_day,
            "actual_so_far": round(actual, 2), "projected_remaining": round(avg_daily * len(remaining), 2),
            "projected_month_end": round(actual + avg_daily * len(remaining), 2),
            "avg_daily_spend": round(actual / max(last_day, 1), 2),
            "per_category": per_cat,
            "series": {str(d): round(float(v), 2) for d, v in per_day.items()},
            "remaining_days": len(remaining)}


# ---------------------------------------------------------------- ML month-end forecaster
ML_FORECAST_PATH = DATA_DIR / "ml_forecaster.joblib"
FORECAST_FEATURES = ["progress", "days_elapsed", "mtd_spend", "naive", "avg_month"]
FORECAST_CUTOFFS = [10, 15, 20, 25]

def _complete_months(df: pd.DataFrame) -> list:
    counts = df.groupby("month")["day_of_month"].agg(["min", "max"])
    months = []
    for month, row in counts.iterrows():
        period = pd.Period(month, freq="M")
        if row["min"] == 1 and row["max"] >= period.days_in_month - 1:
            months.append(str(month))
    if not months:
        months = sorted(df["month"].unique())[:-1]
    return sorted(months)


def _forecast_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    complete = _complete_months(df)
    avg_month = df[df["month"].isin(complete)].groupby("month")["amount"].sum().mean()
    for month in complete:
        period = pd.Period(month, freq="M")
        full = df[df["month"] == month]
        target = float(full["amount"].sum())
        for cutoff in FORECAST_CUTOFFS:
            if cutoff >= period.days_in_month - 1:
                continue
            mtd = float(full[full["day_of_month"] <= cutoff]["amount"].sum())
            progress = cutoff / period.days_in_month
            naive = mtd / progress
            if naive <= 0:
                continue
            rows.append({
                "month": month,
                "progress": progress,
                "days_elapsed": cutoff,
                "mtd_spend": mtd,
                "naive": naive,
                "avg_month": avg_month,
                "naive_ratio": target / naive,
                "target": target,
            })
    return pd.DataFrame(rows)


def train_forecaster(df: pd.DataFrame | None = None):
    df = df if df is not None else load_dataset()
    rows = _forecast_training_rows(df)
    if len(rows) < 8:
        return None, {"trained": False, "reason": "Not enough complete months to train"}

    # holdout: the last 6 complete months, measured at day 20
    months = sorted(rows["month"].unique())
    holdout_months = months[-6:]
    holdout = rows[(rows["month"].isin(holdout_months)) & (rows["days_elapsed"] == 20)]
    train_rows = rows[~rows["month"].isin(holdout_months)]

    model = GradientBoostingRegressor(
        n_estimators=120, max_depth=2, learning_rate=0.05,
        loss="huber", random_state=42,
    )
    model.fit(train_rows[FORECAST_FEATURES], train_rows["naive_ratio"])

    holdout_ratio = model.predict(holdout[FORECAST_FEATURES])
    holdout["ml_point"] = holdout["naive"] * holdout_ratio
    holdout["naive_point"] = holdout["naive"]

    mape_ml = float(mean_absolute_percentage_error(holdout["target"], holdout["ml_point"]))
    mape_naive = float(mean_absolute_percentage_error(holdout["target"], holdout["naive_point"]))
    band = float(np.clip(mape_ml * 2, 0.10, 0.35))

    metrics = {
        "model": "GradientBoostingRegressor(120, depth=2) on month-end ratio",
        "training_rows": int(len(train_rows)),
        "holdout_months": int(len(holdout)),
        "holdout_mape_ml": round(mape_ml, 4),
        "holdout_mape_naive": round(mape_naive, 4),
        "interval_band": round(band, 3),
        "trained_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metrics": metrics,
                 "avg_month": float(rows["avg_month"].mean())}, ML_FORECAST_PATH)
    return model, metrics


def _load_forecaster():
    if ML_FORECAST_PATH.exists():
        try:
            payload = joblib.load(ML_FORECAST_PATH)
            return payload["model"], payload["metrics"], payload.get("avg_month")
        except Exception:
            pass
    return None, None, None


def predict_ml_month(df: pd.DataFrame, month: str):
    """ML month-end projection: point + low/high band + honest holdout metrics."""
    model, metrics, avg_month = _load_forecaster()
    if model is None:
        model, metrics = train_forecaster(df)
        if model is None:
            return None
        avg_month = float(df[df["month"].isin(_complete_months(df))].groupby("month")["amount"].sum().mean())

    sub = df[df["month"] == month]
    if sub.empty:
        return None
    period = pd.Period(month, freq="M")
    days = int(sub["day_of_month"].max())
    mtd = float(sub["amount"].sum())
    progress = days / period.days_in_month
    naive = mtd / progress if progress > 0 else mtd
    features = pd.DataFrame([{
        "progress": progress,
        "days_elapsed": days,
        "mtd_spend": mtd,
        "naive": naive,
        "avg_month": avg_month if avg_month else float(sub["amount"].sum()),
    }])
    ratio = float(model.predict(features[FORECAST_FEATURES])[0])
    ratio = float(np.clip(ratio, 0.55, 1.65))
    # honest fallback: ML point must be at least the month-to-date pace
    point = max(naive * ratio, mtd * 1.01)
    band = metrics.get("interval_band", 0.18)
    low = max(mtd, point - band * point)
    high = point + band * point
    return {
        "month": month,
        "point": round(point, 2),
        "low": round(low, 2),
        "high": round(high, 2),
        "naive": round(naive, 2),
        "mtd_spend": round(mtd, 2),
        "days_elapsed": days,
        "days_in_month": period.days_in_month,
        "holdout_mape_ml": metrics.get("holdout_mape_ml"),
        "holdout_mape_naive": metrics.get("holdout_mape_naive"),
        "interval_band": band,
        "confidence": "high" if band < 0.16 else "medium",
        "status": "trained",
    }


# ---------------------------------------------------------------- ML
def train(df: pd.DataFrame | None = None):
    df = load_dataset() if df is None else df
    base = ["day_of_week", "hour", "month_num", "amount", TARGET]
    df = df.dropna(subset=base).reset_index(drop=True)
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["log_amount"] = np.log1p(df["amount"])
    rare = df[TARGET].value_counts()
    rare_map = {c: "Other" for c in rare[rare < MIN_SAMPLES].index if c != "Other"}
    df[TARGET] = df[TARGET].map(lambda c: rare_map.get(c, c))

    X = df[FEATURES].astype(float)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    report = classification_report(y_test, model.predict(X_test), output_dict=True, zero_division=0)
    per_class = {cat: {"precision": round(m.get("precision", 0.0), 3),
                       "recall": round(m.get("recall", 0.0), 3),
                       "f1": round(m.get("f1-score", 0.0), 3)}
                  for cat, m in report.items() if isinstance(m, dict) and "f1-score" in m}

    metrics = {"model": "RandomForestClassifier(n_estimators=80, random_state=42)",
               "features": FEATURES, "target": TARGET,
               "n_transactions": int(len(df)), "n_train": int(len(y_train)), "n_test": int(len(y_test)),
               "accuracy": round(float(acc), 3), "per_category_f1": per_class,
               "weak_categories": [c for c, _ in sorted(per_class.items(), key=lambda kv: kv[1]["f1"])[:3]],
               "generated_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z")}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return model, metrics


def load_model():
    return joblib.load(MODEL_PATH)


def load_metrics():
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None


# ---------------------------------------------------------------- agent
class CopilotAgent:
    """Small rule-based agent — deterministic, no external LLM needed."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.month = str(df["month"].max())
        self.forecast = forecast_month(df, self.month)
        self.budgets = realistic_budgets(df)
        self.savings = savings_target(df)
        self.anomalies = detect_anomalies(df)
        self.stats = category_monthly_stats(df)
        self.ml_forecast = predict_ml_month(df, self.month)

    def summary(self) -> str:
        fc = self.forecast
        if not fc:
            return "Not enough data yet to forecast."
        line = (f"Projected end-of-month spend for {self.month}: "
                f"${fc['projected_month_end']:,.2f} (actual so far ${fc['actual_so_far']:,.2f}).")
        ml = self.ml_forecast
        if ml:
            line += (f" ML forecast (holdout MAPE {ml['holdout_mape_ml']:.1%} vs naive {ml['holdout_mape_naive']:.1%}): "
                     f"${ml['point']:,.2f}, range ${ml['low']:,.2f} – ${ml['high']:,.2f}.")
        return line

    def recommendations(self):
        recs = [{"title": "Automated savings target",
                 "value": f"${self.savings['target_20pct']:,.2f} / month",
                 "detail": f"20% of your avg monthly spend "
                           f"(${self.savings['avg_monthly_spend']:,.2f}) over {self.savings['window_months']} months"}]
        an = self.anomalies
        if an is not None and not an.empty:
            rec_rows = an[an["recurring"]]
            top = an.iloc[0]
            recs.append({"title": "Recurring spending leaks",
                         "value": f"{len(rec_rows) if not rec_rows.empty else len(an)} month-flag(s)",
                         "detail": f"Top leak: {top['category']} (+${top['excess']:,.2f} vs norm)"})
        else:
            recs.append({"title": "Spending leaks", "value": "No recurring anomalies",
                         "detail": "No category is spending above its normal pattern."})
        if self.forecast:
            over = []
            for cat, v in self.forecast["per_category"].items():
                bud = self.budgets.get(cat)
                if bud and v["projected_month_end"] > bud:
                    over.append((cat, v["projected_month_end"], bud))
            if over:
                cat, proj, bud = max(over, key=lambda x: x[1] - x[2])
                recs.append({"title": "Biggest over-budget category", "value": cat,
                             "detail": f"Projected ${proj:,.2f} vs ${bud:,.2f} budget (+${proj - bud:,.2f})"})
            else:
                recs.append({"title": "Budget health", "value": "All categories on track",
                             "detail": "No category is projected over its realistic budget."})
        return recs

    def ask(self, question: str) -> str:
        q = question.lower()
        if any(w in q for w in ["budget", "limit", "cap"]):
            return "Realistic budgets from your 6-month average +10% buffer:\n" + \
                   "\n".join(f"{c}: ~${b:,.2f}/mo" for c, b in self.budgets.items()) + \
                   "\n(Heuristic, adjustable — not financial advice.)"
        if any(w in q for w in ["sav", "goal", "target"]):
            s = self.savings
            return (f"Automated savings target: ${s['target_20pct']:,.2f}/mo "
                    f"(20% of your avg monthly spend of ${s['avg_monthly_spend']:,.2f}).")
        if any(w in q for w in ["anomal", "leak", "spike", "weird", "recurring"]):
            an = self.anomalies
            if an is None or an.empty:
                return "No recurring anomalies detected — spending matches your recent pattern."
            rec = an[an["recurring"]]
            top = an.iloc[0]
            n = int(rec["category"].nunique()) if not rec.empty else 0
            msg = (f"{len(an)} month-flag(s); "
                   + (f"{n} recurring category/ies. " if n else "No category recurred across months — one-off flags. ")
                   + f"Worst: {top['category']} in {top['month']} at ${top['spend']:,.2f} "
                   + f"(expected ~${top['expected']:,.2f}, +${top['excess']:,.2f}).")
            return msg
        if any(w in q for w in ["forecast", "end", "month", "outlook"]):
            fc = self.forecast
            if not fc:
                return "Not enough data to forecast."
            return (f"Forecast for {self.month}: end-of-month ≈ ${fc['projected_month_end']:,.2f} "
                    f"(actual ${fc['actual_so_far']:,.2f}, ~${fc['avg_daily_spend']:,.2f}/day, "
                    f"{fc['remaining_days']} days left).")
        if any(w in q for w in ["top", "most", "biggest", "highest"]):
            top3 = self.stats.sort_values("avg_monthly", ascending=False).head(3)
            return "Top categories (6-month avg):\n" + "\n".join(f"{c}: ~${r['avg_monthly']:,.2f}/mo" for c, r in top3.iterrows())
        return "I can answer: budgets, savings target, anomalies/leaks, end-of-month forecast, top categories. Try one."


# ================================================================ UI
st.set_page_config(page_title="Finance Copilot · ReaperX Code602", layout="wide")

@st.cache_data(show_spinner=False)
def get_dataset():
    return load_dataset()

@st.cache_data(show_spinner=False)
def get_agent():
    return CopilotAgent(get_dataset())

def ensure_model():
    if not METRICS_PATH.exists() or not MODEL_PATH.exists():
        with st.spinner("Training categorizer (first run…)"):
            _, metrics = train()
        st.success(f"Model trained — accuracy {metrics['accuracy']:.1%}")
        return metrics
    return load_metrics()

# ---------------------------------------------------- sidebar
with st.sidebar:
    st.title("ReaperX · Code602")
    st.caption("Fintech — Financial inclusion & digital commerce")
    df = get_dataset()
    st.metric("Transactions", f"{len(df):,}")
    st.metric("History span", f"{df['month'].min()} → {df['month'].max()}")
    st.metric("Total spend", f"${df['amount'].sum():,.0f}")
    st.divider()
    if st.button("Retrain model", width="stretch"):
        with st.spinner("Retraining…"):
            _, metrics = train()
        st.cache_data.clear()
        st.success(f"Retrained — accuracy {metrics['accuracy']:.1%}")
    st.caption("Model: RandomForest(80) — day/hour/month/amount/weekend/log-amount")

# ---------------------------------------------------- header + verdict
st.title("Hyper-Personalized Savings & Expense Copilot")
st.caption("ML categorizer · recurring-leak detection · end-of-month cash-flow forecast · personalized budgets & savings targets")

metrics = ensure_model()
agent = get_agent()
fcast = agent.forecast
mlfc = agent.ml_forecast

if fcast:
    current_cats = list(fcast["per_category"].keys())
    total_budget = sum(agent.budgets.get(c, 0.0) for c in current_cats)
    over_rows = [(c, v["projected_month_end"] - agent.budgets.get(c, 0.0))
                 for c, v in fcast["per_category"].items()
                 if v["projected_month_end"] > agent.budgets.get(c, 0.0)]
    over_rows.sort(key=lambda x: -x[1])
    over_total = sum(x[1] for x in over_rows)
    verdict_point = mlfc['point'] if mlfc else fcast['projected_month_end']
    verdict = (f"### 🗓️ {fcast['month']} on pace: **${verdict_point:,.0f}** by end of month "
               f"— {len(over_rows)} categor{'ries' if len(over_rows) > 1 else 'y'} over budget, "
               f"**${over_total:,.0f}** combined" if over_rows else
               f"### 🗓️ {fcast['month']} on pace: **${fcast['projected_month_end']:,.0f}** by end of month — fully on budget ✅")
    st.info(verdict)

    # ---- Leak → Savings (the unique card) ----
    with st.container(border=True):
        st.markdown("#### 💡 Leak → Savings")
        st.caption("Our flagship flow: find the leak, redirect it into your savings goal.")
        c_leak, c_redirect, c_progress = st.columns([1.3, 1, 1.3])
        with c_leak:
            st.markdown("**Biggest leak**")
            if over_rows:
                st.markdown(f"**{over_rows[0][0]}**")
                st.caption(f"over budget by ${over_rows[0][1]:,.0f} (projected ${fcast['per_category'][over_rows[0][0]]['projected_month_end']:,.0f} vs ${agent.budgets[over_rows[0][0]]:,.0f})")
            else:
                st.markdown("**None — on budget** 🎉")
                st.caption("Every category is projected under its realistic budget.")
        with c_redirect:
            st.markdown("**Redirect to savings**")
            st.markdown(f"**${over_total:,.2f}**" if over_rows else "**$0.00**")
            st.caption("moved from over-budget categories into your monthly savings")
        with c_progress:
            st.markdown("**Progress to savings target**")
            target = agent.savings["target_20pct"]
            pct = min(1.0, over_total / target) if target > 0 else 0.0
            st.progress(pct)
            st.caption(f"${over_total:,.0f} redirected = {pct:.0%} of your ${target:,.0f}/mo target")
        st.info(f"Saving ${over_total:,.2f} this month puts you back in control — "
                f"half of it is already identified just from the forecast." if over_rows else
                "Saving this month is already on track — keep it rolling.")

# ---- KPI row
realistic_budget_total = sum(agent.budgets.get(c, 0.0) for c in fcast["per_category"]) if fcast else 0.0
c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("Avg monthly spend", f"${agent.savings['avg_monthly_spend']:,.2f}")
with c2: st.metric("Budget (this month)", f"${realistic_budget_total:,.2f}" if fcast else "—")
with c3:
    if mlfc:
        st.metric("ML end-of-month (low–high)", f"${mlfc['point']:,.2f}",
                  f"${mlfc['low']:,.0f}–${mlfc['high']:,.0f} · {mlfc['holdout_mape_ml']:.1%} holdout")
    else:
        st.metric("Projected end-of-month", f"${fcast['projected_month_end']:,.2f}" if fcast else "—")
with c4: st.metric("Savings target/mo", f"${agent.savings['target_20pct']:,.2f}")

st.divider()

tab_overview, tab_ml, tab_leaks, tab_forecast, tab_copilot = st.tabs(
    ["📊 Overview", "🤖 ML Categorizer", "🚨 Leaks", "📈 Cash-Flow Forecast", "💬 Copilot"])

# ---- Overview
with tab_overview:
    st.subheader("Monthly spend — your last 3 years")
    monthly = monthly_totals(df)
    st.bar_chart(monthly["total_spend"], height=300)
    st.subheader("Top categories (6-month avg)")
    st.dataframe(category_monthly_stats(df).head(10), width="stretch")

# ---- ML Categorizer
with tab_ml:
    st.subheader("Trained categorizer")
    if metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        m2.metric("Train samples", f"{metrics['n_train']:,}")
        m3.metric("Test samples", f"{metrics['n_test']:,}")
        st.caption("Weak categories (lowest F1): " + ", ".join(metrics.get("weak_categories", [])))
    st.divider()
    st.subheader("Try it — classify a transaction")
    with st.form("classify", clear_on_submit=False):
        col1, col2 = st.columns(2)
        day_of_week = col1.selectbox("Day of week", range(7),
                                     format_func=lambda i: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][i])
        hour = col1.number_input("Hour (0–23)", 0, 23, 12)
        month_num = col2.slider("Month of year", 1, 12, 3)
        amount = col2.number_input("Amount ($)", 0.0, 10_000.0, 25.0)
        submitted = st.form_submit_button("Classify", width="stretch")
    if submitted:
        try:
            model = load_model()
            X = pd.DataFrame([[day_of_week, hour, month_num, amount,
                               1 if day_of_week in (5, 6) else 0, float(np.log1p(amount))]],
                             columns=FEATURES)
            pred = model.predict(X)[0]
            st.success(f"Predicted category: **{pred}**")
        except Exception as e:
            st.error(f"Model not ready: {e}")

# ---- Leaks
with tab_leaks:
    st.subheader("Recurring spending leaks")
    st.caption("A category is flagged when monthly spend exceeds its recent mean + 2σ. Flagged in ≥2 months → marked *recurring*.")
    anoms = detect_anomalies(df)
    if anoms.empty:
        st.info("No anomalies detected in the last 6 months.")
    else:
        st.dataframe(anoms, width="stretch", hide_index=True)
        n_rec = int(anoms[anoms["recurring"]]["category"].nunique()) if (anoms["recurring"]).any() else 0
        st.metric("Recurring flagged categories", n_rec)

# ---- Cash-flow forecast
with tab_forecast:
    st.subheader(f"Cash-flow forecast — {fcast['month'] if fcast else 'latest month'}")
    if not fcast:
        st.warning("No data available.")
    else:
        a1, a2, a3 = st.columns(3)
        a1.metric("Actual so far", f"${fcast['actual_so_far']:,.2f}")
        a2.metric("Projected remaining", f"${fcast['projected_remaining']:,.2f}")
        if mlfc:
            a3.metric("ML forecast", f"${mlfc['point']:,.2f}",
                      f"range ${mlfc['low']:,.0f}–${mlfc['high']:,.0f} · {mlfc['holdout_mape_ml']:.1%} holdout MAPE")
        else:
            a3.metric("End-of-month projected", f"${fcast['projected_month_end']:,.2f}")
        st.write("Per-category projection (pace-based, actual trend)")
        cats = pd.DataFrame(fcast["per_category"]).T.rename(columns={"actual": "Actual", "projected_month_end": "Projected"})
        st.dataframe(cats, width="stretch")
        st.line_chart(pd.Series(fcast["series"]), height=260)
        st.caption("Daily spend, in-month days so far — remaining days are projected at the current pace")
        if mlfc:
            st.info(
                f"**ML forecast (honest):** gradient-boosted on a month-end ratio, trained on "
                f"{_complete_months(df).__len__()} complete months. Holdout (last 6 months, day 20): "
                f"ML MAPE {mlfc['holdout_mape_ml']:.1%} vs naive pace {mlfc['holdout_mape_naive']:.1%}. "
                "Treat the range — not the point — as the estimate."
            )

# ---- Copilot
with tab_copilot:
    st.subheader("Recommendation cards")
    for rec in agent.recommendations():
        with st.container(border=True):
            st.markdown(f"**{rec['title']}** — {rec['value']}")
            st.caption(rec["detail"])
    st.divider()
    st.subheader("Ask the copilot")

    EXAMPLES = ["Where am I leaking?", "What's my savings target?", "Forecast for this month", "My top categories", "Realistic budgets"]
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, key=f"chip_{ex}"):
            st.session_state["qans"] = agent.ask(ex)

    q = st.text_input("Your question", placeholder="e.g. where am I leaking money?", label_visibility="collapsed")
    if st.button("Ask", type="primary", width="stretch") and q:
        st.session_state["qans"] = agent.ask(q)
    if st.session_state.get("qans"):
        st.chat_message("assistant").markdown(st.session_state["qans"])
