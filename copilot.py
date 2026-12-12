"""Financial Wellness Copilot — the agent layer.

Reads the cleaned dataset + model metrics and turns them into recommendations,
an automated savings target, budgets and answers to plain-language questions.
"""
import pandas as pd

from data_processing import (
    detect_anomalies,
    forecast_month,
    load_dataset,
    realistic_budgets,
    savings_target,
    category_monthly_stats,
)


class CopilotAgent:
    """Small rule-based agent. No external LLM required — deterministic answers."""

    def __init__(self, df: pd.DataFrame | None = None):
        self.df = load_dataset() if df is None else df
        self.month = self._latest_month()
        self.forecast = forecast_month(self.df, self.month)
        self.budgets = realistic_budgets(self.df)
        self.savings = savings_target(self.df)
        self.anomalies = detect_anomalies(self.df)
        self.stats = category_monthly_stats(self.df)

    def _latest_month(self) -> str:
        return str(self.df["month"].max())

    # -------------------------------------------------- recommendations
    def summary(self) -> str:
        fc = self.forecast
        if fc:
            return (f"Projected end-of-month spend for {self.month}: "
                    f"${fc['projected_month_end']:,.2f} "
                    f"(actual so far ${fc['actual_so_far']:,.2f}).")
        return "Not enough data yet to forecast."

    def savings_card(self) -> dict:
        return {
            "title": "Automated savings target",
            "value": f"${self.savings['target_20pct']:,.2f} / month",
            "detail": (f"20% of your avg monthly spend "
                       f"(${self.savings['avg_monthly_spend']:,.2f}) over {self.savings['window_months']} months"),
        }

    def leak_card(self) -> dict:
        if self.anomalies is None or self.anomalies.empty:
            return {"title": "Spending leaks", "value": "No recurring anomalies",
                    "detail": "No category is spending above its normal pattern."}
        rec = self.anomalies[self.anomalies["recurring"]]
        n = len(rec) if not rec.empty else len(self.anomalies)
        return {"title": "Recurring spending leaks",
                "value": f"{n} month-flag(s)",
                "detail": f"Top leak: {self.anomalies.iloc[0]['category']} (+${self.anomalies.iloc[0]['excess']:,.2f} vs norm)"}

    def recommendations(self) -> list[dict]:
        recs = []
        recs.append(self.savings_card())
        recs.append(self.leak_card())

        # per-category over-budget check
        if self.forecast and self.budgets is not None:
            over = []
            for cat, fc in self.forecast["per_category"].items():
                budget = self.budgets.get(cat)
                if budget and fc["projected_month_end"] > budget:
                    over.append((cat, fc["projected_month_end"], budget))
            if over:
                cat, proj, bud = max(over, key=lambda x: x[1] - x[2])
                recs.append({
                    "title": "Biggest over-budget category",
                    "value": f"{cat}",
                    "detail": f"Projected ${proj:,.2f} vs ${bud:,.2f} budget (+${proj - bud:,.2f})",
                })
            else:
                recs.append({"title": "Budget health", "value": "All categories on track",
                             "detail": "No category is projected over its realistic budget."})

        return recs

    # -------------------------------------------------- answers
    def ask(self, question: str) -> str:
        q = question.lower()
        if any(w in q for w in ["budget", "limit", "cap"]):
            return self._answer_budget()
        if any(w in q for w in ["sav", "goal", "target"]):
            return self._answer_savings()
        if any(w in q for w in ["anomal", "leak", "spike", "weird", "recurring"]):
            return self._answer_anomalies()
        if any(w in q for w in ["forecast", "end", "month", "outlook", "end-of-month"]):
            return self._answer_forecast()
        if any(w in q for w in ["top", "most", "biggest", "highest"]):
            return self._answer_top_category()
        return ("I can answer: budgets, savings target, anomalies/leaks, "
                "end-of-month forecast, and your top spending category. Try one.")

    def _answer_budget(self) -> str:
        rows = []
        for cat, b in self.budgets.items():
            rows.append(f"{cat}: ~${b:,.2f}/mo")
        return ("Realistic budgets from your 6-month average +10% buffer:\n" + "\n".join(rows)
                + "\n(Budgets are heuristic, adjustable — not financial advice.)")

    def _answer_savings(self) -> str:
        s = self.savings
        return (f"Automated savings target: ${s['target_20pct']:,.2f} per month "
                f"(20% of your avg monthly spend of ${s['avg_monthly_spend']:,.2f}). "
                "Saving this keeps the leak you found under control.")

    def _answer_anomalies(self) -> str:
        if self.anomalies is None or self.anomalies.empty:
            return "No recurring anomalies detected — your spending matches your recent pattern."
        rec = self.anomalies[self.anomalies["recurring"]]
        top = self.anomalies.iloc[0]
        recurring_cats = int(rec["category"].nunique()) if not rec.empty else 0
        detail = (f"{len(self.anomalies)} month-flag(s); "
                  + (f"{recurring_cats} recurring category/ies. " if recurring_cats else "No category recurred across months — one-off flags. ")
                  + f"Worst: {top['category']} in {top['month']} at ${top['spend']:,.2f} "
                  + f"(expected ~${top['expected']:,.2f}, +${top['excess']:,.2f}).")
        return detail

    def _answer_forecast(self) -> str:
        fc = self.forecast
        if not fc:
            return "Not enough data to forecast."
        return (f"Forecast for {self.month}: end-of-month ≈ ${fc['projected_month_end']:,.2f}. "
                f"Actual so far: ${fc['actual_so_far']:,.2f} "
                f"({fc['days_in_month'] - fc['last_day_observed']} days remaining, "
                f"~${fc['avg_daily_spend']:,.2f}/day).")

    def _answer_top_category(self) -> str:
        stats = self.stats.sort_values("avg_monthly", ascending=False)
        top3 = stats.head(3)
        lines = [f"{cat}: ~${row['avg_monthly']:,.2f}/mo" for cat, row in top3.iterrows()]
        return "Your top spending categories (6-month avg):\n" + "\n".join(lines)
