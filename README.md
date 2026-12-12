# Finance Copilot — Hyper-Personalized Savings & Expense Copilot Agent

**Team ReaperX (TEAM08) · Target Code Code602**
Sector / Domain: Fintech — Financial inclusion & digital commerce

## What it does

Given a user's raw transaction history, the copilot:

1. **Categorizes transactions with a trained ML model** (random-forest classifier on day/hour/month/amount).
2. **Detects recurring spending anomalies** (a category spending above its own recent mean + 2σ in multiple months).
3. **Forecasts end-of-month cash flow** (linear trend on daily spend for the current month).
4. **Recommends hyper-personalized category budgets** (6-month average + 10% buffer) and an **automated savings target** (20% of average monthly spend).

## Quick start

```bash
python3 -m venv --system-site-packages .venv   # or: python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python ml_model.py      # trains the categorizer → data/metrics.json
.venv/bin/python -m streamlit run app.py
```

Then open the URL Streamlit prints (or the platform preview).

## Architecture (small file architecture)

```
finance-copilot/
  data/
    transactions.csv   # merged, de-duplicated clean dataset (committed)
    metrics.json       # model evaluation metrics (committed)
  app.py               # Streamlit webpage (the "webpage" deliverable)
  copilot.py           # agent: recommendations + Q&A answers
  data_processing.py   # load / clean / features / aggregation / forecast
  ml_model.py          # trains + persists the ML model (one command)
  requirements.txt
```

## Note on data

The 3 raw CSVs supplied (`11 march 2025.csv`, `budget_data.csv`, `budjet (2).csv`) are near-identical
snapshots of the same transaction history. They were merged and de-duplicated into
`data/transactions.csv` — this is the union, which equals `11 march 2025.csv`
(4,597 rows, Jul 2022 → Mar 2025).

Known category typos (`Restuarant`, `Coffe`, `joy`, `Market`, `Business lunch`) are normalized to
`Restaurant`, `Coffee`, `Fun`, `Groceries`, `Business Lunch`.
