# Finance Copilot — Hyper-Personalized Savings & Expense Copilot Agent

**Team ReaperX (TEAM08) · Target Code Code602**
Sector / Domain: Fintech — Financial inclusion & digital commerce

One file (`app.py`) holds everything: data loading → ML training → analytics → copilot agent → Streamlit webpage.

## Run it (Windows PowerShell)

```powershell
# 1) from the finance-copilot\ folder
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2) (optional) train the model — the webpage auto-trains on first load
.venv\Scripts\python -c "from app import train; train()"

# 3) start the webpage
.venv\Scripts\python -m streamlit run app.py
```

Then open the local URL Streamlit prints (e.g. `http://localhost:8501`).

> Tip: on Windows the venv paths are `.venv\Scripts\`, not `.venv/bin/` (that's Linux/macOS). Keep them consistent.

## Run it (Linux / macOS)

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "from app import train; train()"
.venv/bin/python -m streamlit run app.py
```

## Architecture (few files, less code)

```
finance-copilot/
  app.py              # the whole product: data + model + analytics + agent + webpage
  requirements.txt
  data/
    transactions.csv  # merged, clean dataset (committed)
    metrics.json      # model metrics (committed)
    categorizer.joblib# trained model (gitignored — retrained on first run)
  README.md
```


## Deliverables

Two files sit next to `app.py` (built from the merged dataset + live model metrics):

- **`Finance_Copilot_Documentation.pdf`** — the whole project, start to finish: mission, problem research, architecture, data pipeline, the trained ML model, analytics, the webpage, git build log, how to run, results & honest limitations, hackathon checklist. ~14 pages.
- **`Finance_Copilot_Deck.pptx`** — the winning pitch deck for the organising committee (problem → evidence → cost → solution → demo → before/after → ML → honesty → team). 12 slides.

Regenerate them with the same chart pipeline (matplotlib + weasyprint + python-pptx) — charts are generated from the committed dataset, never invented.

## Data

The 3 raw CSVs (`11 march 2025.csv`, `budget_data.csv`, `budjet (2).csv`) are near-identical snapshots
of the same transaction history. They are merged + de-duplicated into `data/transactions.csv`
(the fullest file is a superset of the other two — the union equals it, 4,597 rows, Jul 2022 → Mar 2025).
Known typos are normalized: Restuarant→Restaurant, Coffe→Coffee, joy→Fun, Market→Groceries,
Business lunch→Business Lunch.

The ML categorizer (RandomForest, 6 features) reached 55.5% accuracy — the dataset has no merchant/
description text, so this is a real but conservative result. It pairs the trained model with
an interactive agent (budgets, leaks, forecast, savings target) in the same webpage.
