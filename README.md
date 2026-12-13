# ReaperX Finance Copilot — TEAM08 / CODE602

A Streamlit prototype for transaction categorization, unusual-spending alerts,
historical category budgets, month-end spending pace estimates and a
rule-based financial wellness copilot.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

## CSV format

Required columns: `date`, `amount`, `category`.
Optional column: `description`.

Amounts are treated as positive expense values. The included CSV is synthetic
demo data; replace it with the hackathon dataset before evaluating the project.

## Important limitations

- Categorization is supervised and needs enough labeled examples per category.
- Anomaly alerts compare the latest available month with earlier months.
- Forecasting is a simple daily-pace baseline, not a trained time-series model.
- The copilot uses rules, not a generative AI model.
- No bank connection or automatic money transfer is implemented.
