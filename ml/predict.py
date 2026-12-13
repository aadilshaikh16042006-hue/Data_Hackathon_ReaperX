from pathlib import Path
from datetime import date
import joblib
import pandas as pd

MODEL_PATH = Path("data/categorizer.joblib")


def predict_category(description, amount, transaction_date):
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train the model first.")
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{
        "description": str(description),
        "amount": float(amount)
    }])
    probabilities = model.predict_proba(row)[0]
    index = probabilities.argmax()
    return model.classes_[index], float(probabilities[index])
