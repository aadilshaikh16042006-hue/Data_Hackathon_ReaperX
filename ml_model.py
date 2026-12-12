"""Train the categorizer ML model and persist it + metrics.

Run:  python ml_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from data_processing import load_dataset

DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_PATH = DATA_DIR / "categorizer.joblib"
METRICS_PATH = DATA_DIR / "metrics.json"

FEATURES = ["day_of_week", "hour", "month_num", "amount", "is_weekend", "log_amount"]
TARGET = "category"
MIN_SAMPLES = 5  # categories below this merge into "Other" for a learnable target


def train(df: pd.DataFrame | None = None):
    df = load_dataset() if df is None else df
    # drop missing base features before deriving is_weekend/log_amount
    base = ["day_of_week", "hour", "month_num", "amount", TARGET]
    df = df.dropna(subset=base).reset_index(drop=True)

    # derive is_weekend/log_amount + merge rare categories honestly
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["log_amount"] = np.log1p(df["amount"])
    rare = df[TARGET].value_counts()
    rare_map = {c: "Other" for c in rare[rare < MIN_SAMPLES].index if c != "Other"}
    df[TARGET] = df[TARGET].map(lambda c: rare_map.get(c, c))

    X = df[FEATURES].astype(float)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    report = classification_report(
        y_test, model.predict(X_test), output_dict=True, zero_division=0
    )
    per_class = {
        cat: {"precision": round(m.get("precision", 0.0), 3),
              "recall": round(m.get("recall", 0.0), 3),
              "f1": round(m.get("f1-score", 0.0), 3)}
        for cat, m in report.items()
        if isinstance(m, dict) and "f1-score" in m
    }
    # most confusable (lowest f1) for a quick honest view of limits
    weak = sorted(per_class.items(), key=lambda kv: kv[1]["f1"])[:3]

    metrics = {
        "model": "RandomForestClassifier(n_estimators=80, random_state=42)",
        "features": FEATURES,
        "target": TARGET,
        "n_transactions": int(len(df)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "accuracy": round(float(acc), 3),
        "per_category_f1": per_class,
        "weak_categories": [c for c, _ in weak],
        "generated_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return model, metrics


def load_model():
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


if __name__ == "__main__":
    _, m = train()
    print("Categorizer trained")
    print(f"  features : {m['features']}")
    print(f"  train    : {m['n_train']}  | test: {m['n_test']}")
    print(f"  accuracy : {m['accuracy']:.1%}")
    print(f"  saved    : {MODEL_PATH}")
    print(f"  metrics  : {METRICS_PATH}")
