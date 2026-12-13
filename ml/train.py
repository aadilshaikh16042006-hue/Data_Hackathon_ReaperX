from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path("data/categorizer.joblib")


def train_model(df):
    data = df[df["category"].astype(str).str.lower() != "uncategorized"].copy()
    counts = data["category"].value_counts()
    data = data[data["category"].isin(counts[counts >= 3].index)]
    if len(data) < 15 or data["category"].nunique() < 2:
        raise ValueError("Need at least 15 labeled transactions and 2 categories (3 examples per category).")

    X = data[["description", "amount"]].copy()
    y = data["category"]
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify
    )
    features = ColumnTransformer([
        ("description", TfidfVectorizer(ngram_range=(1, 2), max_features=1500), "description"),
        ("amount", StandardScaler(with_mean=False), ["amount"])
    ])
    model = Pipeline([
        ("features", features),
        ("classifier", RandomForestClassifier(
            n_estimators=120, class_weight="balanced", random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    accuracy = accuracy_score(y_test, predicted)
    macro_f1 = f1_score(y_test, predicted, average="macro", zero_division=0)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return accuracy, macro_f1
