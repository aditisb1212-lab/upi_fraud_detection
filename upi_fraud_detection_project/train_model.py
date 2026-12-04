"""Train and evaluate the SMOTE + Random Forest fraud classifier."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

DATA_PATH = Path("transactions.csv")
MODEL_PATH = Path("fraud_model.joblib")
FEATURES = ["amount", "location_match", "txn_hour", "txn_frequency"]
TARGET = "is_fraud"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "transactions.csv not found. Run `python generate_data.py` first."
        )

    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df[required].dropna()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("is_fraud must contain only 0 (genuine) and 1 (fraud).")
    if df[TARGET].nunique() != 2:
        raise ValueError("Dataset must contain both genuine and fraud examples.")

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # SMOTE is inside the training pipeline, so validation/test data is never resampled.
    minority_count = int(y_train.value_counts().min())
    if minority_count < 2:
        raise ValueError("Not enough minority-class examples for SMOTE.")
    k_neighbors = min(5, minority_count - 1)

    model = Pipeline(steps=[
        ("smote", SMOTE(random_state=42, k_neighbors=k_neighbors)),
        ("classifier", RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight=None,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_rows": int(len(y_test)),
        "fraud_rows_in_full_dataset": int(y.sum()),
        "fraud_rate_in_full_dataset": float(y.mean()),
    }

    joblib.dump({
        "model": model,
        "features": FEATURES,
        "metrics": metrics,
        "threshold": 0.50
    }, MODEL_PATH)

    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nMODEL EVALUATION (held-out test set)")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"\nSaved model to: {MODEL_PATH.resolve()}")
    print("Use the measured metrics above in your report; do not copy a target accuracy.")

if __name__ == "__main__":
    main()
