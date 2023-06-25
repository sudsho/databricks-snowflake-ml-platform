"""
Smoke script for local iteration: loads yaml, builds a tiny pandas frame that matches
what the pipeline expects, and trains a small XGB against the local mlflow docker stack.
Skip if you are only planning to run on a real Databricks workspace.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_dummy_frame(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:07d}" for i in range(n)],
            "tenure_months": rng.integers(1, 72, size=n),
            "avg_monthly_charge": rng.normal(70, 25, size=n).clip(15, 200),
            "sum_total_charge": rng.normal(2000, 800, size=n).clip(0, 8000),
            "late_payment_count": rng.integers(0, 6, size=n),
            "bill_months_active": rng.integers(1, 24, size=n),
            "complaint_count": rng.integers(0, 5, size=n),
            "avg_data_gb": rng.normal(15, 8, size=n).clip(0, 60),
            "avg_voice_min": rng.normal(200, 100, size=n).clip(0, 800),
            "avg_sms_count": rng.normal(60, 40, size=n).clip(0, 300),
            "sum_roaming_min": rng.integers(0, 200, size=n),
            "senior_citizen": rng.integers(0, 2, size=n),
            "partner": rng.integers(0, 2, size=n),
            "dependents": rng.integers(0, 2, size=n),
            "paperless_billing": rng.integers(0, 2, size=n),
        }
    )
    logits = (
        -3.0
        + 0.05 * df["late_payment_count"]
        + 0.02 * df["complaint_count"]
        - 0.01 * df["tenure_months"]
        + 0.008 * (df["avg_monthly_charge"] - 70)
    )
    p = 1 / (1 + np.exp(-logits))
    df["churn_label"] = (rng.random(n) < p).astype(int)
    return df


def main() -> None:
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
    df = make_dummy_frame()
    print("positive rate:", df.churn_label.mean().round(3))
    print("shape:", df.shape)

    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    y = df["churn_label"].values
    X = df.drop(columns=["customer_id", "churn_label"])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    mlflow.set_experiment("local_smoke_churn")
    mlflow.xgboost.autolog()
    with mlflow.start_run(run_name="smoke"):
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            eval_metric="auc",
            use_label_encoder=False,
        )
        model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)
        p = model.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(yte, p)
        mlflow.log_metric("roc_auc", auc)
        print(f"local roc_auc = {auc:.4f}")


if __name__ == "__main__":
    main()
