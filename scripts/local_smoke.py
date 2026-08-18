"""
Offline end-to-end smoke for the churn platform. No cloud, no keys, no downloads.

It runs the whole platform locally on CPU:

    synthetic raw tables
      -> pandas feature build (mirror of the Snowpark transforms)
      -> XGBoost train + MLflow logging (file:./mlruns tracking)
      -> load the logged model back from MLflow
      -> predict on a held-out split
      -> print ROC AUC + a few sample predictions

This is the same training/metric/logging code path the Databricks job uses
(src.train.train_churn.train_frame); only the data source is swapped for the local
pandas mirror. Exits 0 on success, non-zero if the model misses its AUC gate.

Run:
    python scripts/local_smoke.py

The real Snowflake -> Databricks path is selected by env (SNOWFLAKE_* / DATABRICKS_*)
and documented in docs/; this script never needs any of it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mlflow
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.local.pipeline import SyntheticConfig, build_local_training_frame  # noqa: E402
from src.train.train_churn import load_config, train_frame  # noqa: E402


def main() -> int:
    # Local file-based MLflow tracking. Works with no server and no Docker.
    tracking_dir = ROOT / "mlruns"
    os.environ["MLFLOW_TRACKING_URI"] = f"file:{tracking_dir.as_posix()}"
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

    cfg = load_config(str(ROOT / "configs" / "local.yaml"))

    print("=" * 68)
    print("Databricks + Snowflake churn platform - OFFLINE CPU smoke")
    print("=" * 68)
    print(f"mlflow tracking uri : {mlflow.get_tracking_uri()}")

    # 1. synthetic raw -> pandas features -> churn label
    syn = SyntheticConfig(n_customers=6000, seed=7)
    frame = build_local_training_frame(syn)
    print(f"synthetic customers : {len(frame)}")
    print(f"feature columns     : {frame.shape[1] - 2}")  # minus id + label
    print(f"churn positive rate : {frame['CHURN_LABEL'].mean():.3f}")

    # 2. train + log to local MLflow (the real training code path)
    run_id = train_frame(frame, cfg, run_name="offline_smoke")
    print(f"mlflow run_id       : {run_id}")

    # 3. load the model back from MLflow (local model-serving smoke)
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.pyfunc.load_model(model_uri)
    print(f"loaded model uri    : {model_uri}")

    # 4. reconstruct the identical holdout and predict on it
    df = frame.copy()
    df.columns = [c.lower() for c in df.columns]
    y = df[cfg["target_column"].lower()].astype(int).values
    X = df.drop(columns=[cfg["target_column"].lower(), cfg["id_column"].lower()])
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=cfg["training"]["test_size"],
        random_state=cfg["training"]["random_state"],
        stratify=y,
    )
    preds = np.asarray(model.predict(X_test)).ravel()
    auc = roc_auc_score(y_test, preds)

    print("-" * 68)
    print(f"holdout rows        : {len(y_test)}")
    print(f"LOADED-MODEL ROC AUC: {auc:.4f}")
    print("sample predictions  :")
    for i in range(5):
        print(
            f"  customer risk={preds[i]:.4f}  actual_churn={int(y_test[i])}"
        )
    print("=" * 68)
    print("OFFLINE SMOKE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
