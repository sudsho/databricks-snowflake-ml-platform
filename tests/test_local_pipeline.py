"""
Tests for the offline local path (synthetic data + pandas feature mirror + train).

These do not need Snowflake, Databricks, Spark, or any network. They verify the pandas
feature build produces the same column set the Snowpark build produces, and that the
real training code path (train_frame) trains, logs to a local file-based MLflow, and
clears its gate on the synthetic data.
"""
import numpy as np

from src.features.snowpark_features import CONTRACT_TYPES, PAYMENT_METHODS
from src.local.pipeline import (
    SyntheticConfig,
    build_features_pandas,
    build_local_training_frame,
    make_synthetic_raw,
)


def test_synthetic_raw_has_four_tables():
    raw = make_synthetic_raw(SyntheticConfig(n_customers=200, seed=1))
    assert set(raw) == {"CUSTOMER", "BILLING", "USAGE", "COMPLAINT"}
    assert len(raw["CUSTOMER"]) == 200
    # billing/usage emit at least one month per customer
    assert raw["BILLING"]["CUSTOMER_ID"].nunique() == 200
    assert raw["USAGE"]["CUSTOMER_ID"].nunique() == 200


def test_features_match_snowpark_column_set():
    raw = make_synthetic_raw(SyntheticConfig(n_customers=300, seed=2))
    feats = build_features_pandas(raw)

    # one-hot columns exactly mirror the Snowpark naming f"{col}_{cat}"
    for cat in CONTRACT_TYPES:
        assert f"CONTRACT_TYPE_{cat}" in feats.columns
    for cat in PAYMENT_METHODS:
        assert f"PAYMENT_METHOD_{cat}" in feats.columns

    # raw categorical string columns are dropped, replaced by the one-hots
    assert "CONTRACT_TYPE" not in feats.columns
    assert "PAYMENT_METHOD" not in feats.columns

    for ratio in [
        "LATE_PAYMENT_RATIO",
        "CHARGE_PER_TENURE",
        "COMPLAINT_RATE_PER_MONTH",
        "UNRESOLVED_COMPLAINT_RATIO",
        "ROAMING_PER_VOICE_MIN",
    ]:
        assert ratio in feats.columns

    # no nulls survive the fill
    assert feats.isna().sum().sum() == 0


def test_training_frame_has_label_and_signal():
    frame = build_local_training_frame(SyntheticConfig(n_customers=1500, seed=3))
    assert "CHURN_LABEL" in frame.columns
    rate = frame["CHURN_LABEL"].mean()
    assert 0.02 < rate < 0.9  # a non-degenerate label


def test_train_frame_trains_and_clears_gate(tmp_path):
    import mlflow

    mlflow.set_tracking_uri(f"file:{(tmp_path / 'mlruns').as_posix()}")

    from src.train.train_churn import train_frame

    frame = build_local_training_frame(SyntheticConfig(n_customers=2500, seed=4))
    cfg = {
        "project": "telco_churn_test",
        "target_column": "CHURN_LABEL",
        "id_column": "CUSTOMER_ID",
        "databricks": {"experiment": "unit_test_churn"},
        "training": {"test_size": 0.2, "random_state": 42},
        "xgb": {
            "n_estimators": 60,
            "max_depth": 4,
            "learning_rate": 0.1,
            "min_child_weight": 10,
            "objective": "binary:logistic",
            "eval_metric": "auc",
        },
        "metrics": {"primary": "roc_auc", "minimum_gate": 0.65},
    }
    run_id = train_frame(frame, cfg, run_name="unit_test")
    assert isinstance(run_id, str) and len(run_id) > 0

    # the logged model loads back and predicts (model was trained on lower-cased columns)
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    X = frame.drop(columns=["CHURN_LABEL", "CUSTOMER_ID"]).head(10)
    X.columns = [c.lower() for c in X.columns]
    preds = np.asarray(model.predict(X))
    assert preds.shape[0] == 10
