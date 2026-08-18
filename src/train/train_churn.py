"""
Train the churn XGBoost model on a Databricks cluster.

Pulls features from the Databricks Feature Store, splits, trains, logs everything to
MLflow via autolog plus a few custom churn-domain metrics (KS, lift at 10%). Designed
to be invoked as a Databricks notebook job task.

Usage:
    python -m src.train.train_churn --config configs/prod.yaml --run-name jun_2023_prod
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict

import mlflow
import numpy as np
import pandas as pd
import yaml
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)


def _current_git_sha() -> str:
    import subprocess
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def load_config(path: str) -> Dict[str, Any]:
    p = Path(path)
    text = p.read_text()
    cfg = yaml.safe_load(text)
    if "extends" in cfg:
        parent = load_config(str(p.parent / cfg.pop("extends")))
        parent = _deep_merge(parent, cfg)
        return parent
    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_features(catalog: str, schema: str, table: str) -> pd.DataFrame:
    from databricks.feature_store import FeatureStoreClient

    fq = f"{catalog}.{schema}.{table}"
    fs = FeatureStoreClient()
    log.info("reading feature table %s", fq)
    return fs.read_table(name=fq).toPandas()


def compute_ks(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic between positive and negative score distributions."""
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    cum_pos = np.cumsum(y_sorted) / max(y_sorted.sum(), 1)
    cum_neg = np.cumsum(1 - y_sorted) / max((1 - y_sorted).sum(), 1)
    return float(np.max(np.abs(cum_pos - cum_neg)))


def lift_at_k(y_true: np.ndarray, y_score: np.ndarray, k: float = 0.10) -> float:
    """Lift at the top k fraction. k=0.10 means top 10 percent by score."""
    n = len(y_score)
    cutoff = max(int(n * k), 1)
    order = np.argsort(-y_score)
    top = y_true[order][:cutoff]
    base_rate = y_true.mean() if y_true.mean() > 0 else 1e-9
    return float(top.mean() / base_rate)


def train(cfg: Dict[str, Any], run_name: str) -> str:
    dbx_cfg = cfg["databricks"]
    df = load_features(dbx_cfg["catalog"], dbx_cfg["schema"], dbx_cfg["feature_table"])
    return train_frame(df, cfg, run_name)


def train_frame(df: pd.DataFrame, cfg: Dict[str, Any], run_name: str) -> str:
    """Train and log against an in-memory feature frame.

    This is the core of `train`, split out so both the Databricks path (which pulls
    the frame from the Feature Store) and the local offline path (which builds the
    frame with the pandas mirror in src/local/pipeline.py) share the exact same
    split, training, metric, MLflow logging, and gate logic.
    """
    dbx_cfg = cfg["databricks"]
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]

    target = cfg["target_column"].lower()
    id_col = cfg["id_column"].lower()
    if target not in df.columns:
        raise SystemExit(f"target column {target} missing from feature table")
    y = df[target].astype(int).values
    X = df.drop(columns=[target, id_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg["training"]["test_size"],
        random_state=cfg["training"]["random_state"],
        stratify=y,
    )

    xgb_params = dict(cfg["xgb"])
    mlflow.set_experiment(dbx_cfg["experiment"])
    mlflow.xgboost.autolog(log_input_examples=True, log_model_signatures=True)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({f"train.{k}": v for k, v in cfg["training"].items()})
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_train", X_train.shape[0])
        mlflow.log_param("n_test", X_test.shape[0])
        mlflow.log_param("positive_rate_train", float(y_train.mean()))
        mlflow.set_tag("git_sha", _current_git_sha())
        mlflow.set_tag("project", cfg["project"])

        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtest = xgb.DMatrix(X_test, label=y_test)

        booster = xgb.train(
            params=xgb_params,
            dtrain=dtrain,
            num_boost_round=xgb_params.get("n_estimators", 400),
            evals=[(dtrain, "train"), (dtest, "test")],
            early_stopping_rounds=30,
            verbose_eval=25,
        )
        mlflow.log_metric("best_iteration", booster.best_iteration)

        p_test = booster.predict(dtest)
        metrics = {
            "roc_auc": roc_auc_score(y_test, p_test),
            "pr_auc": average_precision_score(y_test, p_test),
            "log_loss": log_loss(y_test, p_test),
            "brier": brier_score_loss(y_test, p_test),
            "ks": compute_ks(y_test, p_test),
            "lift_top5": lift_at_k(y_test, p_test, k=0.05),
            "lift_top10": lift_at_k(y_test, p_test, k=0.10),
            "lift_top20": lift_at_k(y_test, p_test, k=0.20),
        }
        mlflow.log_metrics(metrics)

        gate = cfg["metrics"]["minimum_gate"]
        primary = cfg["metrics"]["primary"]
        if metrics[primary] < gate:
            raise SystemExit(
                f"model failed gate: {primary}={metrics[primary]:.4f} < {gate:.4f}"
            )

        return run.info.run_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", required=True)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    cfg = load_config(args.config)
    run_id = train(cfg, args.run_name)
    log.info("training complete, mlflow run_id=%s", run_id)


if __name__ == "__main__":
    main()
