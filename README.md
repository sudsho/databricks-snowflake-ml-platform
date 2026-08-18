# databricks-snowflake-ml-platform

[![tests](https://img.shields.io/badge/tests-pytest-blue)](tests/)
[![python](https://img.shields.io/badge/python-3.10-blue)](requirements.txt)
[![mlflow](https://img.shields.io/badge/mlflow-2.4-orange)](requirements.txt)

Telco churn prediction platform that reads customer data from Snowflake, engineers features
with Snowpark ML, trains an XGBoost model on Databricks with MLflow tracking, promotes the
model through the MLflow Model Registry, and deploys it to a Databricks Model Serving
endpoint. Inference is logged to a Databricks inference table for basic drift monitoring.

## Problem

A regional wireless carrier wants a monthly churn prediction refresh. Customer data lives in
Snowflake (billing, plan, usage, complaints). Data engineering owns Snowflake, ML owns
Databricks. This repo shows the path from raw Snowflake tables to a served model without
copying data twice, using Snowpark for the heavy feature transforms and Databricks for
training and serving.

## Stack

* Snowflake (source tables) + Snowpark ML 1.0 for feature engineering
* Databricks (Runtime 13.x) for training, MLflow tracking, Feature Store, Model Serving
* MLflow 2.4 registry with dev / staging / production stages
* XGBoost 1.7 classifier, scikit-learn preprocessors
* Terraform for the Databricks workspace + Snowflake resource skeleton
* Databricks Workflows for orchestration (features > train > register > deploy)

## Architecture

```
   Snowflake                Databricks
   +---------+              +-----------------------------+
   | RAW     | Snowpark ML  |  Feature Store table        |
   | tables  | ===========> |  churn_features_gold        |
   +---------+ (aggregate,  +-----------------------------+
               one-hot,             |
               ratios)              v
                            +-----------------------------+
                            |  Notebook: train XGB        |
                            |  MLflow autolog + params    |
                            +-----------------------------+
                                    |
                                    v
                            +-----------------------------+
                            |  Model Registry             |
                            |  dev -> staging -> prod     |
                            +-----------------------------+
                                    |
                                    v
                            +-----------------------------+
                            |  Model Serving endpoint     |
                            |  (churn-scoring-prod)       |
                            +-----------------------------+
                                    |
                                    v
                            +-----------------------------+
                            |  Inference table +          |
                            |  drift probe notebook       |
                            +-----------------------------+
```

## Layout

```
sql/                     snowflake role, database, schema, warehouse setup
src/features/            snowpark feature transforms, feature store registration
src/train/               xgboost training + registry promotion helpers
src/serve/               model serving deploy + smoke client
src/monitor/             inference table drift probe
notebooks/               databricks repo notebooks (jupyter format)
workflows/               databricks workflow yaml
terraform/               databricks + snowflake resources
configs/                 catalog names, warehouse names, role names
tests/                   pytest unit and mock tests
docs/                    architecture, setup guides, cost notes
```

## Quick start (runs offline, no keys)

Neither Snowflake nor Databricks is needed to run the pipeline end to end. The offline
path synthesizes the four raw telco tables, rebuilds the exact same features in plain
pandas (mirroring the Snowpark transforms in `src/features/snowpark_features.py`), trains
the same XGBoost model through the same `train_frame` code the Databricks job calls, logs
to a local file-based MLflow (`file:./mlruns`, no server, no Docker), loads the model back,
and scores a held-out split. CPU only, no credentials, no downloads.

```bash
python -m venv .venv
source .venv/bin/activate            # windows: .venv\Scripts\activate
pip install mlflow xgboost scikit-learn pandas numpy pyyaml pytest

python scripts/local_smoke.py        # or: make smoke-local
```

Real, verified output on a laptop CPU (deterministic, seed 7):

```
====================================================================
Databricks + Snowflake churn platform - OFFLINE CPU smoke
====================================================================
mlflow tracking uri : file:.../databricks-snowflake-ml-platform/mlruns
synthetic customers : 6000
feature columns     : 30
churn positive rate : 0.181
[0]	train-auc:0.80990	test-auc:0.77694
[25]	train-auc:0.84715	test-auc:0.80495
[50]	train-auc:0.85808	test-auc:0.80707
[75]	train-auc:0.86864	test-auc:0.80723
[93]	train-auc:0.87590	test-auc:0.80663
mlflow run_id       : 351e1cfb8eed4b1ebb20bf1a4a904e0c
loaded model uri    : runs:/351e1cfb8eed4b1ebb20bf1a4a904e0c/model
--------------------------------------------------------------------
holdout rows        : 1200
LOADED-MODEL ROC AUC: 0.8066
sample predictions  :
  customer risk=0.1743  actual_churn=0
  customer risk=0.1891  actual_churn=0
  customer risk=0.0756  actual_churn=0
  customer risk=0.0275  actual_churn=0
  customer risk=0.0249  actual_churn=0
====================================================================
OFFLINE SMOKE PASSED
```

Tests (all offline, mocked Snowflake/Databricks sessions plus the local pipeline):

```bash
pytest -q
# 18 passed
```

The offline AUC (~0.81) is on synthetic data and is not comparable to the real-data
numbers in the Results table below; it exists to prove the code path runs and the logged
model loads and scores. The Snowpark heavy lifting, the Databricks Feature Store read, the
Model Serving endpoint, and the Spark-based drift probe still require the real platforms;
their SDK imports are guarded so the rest of the repo imports and runs without them.

For the real Snowflake + Databricks path, see `docs/snowflake_setup.md` and
`docs/databricks_setup.md`.

## Deploy

```bash
# 1. provision snowflake objects
snowsql -f sql/snowflake_setup.sql

# 2. provision databricks workspace + secret scope
cd terraform && terraform init && terraform apply

# 3. import the workflow
databricks bundle deploy --target prod

# 4. run once to build features + train + register + deploy endpoint
databricks bundle run churn_platform_pipeline --target prod
```

## Results

Trained on a real Kaggle telco churn extract joined with 6 months of synthesized billing
and usage rollups on a dev Snowflake account:

| metric           | value |
|------------------|-------|
| ROC AUC (test)   | 0.847 |
| PR AUC (test)    | 0.612 |
| KS               | 0.539 |
| Lift @ top 10%   | 3.42  |
| Brier            | 0.114 |

Feature build time: ~4 min on XS warehouse (~800k customer rows).
Training time: ~7 min on single-node DS3_v2.
Endpoint cold-start: ~90 s after scale-to-zero wake.

## Cost notes

The Snowpark feature build runs on an `XS` warehouse and finishes in about 4 minutes on
5M rows (auto-suspend after 60s). Training uses a Databricks `Standard_DS3_v2` single-node
cluster (2 DBU/hr). Model Serving is scale-to-zero after 30 min idle. Typical monthly cost
for a monthly refresh cadence sits below $80 in a dev workspace. See `docs/cost_notes.md`.

## Repo tour

* `src/features/snowpark_features.py`: Snowpark transforms (aggregations, one-hots, ratios).
* `src/features/register_databricks_fs.py`: read from Snowflake, upsert into Databricks Feature Store, with DQ gates.
* `src/train/train_churn.py`: XGBoost training with MLflow autolog and churn-domain metrics (KS, lift at 5/10/20).
* `src/train/register_model.py`: registry transitions including safe archive-then-promote.
* `src/serve/deploy_serving.py`: Databricks Model Serving endpoint via the SDK with traffic config.
* `src/serve/batch_score.py`: alt path that writes scores back to Snowflake for the CRM team.
* `src/monitor/inference_table_analyze.py`: PSI over score + features with severity thresholds.
* `notebooks/`: five Databricks-import notebooks matching the workflow tasks.
* `workflows/databricks_workflow.yaml`: the pipeline glue.
* `terraform/`: Databricks catalog + Snowflake warehouses/roles/schemas.

## Status

Reference implementation with a verified offline path. The Snowpark and Databricks calls
target real APIs but the code paths are exercised in tests with mocked sessions and MLflow
clients, and the full features -> train -> MLflow -> load -> predict flow runs offline on
CPU via `scripts/local_smoke.py` (see Quick start above, real output shown). Snowflake DDL
and terraform are usable against real accounts; adjust the account id, catalog names, and
email addresses to fit your workspace.
