# Architecture

## Data flow

1. Snowflake team owns `TELCO.RAW.*` tables. They land daily via Fivetran and internal ETL.
2. This project runs monthly. First business day of the month at 04:00 UTC, the Databricks
   workflow kicks off.
3. Task 1 (`features_snowpark`) opens a Snowpark session as `ML_ENGINEER`, runs the
   aggregation + one-hot + ratio transforms, materializes `TELCO.FEATURES.CUSTOMER_FEATURES`.
4. Task 2 (`register_feature_store`) reads that Snowflake table via the Spark Snowflake
   connector, upserts it into the Databricks Feature Store table
   `telco_ml.churn.churn_features_gold` keyed by `customer_id`.
5. Task 3 (`train_xgb`) reads the feature table, trains XGBoost, logs run to MLflow. Gate
   metric: ROC AUC on the held-out set. If below `metrics.minimum_gate`, task fails and
   subsequent tasks do not run.
6. Task 4 (`register_model`) registers the model version in the MLflow Registry under
   `telco_churn_xgb`, moves it to Staging.
7. Task 5 (`promote_prod`) archives the current Production version and promotes the new
   Staging version to Production. In a stricter setup this is a manual approval step.
8. Task 6 (`deploy_serving`) creates or updates the Model Serving endpoint
   `churn-scoring-prod` pointing at the new version.
9. Task 7 (`drift_probe`) reads the inference table for the last two windows and writes a
   drift report to `telco_ml.churn.drift_report`.

## Why Snowpark and not Spark for feature build

The raw data lives in Snowflake and the analytics team already uses Snowflake for their
churn attribution reports. Doing the aggregation in Snowpark keeps the feature definition
in one place, avoids a full copy across the network, and lets us reuse the same
warehouses the analytics team already pays for. The Databricks side only receives the
feature table, not the raw event volume.

## Why Databricks for training + serving

Databricks gives us the MLflow tracking server, a managed Model Registry, and Model
Serving in one workspace. Databricks Feature Store keeps feature parity between training
and serving so the point-in-time join is not left to notebook code.

## Failure modes handled

* Snowpark warehouse cold-start: the XS warehouse auto-resumes in seconds and the job
  retries the read once on the connector level.
* Model gate failure: task fails, no promotion, no endpoint change.
* Missing prior Production version on first run: the archive loop is a no-op when
  `get_latest_versions` returns empty.

## Not handled here

* Batch inference. This repo is scoring on demand via the endpoint. A separate
  `batch_score` job would read `telco_ml.churn.churn_features_gold` and write scores to a
  Snowflake back-table for the CRM team.
* Feature freshness alerting. Databricks Lakehouse Monitoring covers this in workspaces
  that have it enabled; ours does not, so we rely on the drift report.
