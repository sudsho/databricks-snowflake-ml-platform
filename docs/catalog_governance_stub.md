# Catalog and governance (stub)

This is a placeholder for the governance write-up that will accompany the model launch
review. It covers Unity Catalog scoping, model registry access, and audit expectations.

## Catalog scoping

* `telco_ml` (Unity Catalog): production catalog. Only the `svc_ml` service principal and
  the `ml_engineers` group have `USE CATALOG` + `USE SCHEMA`.
* `telco_ml_dev`: developers can experiment freely, no external readers.
* Snowflake `TELCO.FEATURES.*` is readable only by the `ML_ENGINEER` role. Analytics team
  reads `TELCO.GOLD.*` (not written by this project).

## Model registry access

* Anyone in the `ml_readers` group can view registered models.
* Only the pipeline service principal can transition a version to `Staging`.
* Only the on-call ML engineer can transition a version to `Production` (manual gate in
  the workflow when we enable it; currently automatic since this is dev-adjacent).

## Audit

* All MLflow runs carry the source git commit sha via `mlflow.set_tag('git_sha', ...)`.
* Model version descriptions include the run date and the run id.
* Databricks audit logs are shipped to the platform observability workspace.

## Open items

* Add sign-off checklist for Production promotion.
* Wire alerts on drift report rows where PSI > 0.2.
* Add data quality checks on `TELCO.FEATURES.CUSTOMER_FEATURES` prior to feature store
  upsert (row count vs prior month, null rate per column, primary key uniqueness).
