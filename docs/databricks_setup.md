# Databricks setup

## Workspace prerequisites

* Databricks Runtime 13.x (LTS if available)
* Unity Catalog enabled (used for the `telco_ml` catalog)
* Model Serving enabled in the workspace
* MLflow (bundled with the workspace) with the Model Registry
* A service principal or PAT for the pipeline

## Secrets

Create a secret scope for Snowflake credentials:

```bash
databricks secrets create-scope --scope snowflake-telco
databricks secrets put --scope snowflake-telco --key svc_password
```

Cluster init or the notebook should read these:

```python
import os
os.environ['SNOWFLAKE_PASSWORD'] = dbutils.secrets.get('snowflake-telco', 'svc_password')
```

## Import the repo

Add this repo as a Databricks Repo under `/Repos/svc_ml/databricks-snowflake-ml-platform`.
The workflow yaml references notebook paths under that repo.

## Deploy the workflow

Convert `workflows/databricks_workflow.yaml` into a Databricks Asset Bundle
(`databricks.yml`) if not already present, then:

```bash
databricks bundle validate --target prod
databricks bundle deploy --target prod
databricks bundle run churn_platform_pipeline --target prod
```

## Enable inference logging

The Model Serving endpoint config here does not enable payload logging by default (it was
still gated in early June 2023). To enable it once the workspace has the feature:

```python
w.serving_endpoints.update_config(
    name='churn-scoring-prod',
    served_models=[...],
    auto_capture_config={
        'catalog_name': 'telco_ml',
        'schema_name': 'churn',
        'table_name_prefix': 'inference_log',
        'enabled': True,
    },
)
```
