# Snowflake setup

Run once per environment, as an account admin.

## Automated (recommended)

```bash
cd terraform
terraform init
terraform apply -var-file=env/prod.tfvars
```

## Manual (if terraform is not an option)

```bash
snowsql -f sql/snowflake_setup.sql
```

This creates:

* Warehouses `ML_WH_XS` (feature build) and `ML_WH_S` (training data pull)
* Database `TELCO` with schemas `RAW`, `FEATURES`, `GOLD`
* Role `ML_ENGINEER` with usage on both warehouses, `SELECT` on `RAW`, `CREATE TABLE` on
  `FEATURES` and `GOLD`
* External stage `TELCO.FEATURES.STG_FEATURE_EXPORT` for optional parquet export

## Service user

Create a service user for the pipeline and grant it `ML_ENGINEER`:

```sql
CREATE USER svc_ml_reader PASSWORD='<generated>' DEFAULT_ROLE=ML_ENGINEER;
GRANT ROLE ML_ENGINEER TO USER svc_ml_reader;
```

Store the password in the Databricks secret scope `snowflake-telco` under key
`svc_password`.

## Data expectations

The pipeline expects these raw tables to be populated by upstream ETL:

* `TELCO.RAW.CUSTOMER` (one row per customer, current state)
* `TELCO.RAW.BILLING` (one row per customer per bill month)
* `TELCO.RAW.USAGE` (one row per customer per usage month)
* `TELCO.RAW.COMPLAINT` (one row per complaint event)

Schemas are in `sql/snowflake_setup.sql`. If your upstream tables differ, adjust the
column names in `src/features/snowpark_features.py` rather than renaming in Snowflake.
