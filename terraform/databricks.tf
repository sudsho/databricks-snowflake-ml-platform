resource "databricks_catalog" "telco_ml" {
  name    = "telco_ml${var.env == "prod" ? "" : "_${var.env}"}"
  comment = "Telco ML catalog: churn features and models"
}

resource "databricks_schema" "churn" {
  catalog_name = databricks_catalog.telco_ml.name
  name         = "churn"
  comment      = "Churn feature store and inference tables"
}

resource "databricks_secret_scope" "snowflake" {
  name = "snowflake-telco"
}

resource "databricks_secret" "sf_password" {
  key          = "svc_password"
  string_value = var.snowflake_admin_password
  scope        = databricks_secret_scope.snowflake.name
}

resource "databricks_registered_model" "churn_xgb" {
  name         = "telco_churn_xgb"
  catalog_name = databricks_catalog.telco_ml.name
  schema_name  = databricks_schema.churn.name
  comment      = "XGBoost telco churn classifier, monthly refresh"
}
