resource "snowflake_warehouse" "ml_xs" {
  name           = "ML_WH_XS"
  warehouse_size = "XSMALL"
  auto_suspend   = 60
  auto_resume    = true
  comment        = "ML feature build warehouse"
}

resource "snowflake_warehouse" "ml_s" {
  name           = "ML_WH_S"
  warehouse_size = "SMALL"
  auto_suspend   = 60
  auto_resume    = true
  comment        = "ML training pull warehouse"
}

resource "snowflake_database" "telco" {
  name    = "TELCO"
  comment = "Telco churn source data"
}

resource "snowflake_schema" "raw" {
  database = snowflake_database.telco.name
  name     = "RAW"
}

resource "snowflake_schema" "features" {
  database = snowflake_database.telco.name
  name     = "FEATURES"
}

resource "snowflake_role" "ml_engineer" {
  name    = "ML_ENGINEER"
  comment = "ML platform role, read raw + write features"
}

resource "snowflake_warehouse_grant" "ml_xs_to_engineer" {
  warehouse_name = snowflake_warehouse.ml_xs.name
  privilege      = "USAGE"
  roles          = [snowflake_role.ml_engineer.name]
}

resource "snowflake_database_grant" "usage" {
  database_name = snowflake_database.telco.name
  privilege     = "USAGE"
  roles         = [snowflake_role.ml_engineer.name]
}
