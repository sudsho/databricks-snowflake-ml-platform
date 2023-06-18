output "databricks_catalog_name" {
  value = databricks_catalog.telco_ml.name
}

output "snowflake_ml_role" {
  value = snowflake_role.ml_engineer.name
}

output "snowflake_warehouses" {
  value = [
    snowflake_warehouse.ml_xs.name,
    snowflake_warehouse.ml_s.name,
  ]
}
