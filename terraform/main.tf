terraform {
  required_version = ">= 1.4.0"

  required_providers {
    databricks = {
      source  = "databricks/databricks"
      version = "~> 1.19"
    }
    snowflake = {
      source  = "Snowflake-Labs/snowflake"
      version = "~> 0.66"
    }
  }
}

provider "databricks" {
  host  = var.databricks_host
  token = var.databricks_token
}

provider "snowflake" {
  account  = var.snowflake_account
  username = var.snowflake_admin_user
  password = var.snowflake_admin_password
  role     = "ACCOUNTADMIN"
}
