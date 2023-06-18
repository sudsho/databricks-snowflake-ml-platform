variable "databricks_host" {
  type = string
}

variable "databricks_token" {
  type      = string
  sensitive = true
}

variable "snowflake_account" {
  type = string
}

variable "snowflake_admin_user" {
  type = string
}

variable "snowflake_admin_password" {
  type      = string
  sensitive = true
}

variable "env" {
  type    = string
  default = "dev"
}
