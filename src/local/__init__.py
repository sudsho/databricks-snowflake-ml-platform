"""Local offline path: synthetic telco data + pandas feature mirror of the Snowpark build.

Nothing in this package touches Snowflake, Databricks, or Spark. It exists so the whole
platform (features -> train -> MLflow -> load -> predict) can be run and verified on a
laptop with no cloud credentials, no API keys, and no large downloads.
"""
