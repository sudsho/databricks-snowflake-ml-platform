"""
Batch scoring alternative to the online endpoint.

Reads the Feature Store table, loads the Production model version, and writes scores
back to a Snowflake table `TELCO.GOLD.CHURN_SCORES` for downstream CRM consumption.
Run as an occasional job when the CRM team needs a full refresh, not on the monthly
critical path.
"""
from __future__ import annotations

import argparse
import logging
import os

import mlflow
import pandas as pd
from pyspark.sql import SparkSession

log = logging.getLogger(__name__)


def load_production_model(model_name: str):
    uri = f"models:/{model_name}/Production"
    log.info("loading %s", uri)
    return mlflow.pyfunc.load_model(uri)


def score(
    spark: SparkSession,
    catalog: str,
    schema: str,
    feature_table: str,
    model_name: str,
    id_col: str = "customer_id",
) -> pd.DataFrame:
    from databricks.feature_store import FeatureStoreClient

    fs = FeatureStoreClient()
    features = fs.read_table(name=f"{catalog}.{schema}.{feature_table}").toPandas()

    ids = features[[id_col]].copy()
    X = features.drop(columns=[id_col, "churn_label"], errors="ignore")

    model = load_production_model(model_name)
    ids["churn_score"] = model.predict(X)
    ids["scored_at_utc"] = pd.Timestamp.utcnow()
    return ids


def write_back_to_snowflake(spark: SparkSession, df: pd.DataFrame, target_table: str) -> None:
    sdf = spark.createDataFrame(df)
    options = {
        "sfURL": f"{os.environ['SNOWFLAKE_ACCOUNT']}.snowflakecomputing.com",
        "sfUser": os.environ["SNOWFLAKE_USER"],
        "sfPassword": os.environ["SNOWFLAKE_PASSWORD"],
        "sfDatabase": os.environ["SNOWFLAKE_DATABASE"],
        "sfSchema": "GOLD",
        "sfWarehouse": os.environ["SNOWFLAKE_WAREHOUSE"],
        "sfRole": os.environ["SNOWFLAKE_ROLE"],
    }
    (
        sdf.write.format("snowflake")
        .options(**options)
        .option("dbtable", target_table)
        .mode("overwrite")
        .save()
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", required=True)
    p.add_argument("--schema", required=True)
    p.add_argument("--feature-table", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--sf-target", default="TELCO.GOLD.CHURN_SCORES")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    scored = score(
        spark,
        catalog=args.catalog,
        schema=args.schema,
        feature_table=args.feature_table,
        model_name=args.model_name,
    )
    write_back_to_snowflake(spark, scored, args.sf_target)
    log.info("wrote %d rows to %s", len(scored), args.sf_target)


if __name__ == "__main__":
    main()
