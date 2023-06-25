"""
Write the Snowpark-built feature frame to a Databricks Feature Store table.

We pull the Snowpark DataFrame across as a Spark DataFrame on the Databricks side using
the Snowflake connector, then upsert into a Feature Store table keyed by CUSTOMER_ID.

Runs as a Databricks job task.
"""
from __future__ import annotations

import argparse
import logging
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

log = logging.getLogger(__name__)


def read_from_snowflake(spark: SparkSession, source_table: str) -> "pyspark.sql.DataFrame":
    options = {
        "sfURL": f"{os.environ['SNOWFLAKE_ACCOUNT']}.snowflakecomputing.com",
        "sfUser": os.environ["SNOWFLAKE_USER"],
        "sfPassword": os.environ["SNOWFLAKE_PASSWORD"],
        "sfDatabase": os.environ["SNOWFLAKE_DATABASE"],
        "sfSchema": "FEATURES",
        "sfWarehouse": os.environ["SNOWFLAKE_WAREHOUSE"],
        "sfRole": os.environ["SNOWFLAKE_ROLE"],
    }
    return (
        spark.read.format("snowflake")
        .options(**options)
        .option("dbtable", source_table)
        .load()
    )


def register_feature_table(
    spark: SparkSession,
    catalog: str,
    schema: str,
    table: str,
    source_snowflake_table: str,
    primary_keys: list[str] | None = None,
) -> None:
    from databricks.feature_store import FeatureStoreClient

    primary_keys = primary_keys or ["CUSTOMER_ID"]
    fq = f"{catalog}.{schema}.{table}"
    log.info("reading from snowflake table %s", source_snowflake_table)
    features = read_from_snowflake(spark, source_snowflake_table)

    # normalize the case to lower snake, feature store default expectation
    features = features.select(
        *[F.col(c).alias(c.lower()) for c in features.columns]
    )

    fs = FeatureStoreClient()

    # data quality gates before we touch the feature store
    row_count = features.count()
    if row_count == 0:
        raise SystemExit("feature build produced zero rows, refusing to write")

    pk = primary_keys[0].lower()
    dupes = (
        features.groupBy(pk).count().filter(F.col("count") > 1).limit(1).count()
    )
    if dupes:
        raise SystemExit(f"duplicate primary keys found in {pk}, refusing to write")

    log.info("feature quality gates passed: %d rows, no dupes", row_count)

    if not spark.catalog.tableExists(fq):
        log.info("creating feature table %s", fq)
        fs.create_table(
            name=fq,
            primary_keys=[k.lower() for k in primary_keys],
            df=features,
            description=(
                "Telco churn features. Rebuilt monthly from TELCO.FEATURES via Snowpark. "
                "Owner: ml-eng@acme.com. Refresh SLA: monthly, first business day."
            ),
            tags={"owner": "ml-eng", "domain": "telco", "refresh": "monthly"},
        )
    else:
        log.info("upserting into %s", fq)
        fs.write_table(name=fq, df=features, mode="merge")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", required=True)
    p.add_argument("--schema", required=True)
    p.add_argument("--table", required=True)
    p.add_argument("--source", required=True, help="snowflake source table, fully qualified")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    register_feature_table(
        spark=spark,
        catalog=args.catalog,
        schema=args.schema,
        table=args.table,
        source_snowflake_table=args.source,
    )


if __name__ == "__main__":
    main()
