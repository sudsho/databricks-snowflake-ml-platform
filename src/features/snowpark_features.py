"""
Snowpark feature transformations for the telco churn model.

The functions here take a snowflake.snowpark.Session and return DataFrames that stay
inside Snowflake until the caller writes them out. Nothing here pulls the data to the
driver; everything pushes down to the warehouse.

Usage on Databricks:

    from snowflake.snowpark import Session
    from src.features.snowpark_features import build_customer_features

    session = Session.builder.configs(sf_connection_params()).create()
    features = build_customer_features(session, as_of="2023-06-01")
    features.write.mode("overwrite").save_as_table("TELCO.FEATURES.CUSTOMER_FEATURES")

The build is idempotent: rerunning with the same `as_of` produces the same output.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

# The Snowpark SDK only needs to be importable when actually talking to Snowflake.
# Guard the import so this module (and the tests that patch `F`) load with no
# snowflake-snowpark-python installed and with no credentials present. The local
# pandas mirror in src/local/pipeline.py reproduces these transforms offline.
try:  # pragma: no cover - exercised only when snowpark is installed
    from snowflake.snowpark import DataFrame, Session
    from snowflake.snowpark import functions as F
except Exception:  # pragma: no cover
    DataFrame = object  # type: ignore
    Session = object  # type: ignore
    F = None  # type: ignore


CONTRACT_TYPES = ["MONTH_TO_MONTH", "ONE_YEAR", "TWO_YEAR"]
PAYMENT_METHODS = ["AUTOPAY_BANK", "AUTOPAY_CARD", "MAILED_CHECK", "ELEC_CHECK"]


@dataclass
class FeatureBuildConfig:
    database: str = "TELCO"
    raw_schema: str = "RAW"
    feature_schema: str = "FEATURES"
    lookback_months: int = 6


def _t(cfg: FeatureBuildConfig, name: str) -> str:
    return f"{cfg.database}.{cfg.raw_schema}.{name}"


def customer_base(session: Session, cfg: FeatureBuildConfig) -> DataFrame:
    df = session.table(_t(cfg, "CUSTOMER"))
    return df.select(
        F.col("CUSTOMER_ID"),
        F.col("TENURE_MONTHS"),
        F.col("CONTRACT_TYPE"),
        F.col("PAYMENT_METHOD"),
        F.col("PAPERLESS_BILLING").cast("INT").alias("PAPERLESS_BILLING"),
        F.col("SENIOR_CITIZEN").cast("INT").alias("SENIOR_CITIZEN"),
        F.col("PARTNER").cast("INT").alias("PARTNER"),
        F.col("DEPENDENTS").cast("INT").alias("DEPENDENTS"),
        F.col("CHURN_LABEL").cast("INT").alias("CHURN_LABEL"),
    )


def billing_aggregates(session: Session, cfg: FeatureBuildConfig, as_of: str) -> DataFrame:
    df = session.table(_t(cfg, "BILLING")).filter(
        (F.col("BILL_MONTH") < F.to_date(F.lit(as_of)))
        & (F.col("BILL_MONTH") >= F.dateadd("month", F.lit(-cfg.lookback_months), F.to_date(F.lit(as_of))))
    )
    return df.group_by("CUSTOMER_ID").agg(
        F.avg("MONTHLY_CHARGE").alias("AVG_MONTHLY_CHARGE"),
        F.stddev("MONTHLY_CHARGE").alias("STD_MONTHLY_CHARGE"),
        F.sum("TOTAL_CHARGE").alias("SUM_TOTAL_CHARGE"),
        F.sum(F.col("LATE_PAYMENT_FLAG").cast("INT")).alias("LATE_PAYMENT_COUNT"),
        F.count("*").alias("BILL_MONTHS_ACTIVE"),
    )


def usage_aggregates(session: Session, cfg: FeatureBuildConfig, as_of: str) -> DataFrame:
    df = session.table(_t(cfg, "USAGE")).filter(
        (F.col("USAGE_MONTH") < F.to_date(F.lit(as_of)))
        & (F.col("USAGE_MONTH") >= F.dateadd("month", F.lit(-cfg.lookback_months), F.to_date(F.lit(as_of))))
    )
    return df.group_by("CUSTOMER_ID").agg(
        F.avg("DATA_GB").alias("AVG_DATA_GB"),
        F.max("DATA_GB").alias("MAX_DATA_GB"),
        F.avg("VOICE_MIN").alias("AVG_VOICE_MIN"),
        F.avg("SMS_COUNT").alias("AVG_SMS_COUNT"),
        F.sum("ROAMING_MIN").alias("SUM_ROAMING_MIN"),
        F.count_distinct("USAGE_MONTH").alias("USAGE_MONTHS_ACTIVE"),
    )


def complaint_aggregates(session: Session, cfg: FeatureBuildConfig, as_of: str) -> DataFrame:
    df = session.table(_t(cfg, "COMPLAINT")).filter(
        (F.col("COMPLAINT_DATE") < F.to_date(F.lit(as_of)))
        & (F.col("COMPLAINT_DATE") >= F.dateadd("month", F.lit(-cfg.lookback_months), F.to_date(F.lit(as_of))))
    )
    return df.group_by("CUSTOMER_ID").agg(
        F.count("*").alias("COMPLAINT_COUNT"),
        F.sum(F.iff(F.col("RESOLVED_FLAG"), F.lit(0), F.lit(1))).alias("UNRESOLVED_COUNT"),
    )


def one_hot(df: DataFrame, column: str, categories: List[str]) -> DataFrame:
    out = df
    for cat in categories:
        col_name = f"{column}_{cat}"
        out = out.with_column(col_name, F.iff(F.col(column) == F.lit(cat), F.lit(1), F.lit(0)))
    return out


def add_ratios(df: DataFrame) -> DataFrame:
    """Ratios that empirically help churn models."""
    return (
        df.with_column(
            "LATE_PAYMENT_RATIO",
            F.iff(
                F.col("BILL_MONTHS_ACTIVE") > 0,
                F.col("LATE_PAYMENT_COUNT") / F.col("BILL_MONTHS_ACTIVE"),
                F.lit(0.0),
            ),
        )
        .with_column(
            "CHARGE_PER_TENURE",
            F.iff(
                F.col("TENURE_MONTHS") > 0,
                F.col("SUM_TOTAL_CHARGE") / F.col("TENURE_MONTHS"),
                F.lit(0.0),
            ),
        )
        .with_column(
            "COMPLAINT_RATE_PER_MONTH",
            F.iff(
                F.col("TENURE_MONTHS") > 0,
                F.col("COMPLAINT_COUNT") / F.col("TENURE_MONTHS"),
                F.lit(0.0),
            ),
        )
        .with_column(
            "UNRESOLVED_COMPLAINT_RATIO",
            F.iff(
                F.col("COMPLAINT_COUNT") > 0,
                F.col("UNRESOLVED_COUNT") / F.col("COMPLAINT_COUNT"),
                F.lit(0.0),
            ),
        )
        .with_column(
            "ROAMING_PER_VOICE_MIN",
            F.iff(
                F.col("AVG_VOICE_MIN") > 0,
                F.col("SUM_ROAMING_MIN") / F.col("AVG_VOICE_MIN"),
                F.lit(0.0),
            ),
        )
    )


def build_customer_features(
    session: Session,
    as_of: str,
    cfg: FeatureBuildConfig | None = None,
) -> DataFrame:
    """Assemble the full feature frame for `as_of` snapshot date (YYYY-MM-DD)."""
    cfg = cfg or FeatureBuildConfig()

    base = customer_base(session, cfg)
    bill = billing_aggregates(session, cfg, as_of)
    usage = usage_aggregates(session, cfg, as_of)
    comp = complaint_aggregates(session, cfg, as_of)

    out = (
        base.join(bill, on="CUSTOMER_ID", how="left")
        .join(usage, on="CUSTOMER_ID", how="left")
        .join(comp, on="CUSTOMER_ID", how="left")
        .na.fill(
            {
                "AVG_MONTHLY_CHARGE": 0.0,
                "STD_MONTHLY_CHARGE": 0.0,
                "SUM_TOTAL_CHARGE": 0.0,
                "LATE_PAYMENT_COUNT": 0,
                "BILL_MONTHS_ACTIVE": 0,
                "AVG_DATA_GB": 0.0,
                "MAX_DATA_GB": 0.0,
                "AVG_VOICE_MIN": 0.0,
                "AVG_SMS_COUNT": 0.0,
                "SUM_ROAMING_MIN": 0.0,
                "USAGE_MONTHS_ACTIVE": 0,
                "COMPLAINT_COUNT": 0,
                "UNRESOLVED_COUNT": 0,
            }
        )
    )

    out = one_hot(out, "CONTRACT_TYPE", CONTRACT_TYPES)
    out = one_hot(out, "PAYMENT_METHOD", PAYMENT_METHODS)
    out = add_ratios(out)

    # drop the raw string columns, one-hot encodings replace them
    out = out.drop("CONTRACT_TYPE", "PAYMENT_METHOD")
    return out


def sf_connection_params() -> dict:
    import os
    return {
        "account": os.environ["SNOWFLAKE_ACCOUNT"],
        "user": os.environ["SNOWFLAKE_USER"],
        "password": os.environ["SNOWFLAKE_PASSWORD"],
        "role": os.environ["SNOWFLAKE_ROLE"],
        "warehouse": os.environ["SNOWFLAKE_WAREHOUSE"],
        "database": os.environ["SNOWFLAKE_DATABASE"],
        "schema": os.environ["SNOWFLAKE_SCHEMA"],
    }
