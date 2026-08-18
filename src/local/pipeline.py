"""
Offline synthetic data + pandas feature engineering that mirrors the Snowpark build.

The production path reads four raw tables from Snowflake (CUSTOMER, BILLING, USAGE,
COMPLAINT) and aggregates them with Snowpark (see src/features/snowpark_features.py).
Here we synthesize those same four raw tables as pandas frames and reproduce the exact
same aggregations, joins, null-fills, one-hot encodings, and ratios in plain pandas so
the pipeline runs with no warehouse.

The output frame has the identical column set the Snowpark build produces (uppercase
names), which the trainer then lower-cases. That keeps the local and cloud paths feeding
byte-compatible schemas into training.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from src.features.snowpark_features import (
    CONTRACT_TYPES,
    PAYMENT_METHODS,
    FeatureBuildConfig,
)


@dataclass
class SyntheticConfig:
    n_customers: int = 6000
    lookback_months: int = 6
    seed: int = 7
    as_of: str = "2023-06-01"


def make_synthetic_raw(cfg: SyntheticConfig) -> Dict[str, pd.DataFrame]:
    """Generate the four raw tables the Snowpark build consumes.

    Returns a dict with keys CUSTOMER, BILLING, USAGE, COMPLAINT. Monthly billing and
    usage rows are emitted per customer over the lookback window so the downstream
    aggregation genuinely mirrors the warehouse group-bys rather than fabricating the
    aggregates directly.
    """
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_customers
    as_of = pd.Timestamp(cfg.as_of)
    months = pd.date_range(
        end=as_of - pd.offsets.MonthBegin(1),
        periods=cfg.lookback_months,
        freq="MS",
    )

    cust_ids = np.array([f"C{i:07d}" for i in range(n)])
    contract = rng.choice(CONTRACT_TYPES, size=n, p=[0.55, 0.25, 0.20])
    payment = rng.choice(PAYMENT_METHODS, size=n, p=[0.30, 0.25, 0.20, 0.25])
    tenure = rng.integers(1, 72, size=n)

    # Latent per-customer propensities that drive both usage and, later, churn.
    charge_level = rng.normal(70, 22, size=n).clip(18, 190)
    late_prone = rng.beta(1.5, 6.0, size=n)  # fraction of months paid late
    complaint_rate = rng.gamma(1.2, 0.35, size=n)  # complaints per lookback window

    customer = pd.DataFrame(
        {
            "CUSTOMER_ID": cust_ids,
            "TENURE_MONTHS": tenure,
            "CONTRACT_TYPE": contract,
            "PAYMENT_METHOD": payment,
            "PAPERLESS_BILLING": rng.integers(0, 2, size=n),
            "SENIOR_CITIZEN": rng.integers(0, 2, size=n),
            "PARTNER": rng.integers(0, 2, size=n),
            "DEPENDENTS": rng.integers(0, 2, size=n),
        }
    )

    # BILLING: one row per customer per active month in the window.
    bill_rows = []
    active_months = np.minimum(tenure, cfg.lookback_months)
    for i in range(n):
        k = int(max(active_months[i], 1))
        mm = months[-k:]
        charge = rng.normal(charge_level[i], 4.0, size=k).clip(10, 250)
        late = (rng.random(k) < late_prone[i]).astype(int)
        bill_rows.append(
            pd.DataFrame(
                {
                    "CUSTOMER_ID": cust_ids[i],
                    "BILL_MONTH": mm,
                    "MONTHLY_CHARGE": charge,
                    "TOTAL_CHARGE": charge,
                    "LATE_PAYMENT_FLAG": late.astype(bool),
                }
            )
        )
    billing = pd.concat(bill_rows, ignore_index=True)

    # USAGE: one row per customer per active month.
    data_level = rng.normal(14, 7, size=n).clip(0, 70)
    voice_level = rng.normal(200, 90, size=n).clip(0, 800)
    usage_rows = []
    for i in range(n):
        k = int(max(active_months[i], 1))
        mm = months[-k:]
        usage_rows.append(
            pd.DataFrame(
                {
                    "CUSTOMER_ID": cust_ids[i],
                    "USAGE_MONTH": mm,
                    "DATA_GB": rng.normal(data_level[i], 3, size=k).clip(0, 120),
                    "VOICE_MIN": rng.normal(voice_level[i], 40, size=k).clip(0, 1200),
                    "SMS_COUNT": rng.normal(60, 30, size=k).clip(0, 400),
                    "ROAMING_MIN": rng.integers(0, 60, size=k),
                }
            )
        )
    usage = pd.concat(usage_rows, ignore_index=True)

    # COMPLAINT: variable number of rows per customer.
    comp_rows = []
    n_complaints = rng.poisson(complaint_rate)
    for i in range(n):
        c = int(n_complaints[i])
        if c == 0:
            continue
        offsets = rng.integers(0, cfg.lookback_months * 30, size=c)
        dates = as_of - pd.to_timedelta(offsets, unit="D")
        comp_rows.append(
            pd.DataFrame(
                {
                    "CUSTOMER_ID": cust_ids[i],
                    "COMPLAINT_DATE": dates,
                    "RESOLVED_FLAG": rng.random(c) < 0.6,
                }
            )
        )
    complaint = (
        pd.concat(comp_rows, ignore_index=True)
        if comp_rows
        else pd.DataFrame(
            columns=["CUSTOMER_ID", "COMPLAINT_DATE", "RESOLVED_FLAG"]
        )
    )

    return {
        "CUSTOMER": customer,
        "BILLING": billing,
        "USAGE": usage,
        "COMPLAINT": complaint,
    }


def _one_hot(df: pd.DataFrame, column: str, categories) -> pd.DataFrame:
    for cat in categories:
        df[f"{column}_{cat}"] = (df[column] == cat).astype(int)
    return df


def build_features_pandas(
    raw: Dict[str, pd.DataFrame],
    fcfg: FeatureBuildConfig | None = None,
) -> pd.DataFrame:
    """Pandas mirror of src.features.snowpark_features.build_customer_features.

    Same aggregations, same left joins onto the customer base, same null fills, same
    one-hot columns, same ratio features, same dropped raw string columns.
    """
    fcfg = fcfg or FeatureBuildConfig()

    base = raw["CUSTOMER"].copy()

    billing = raw["BILLING"]
    bill_agg = (
        billing.assign(LATE_PAYMENT_FLAG=billing["LATE_PAYMENT_FLAG"].astype(int))
        .groupby("CUSTOMER_ID")
        .agg(
            AVG_MONTHLY_CHARGE=("MONTHLY_CHARGE", "mean"),
            STD_MONTHLY_CHARGE=("MONTHLY_CHARGE", "std"),
            SUM_TOTAL_CHARGE=("TOTAL_CHARGE", "sum"),
            LATE_PAYMENT_COUNT=("LATE_PAYMENT_FLAG", "sum"),
            BILL_MONTHS_ACTIVE=("MONTHLY_CHARGE", "count"),
        )
        .reset_index()
    )

    usage = raw["USAGE"]
    usage_agg = (
        usage.groupby("CUSTOMER_ID")
        .agg(
            AVG_DATA_GB=("DATA_GB", "mean"),
            MAX_DATA_GB=("DATA_GB", "max"),
            AVG_VOICE_MIN=("VOICE_MIN", "mean"),
            AVG_SMS_COUNT=("SMS_COUNT", "mean"),
            SUM_ROAMING_MIN=("ROAMING_MIN", "sum"),
            USAGE_MONTHS_ACTIVE=("USAGE_MONTH", "nunique"),
        )
        .reset_index()
    )

    comp = raw["COMPLAINT"]
    if len(comp):
        comp_agg = (
            comp.assign(UNRESOLVED=(~comp["RESOLVED_FLAG"]).astype(int))
            .groupby("CUSTOMER_ID")
            .agg(
                COMPLAINT_COUNT=("COMPLAINT_DATE", "count"),
                UNRESOLVED_COUNT=("UNRESOLVED", "sum"),
            )
            .reset_index()
        )
    else:
        comp_agg = pd.DataFrame(
            columns=["CUSTOMER_ID", "COMPLAINT_COUNT", "UNRESOLVED_COUNT"]
        )

    out = (
        base.merge(bill_agg, on="CUSTOMER_ID", how="left")
        .merge(usage_agg, on="CUSTOMER_ID", how="left")
        .merge(comp_agg, on="CUSTOMER_ID", how="left")
    )

    fill = {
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
    out = out.fillna(fill)

    out = _one_hot(out, "CONTRACT_TYPE", CONTRACT_TYPES)
    out = _one_hot(out, "PAYMENT_METHOD", PAYMENT_METHODS)

    # ratios (mirror add_ratios)
    bma = out["BILL_MONTHS_ACTIVE"].replace(0, np.nan)
    ten = out["TENURE_MONTHS"].replace(0, np.nan)
    cc = out["COMPLAINT_COUNT"].replace(0, np.nan)
    vm = out["AVG_VOICE_MIN"].replace(0, np.nan)
    out["LATE_PAYMENT_RATIO"] = (out["LATE_PAYMENT_COUNT"] / bma).fillna(0.0)
    out["CHARGE_PER_TENURE"] = (out["SUM_TOTAL_CHARGE"] / ten).fillna(0.0)
    out["COMPLAINT_RATE_PER_MONTH"] = (out["COMPLAINT_COUNT"] / ten).fillna(0.0)
    out["UNRESOLVED_COMPLAINT_RATIO"] = (out["UNRESOLVED_COUNT"] / cc).fillna(0.0)
    out["ROAMING_PER_VOICE_MIN"] = (out["SUM_ROAMING_MIN"] / vm).fillna(0.0)

    out = out.drop(columns=["CONTRACT_TYPE", "PAYMENT_METHOD"])
    return out


def attach_churn_label(features: pd.DataFrame, cfg: SyntheticConfig) -> pd.DataFrame:
    """Draw a churn label from a logit over the engineered features.

    Building the label from the same features the model sees guarantees a genuine,
    learnable signal so the offline smoke reports a realistic AUC rather than noise.
    """
    rng = np.random.default_rng(cfg.seed + 101)
    out = features.copy()
    logit = (
        -2.0
        + 3.5 * out["LATE_PAYMENT_RATIO"]
        + 0.9 * out["COMPLAINT_RATE_PER_MONTH"]
        + 0.6 * out["UNRESOLVED_COMPLAINT_RATIO"]
        + 1.3 * out["CONTRACT_TYPE_MONTH_TO_MONTH"]
        - 0.7 * out["CONTRACT_TYPE_TWO_YEAR"]
        - 0.045 * out["TENURE_MONTHS"]
        + 0.012 * (out["AVG_MONTHLY_CHARGE"] - 70.0)
        + 0.5 * out["PAPERLESS_BILLING"]
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    out["CHURN_LABEL"] = (rng.random(len(out)) < p).astype(int)
    return out


def build_local_training_frame(cfg: SyntheticConfig | None = None) -> pd.DataFrame:
    """End-to-end offline frame: synthetic raw -> pandas features -> churn label."""
    cfg = cfg or SyntheticConfig()
    raw = make_synthetic_raw(cfg)
    feats = build_features_pandas(raw)
    return attach_churn_label(feats, cfg)
