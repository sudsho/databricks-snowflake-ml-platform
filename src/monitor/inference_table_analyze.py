"""
Read the Databricks inference table for the churn endpoint and compute drift proxies.

Databricks Model Serving can be configured to log each request/response to a Delta
table (`inference_table` in the endpoint config). This script reads that table and
compares the score distribution and a few key feature distributions between two
windows: reference (older) vs current.

Metrics computed:
  - Population Stability Index (PSI) on the predicted score
  - PSI on selected numeric features
  - Rate of null / missing feature values
  - Volume drop alert (current window has < 50% of reference volume)

The results are written back to a Delta table and printed. Alerting is left to
Databricks SQL alerts or a downstream tool.
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

# pyspark is only needed for the Databricks path (reading the inference Delta table).
# Import it lazily inside the functions that use it so the pure-python helpers here
# (population_stability_index in particular) import and run with no Spark installed.
try:  # pragma: no cover - exercised only when pyspark is present
    from pyspark.sql import SparkSession
except Exception:  # pragma: no cover
    SparkSession = None  # type: ignore

log = logging.getLogger(__name__)


@dataclass
class DriftResult:
    feature: str
    psi: float
    ref_mean: float
    cur_mean: float
    null_rate_ref: float
    null_rate_cur: float


def population_stability_index(
    ref: np.ndarray,
    cur: np.ndarray,
    bins: int = 10,
) -> float:
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    quantiles = np.linspace(0, 1, bins + 1)
    breaks = np.unique(np.quantile(ref, quantiles))
    if len(breaks) < 3:
        return 0.0
    breaks[0], breaks[-1] = -np.inf, np.inf
    ref_hist, _ = np.histogram(ref, bins=breaks)
    cur_hist, _ = np.histogram(cur, bins=breaks)
    ref_pct = ref_hist / max(ref_hist.sum(), 1)
    cur_pct = cur_hist / max(cur_hist.sum(), 1)
    eps = 1e-6
    ref_pct = np.where(ref_pct == 0, eps, ref_pct)
    cur_pct = np.where(cur_pct == 0, eps, cur_pct)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


PSI_WARN = 0.10
PSI_ALERT = 0.25


def analyze(
    spark: SparkSession,
    inference_table: str,
    features: List[str],
    ref_start: str,
    ref_end: str,
    cur_start: str,
    cur_end: str,
) -> pd.DataFrame:
    df = spark.table(inference_table).toPandas()
    df["request_ts"] = pd.to_datetime(df["request_ts"])

    ref = df[(df.request_ts >= ref_start) & (df.request_ts < ref_end)]
    cur = df[(df.request_ts >= cur_start) & (df.request_ts < cur_end)]

    log.info("ref rows=%d, cur rows=%d", len(ref), len(cur))
    if len(cur) < 0.5 * max(len(ref), 1):
        log.warning("volume drop: current window has < 50%% of reference volume")

    rows: list[DriftResult] = []
    rows.append(
        DriftResult(
            feature="prediction",
            psi=population_stability_index(
                ref["prediction"].values.astype(float),
                cur["prediction"].values.astype(float),
            ),
            ref_mean=float(np.nanmean(ref["prediction"])) if len(ref) else float("nan"),
            cur_mean=float(np.nanmean(cur["prediction"])) if len(cur) else float("nan"),
            null_rate_ref=float(ref["prediction"].isna().mean()) if len(ref) else 0.0,
            null_rate_cur=float(cur["prediction"].isna().mean()) if len(cur) else 0.0,
        )
    )

    for feat in features:
        rows.append(
            DriftResult(
                feature=feat,
                psi=population_stability_index(
                    ref[feat].values.astype(float),
                    cur[feat].values.astype(float),
                ),
                ref_mean=float(np.nanmean(ref[feat])) if len(ref) else float("nan"),
                cur_mean=float(np.nanmean(cur[feat])) if len(cur) else float("nan"),
                null_rate_ref=float(ref[feat].isna().mean()) if len(ref) else 0.0,
                null_rate_cur=float(cur[feat].isna().mean()) if len(cur) else 0.0,
            )
        )
    out = pd.DataFrame([r.__dict__ for r in rows])
    out["severity"] = out["psi"].apply(
        lambda p: "alert" if p >= PSI_ALERT else ("warn" if p >= PSI_WARN else "ok")
    )
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--inference-table", required=True)
    p.add_argument("--ref-start", required=True)
    p.add_argument("--ref-end", required=True)
    p.add_argument("--cur-start", required=True)
    p.add_argument("--cur-end", required=True)
    p.add_argument(
        "--features",
        nargs="+",
        default=["avg_monthly_charge", "tenure_months", "complaint_count"],
    )
    p.add_argument("--sink-table", default=None)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if SparkSession is None:
        raise SystemExit(
            "pyspark is not installed; this drift probe reads a Databricks inference "
            "Delta table and needs Spark. Install pyspark or run it on Databricks."
        )
    spark = SparkSession.builder.getOrCreate()
    out = analyze(
        spark,
        args.inference_table,
        args.features,
        args.ref_start,
        args.ref_end,
        args.cur_start,
        args.cur_end,
    )
    print(out.to_string(index=False))
    if args.sink_table:
        spark.createDataFrame(out).write.mode("append").saveAsTable(args.sink_table)


if __name__ == "__main__":
    main()
