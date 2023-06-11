"""
Smoke-test a deployed Databricks Model Serving endpoint with one sample row.

Reads DATABRICKS_HOST and DATABRICKS_TOKEN from the environment.
"""
from __future__ import annotations

import argparse
import json
import os

import requests


SAMPLE_ROW = {
    "tenure_months": 12,
    "paperless_billing": 1,
    "senior_citizen": 0,
    "partner": 0,
    "dependents": 0,
    "avg_monthly_charge": 84.5,
    "std_monthly_charge": 6.1,
    "sum_total_charge": 1014.0,
    "late_payment_count": 2,
    "bill_months_active": 12,
    "avg_data_gb": 18.4,
    "avg_voice_min": 210,
    "avg_sms_count": 55,
    "sum_roaming_min": 34,
    "complaint_count": 1,
    "unresolved_count": 0,
    "contract_type_MONTH_TO_MONTH": 1,
    "contract_type_ONE_YEAR": 0,
    "contract_type_TWO_YEAR": 0,
    "payment_method_AUTOPAY_BANK": 0,
    "payment_method_AUTOPAY_CARD": 0,
    "payment_method_MAILED_CHECK": 0,
    "payment_method_ELEC_CHECK": 1,
    "late_payment_ratio": 0.166,
    "charge_per_tenure": 84.5,
    "complaint_rate_per_month": 0.083,
    "unresolved_complaint_ratio": 0.0,
    "roaming_per_voice_min": 0.162,
}


def score(endpoint_name: str, rows: list[dict]) -> dict:
    host = os.environ["DATABRICKS_HOST"].rstrip("/")
    token = os.environ["DATABRICKS_TOKEN"]
    url = f"{host}/serving-endpoints/{endpoint_name}/invocations"
    payload = {"dataframe_records": rows}
    r = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        data=json.dumps(payload),
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    resp = score(args.endpoint, [SAMPLE_ROW])
    print(json.dumps(resp, indent=2))


if __name__ == "__main__":
    main()
