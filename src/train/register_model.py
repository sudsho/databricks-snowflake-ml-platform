"""
Promote an MLflow run's model through the registry: dev -> staging -> production.

Called after `train_churn.py` finishes. The run id is passed via CLI (or picked as the
latest successful run in the configured experiment).

The Databricks-managed MLflow registry supports the stage transitions we use here; the
same code works against a self-hosted OSS MLflow 2.4 registry.
"""
from __future__ import annotations

import argparse
import logging
from typing import Optional

import mlflow
from mlflow.tracking import MlflowClient

log = logging.getLogger(__name__)

VALID_STAGES = {"None", "Staging", "Production", "Archived"}


def register_and_transition(
    run_id: str,
    model_name: str,
    target_stage: str,
    artifact_path: str = "model",
    description: Optional[str] = None,
) -> "mlflow.entities.model_registry.ModelVersion":
    if target_stage not in VALID_STAGES:
        raise ValueError(f"stage must be one of {VALID_STAGES}, got {target_stage!r}")

    client = MlflowClient()
    model_uri = f"runs:/{run_id}/{artifact_path}"

    log.info("registering %s as %s", model_uri, model_name)
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    log.info("registered version %s", mv.version)

    if description:
        client.update_model_version(
            name=model_name, version=mv.version, description=description
        )

    # archive any existing model in the target stage before promoting
    if target_stage in {"Staging", "Production"}:
        for existing in client.get_latest_versions(model_name, stages=[target_stage]):
            log.info(
                "archiving prior %s version %s", target_stage, existing.version
            )
            client.transition_model_version_stage(
                name=model_name,
                version=existing.version,
                stage="Archived",
            )

    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage=target_stage,
        archive_existing_versions=False,
    )
    log.info("moved %s v%s to %s", model_name, mv.version, target_stage)
    return mv


def get_latest_run_id(experiment_name: str) -> str:
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise SystemExit(f"experiment not found: {experiment_name}")
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit("no finished runs")
    return runs[0].info.run_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", required=True)
    p.add_argument("--stage", required=True, choices=sorted(VALID_STAGES))
    p.add_argument("--run-id", default=None)
    p.add_argument("--experiment", default=None, help="fallback when --run-id omitted")
    p.add_argument("--description", default=None)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    run_id = args.run_id or get_latest_run_id(args.experiment)
    register_and_transition(
        run_id=run_id,
        model_name=args.model_name,
        target_stage=args.stage,
        description=args.description,
    )


if __name__ == "__main__":
    main()
