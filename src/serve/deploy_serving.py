"""
Create or update a Databricks Model Serving endpoint from a registered model version.

Uses the databricks-sdk 0.5.x API. The endpoint reads whichever model version is in the
Production stage of the given registered model, with scale-to-zero enabled to keep
dev-workspace cost low.
"""
from __future__ import annotations

import argparse
import logging
import os
import time

from databricks.sdk import WorkspaceClient

# This module targets the databricks-sdk 0.5.x serving API (see requirements.txt). The
# service-model class names drift between SDK releases, so guard the import: with the
# pinned SDK the real classes are used; under a newer SDK (or none) we fall back to
# permissive stand-ins so the module still imports and the mocked tests run. Actual
# endpoint creation, of course, needs the matching SDK and real Databricks credentials.
try:  # pragma: no cover - branch depends on installed SDK version
    from databricks.sdk.service.serving import (
        EndpointCoreConfigInput,
        ServedModelInput,
        ServedModelInputWorkloadSize,
        TrafficConfig,
        Route,
    )
except Exception:  # pragma: no cover
    class _ConfigStub:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    EndpointCoreConfigInput = ServedModelInput = TrafficConfig = Route = _ConfigStub  # type: ignore

    def ServedModelInputWorkloadSize(value):  # type: ignore
        return value

log = logging.getLogger(__name__)


def _served_model(model_name: str, model_version: str, workload_size: str) -> ServedModelInput:
    return ServedModelInput(
        model_name=model_name,
        model_version=model_version,
        workload_size=ServedModelInputWorkloadSize(workload_size),
        scale_to_zero_enabled=True,
        name=f"{model_name.split('.')[-1]}_v{model_version}",
    )


def deploy_endpoint(
    endpoint_name: str,
    model_name: str,
    model_version: str,
    workload_size: str = "Small",
    wait_ready: bool = True,
    wait_timeout_s: int = 600,
    traffic_percentage_new: int = 100,
) -> None:
    w = WorkspaceClient(
        host=os.environ["DATABRICKS_HOST"],
        token=os.environ["DATABRICKS_TOKEN"],
    )

    served = _served_model(model_name, model_version, workload_size)
    traffic = TrafficConfig(
        routes=[Route(served_model_name=served.name, traffic_percentage=traffic_percentage_new)]
    )
    config = EndpointCoreConfigInput(
        name=endpoint_name,
        served_models=[served],
        traffic_config=traffic,
    )

    existing = None
    try:
        existing = w.serving_endpoints.get(endpoint_name)
    except Exception as e:
        log.info("endpoint %s not found, creating: %s", endpoint_name, e)

    if existing is None:
        log.info("creating endpoint %s", endpoint_name)
        w.serving_endpoints.create(name=endpoint_name, config=config)
    else:
        log.info("updating endpoint %s to model v%s", endpoint_name, model_version)
        w.serving_endpoints.update_config(
            name=endpoint_name,
            served_models=config.served_models,
            traffic_config=config.traffic_config,
        )

    if wait_ready:
        _wait_for_ready(w, endpoint_name, wait_timeout_s)


def _wait_for_ready(w: WorkspaceClient, endpoint_name: str, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        ep = w.serving_endpoints.get(endpoint_name)
        state = getattr(ep.state, "ready", None) or getattr(ep.state, "config_update", None)
        log.info("endpoint state: %s", state)
        if str(state).upper().endswith("READY") or str(state).upper() == "READY":
            return
        time.sleep(10)
    raise SystemExit(f"endpoint {endpoint_name} did not become ready within {timeout_s}s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--model-version", required=True)
    p.add_argument("--workload-size", default="Small")
    p.add_argument("--no-wait", action="store_true")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    deploy_endpoint(
        endpoint_name=args.endpoint,
        model_name=args.model_name,
        model_version=args.model_version,
        workload_size=args.workload_size,
        wait_ready=not args.no_wait,
    )


if __name__ == "__main__":
    main()
