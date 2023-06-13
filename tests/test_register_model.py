"""Test the MLflow registry promotion helper with a fake MlflowClient."""
from unittest.mock import MagicMock, patch

import pytest


def _make_mv(version="1"):
    mv = MagicMock()
    mv.version = version
    return mv


def test_promote_archives_prior_production():
    with patch("src.train.register_model.mlflow.register_model") as reg, patch(
        "src.train.register_model.MlflowClient"
    ) as ClientCls:
        reg.return_value = _make_mv(version="7")

        client = ClientCls.return_value
        prior = MagicMock()
        prior.version = "5"
        client.get_latest_versions.return_value = [prior]

        from src.train.register_model import register_and_transition

        register_and_transition(
            run_id="abc123",
            model_name="telco_churn_xgb",
            target_stage="Production",
            description="promoted from june run",
        )

        client.get_latest_versions.assert_called_once_with(
            "telco_churn_xgb", stages=["Production"]
        )
        archive_call = [
            c for c in client.transition_model_version_stage.call_args_list
            if c.kwargs.get("stage") == "Archived"
        ]
        assert archive_call, "expected the prior production version to be archived"

        # and the new one moved to Production
        prod_calls = [
            c for c in client.transition_model_version_stage.call_args_list
            if c.kwargs.get("stage") == "Production"
        ]
        assert prod_calls
        assert prod_calls[0].kwargs["version"] == "7"


def test_promote_to_none_skips_archiving():
    with patch("src.train.register_model.mlflow.register_model") as reg, patch(
        "src.train.register_model.MlflowClient"
    ) as ClientCls:
        reg.return_value = _make_mv(version="3")
        client = ClientCls.return_value

        from src.train.register_model import register_and_transition

        register_and_transition(
            run_id="abc", model_name="telco_churn_xgb", target_stage="None"
        )
        client.get_latest_versions.assert_not_called()


def test_invalid_stage_rejected():
    from src.train.register_model import register_and_transition

    with pytest.raises(ValueError):
        register_and_transition(
            run_id="abc", model_name="m", target_stage="NotAStage"
        )
