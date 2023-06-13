"""Test the model serving deploy helper against a mocked WorkspaceClient."""
from unittest.mock import MagicMock, patch


def test_create_endpoint_when_not_present():
    with patch("src.serve.deploy_serving.WorkspaceClient") as WC:
        w = WC.return_value
        w.serving_endpoints.get.side_effect = Exception("not found")

        # patch the ready wait so the test does not sleep
        with patch("src.serve.deploy_serving._wait_for_ready"):
            from src.serve.deploy_serving import deploy_endpoint

            deploy_endpoint(
                endpoint_name="churn-scoring-dev",
                model_name="telco_churn_xgb",
                model_version="4",
                wait_ready=True,
            )

        w.serving_endpoints.create.assert_called_once()
        args = w.serving_endpoints.create.call_args
        assert args.kwargs["name"] == "churn-scoring-dev"


def test_update_endpoint_when_present():
    with patch("src.serve.deploy_serving.WorkspaceClient") as WC:
        w = WC.return_value
        w.serving_endpoints.get.return_value = MagicMock()

        with patch("src.serve.deploy_serving._wait_for_ready"):
            from src.serve.deploy_serving import deploy_endpoint

            deploy_endpoint(
                endpoint_name="churn-scoring-prod",
                model_name="telco_churn_xgb",
                model_version="9",
                wait_ready=True,
            )
        w.serving_endpoints.update_config.assert_called_once()
        w.serving_endpoints.create.assert_not_called()


def test_client_smoke_sends_dataframe_records():
    with patch("src.serve.client_smoke.requests.post") as post:
        r = MagicMock()
        r.json.return_value = {"predictions": [0.62]}
        post.return_value = r

        from src.serve.client_smoke import score, SAMPLE_ROW

        out = score("churn-scoring-dev", [SAMPLE_ROW])
        assert out == {"predictions": [0.62]}
        payload = post.call_args.kwargs["data"]
        assert "dataframe_records" in payload
