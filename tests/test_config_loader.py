import os
import textwrap
from pathlib import Path


def test_config_extends_merges(tmp_path):
    parent = tmp_path / "default.yaml"
    parent.write_text(
        textwrap.dedent(
            """
            project: telco_churn
            xgb:
              n_estimators: 400
              max_depth: 6
            metrics:
              primary: roc_auc
              minimum_gate: 0.7
            """
        )
    )
    child = tmp_path / "prod.yaml"
    child.write_text(
        textwrap.dedent(
            """
            extends: default.yaml
            xgb:
              n_estimators: 600
            metrics:
              minimum_gate: 0.8
            """
        )
    )

    from src.train.train_churn import load_config

    cfg = load_config(str(child))
    assert cfg["project"] == "telco_churn"
    assert cfg["xgb"]["n_estimators"] == 600
    assert cfg["xgb"]["max_depth"] == 6
    assert cfg["metrics"]["primary"] == "roc_auc"
    assert cfg["metrics"]["minimum_gate"] == 0.8
