"""The rollout must authenticate MLflow as the compute identity, like training does.

A rollout of thousands of steps logs metrics throughout, so a submitter-scoped token that
expires partway (e.g. a time-limited PIM role) would fail it with a 403 mid-run.
"""

import os
import sys

import pytest
import torch

import aurora_cs
from components.rollout_aurora_cs import rollout_aurora_cs as rollout


class Stop(Exception):
    pass


def run_until_first_mlflow_request(monkeypatch, on_request):
    def first_request(**kwargs):
        on_request()
        raise Stop

    monkeypatch.setattr(sys, "argv", [
        "r", "--initial-condition", "x", "--forcing-trajectory", "y", "--model-id", "m/1",
        "--num-steps", "1", "--prefix", "p", "--asset-name", "a", "--subscription-id", "s",
        "--resource-group", "g", "--workspace-name", "w",
    ])
    monkeypatch.setattr(rollout.mlflow.artifacts, "download_artifacts", first_request)
    with pytest.raises(Stop):
        rollout.main()


def test_rollout_and_training_share_one_implementation():
    from components.train_aurora_cs import train_aurora_cs as training

    assert rollout.configure_mlflow_auth is aurora_cs.configure_mlflow_auth
    assert training.configure_mlflow_auth is aurora_cs.configure_mlflow_auth


def test_auth_is_configured_before_the_first_mlflow_request(monkeypatch):
    calls = []
    monkeypatch.setattr(rollout, "configure_mlflow_auth", lambda: calls.append("auth"))
    run_until_first_mlflow_request(monkeypatch, lambda: calls.append("mlflow"))
    assert calls == ["auth", "mlflow"]


def test_the_submitter_token_is_gone_by_the_first_mlflow_request_on_azure_ml(monkeypatch):
    monkeypatch.setenv("AZUREML_RUN_ID", "job")
    monkeypatch.setenv("DEFAULT_IDENTITY_CLIENT_ID", "compute-identity")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "submitter-token")
    seen = {}
    run_until_first_mlflow_request(
        monkeypatch,
        lambda: seen.update(token=os.environ.get("MLFLOW_TRACKING_TOKEN"), client=os.environ.get("AZURE_CLIENT_ID")),
    )
    assert seen == {"token": None, "client": "compute-identity"}


def make_trajectory(names, steps=3):
    values = torch.arange(steps * len(names), dtype=torch.float32).reshape(steps, len(names))
    mask = torch.ones(steps, len(names), dtype=torch.bool)
    mask[1, -1] = False
    return {"names": list(names), "values": values, "mask": mask}


def test_select_forcing_follows_the_models_order():
    values, mask = rollout.select_forcing(make_trajectory(["co2", "sst"]), ("sst", "co2"), 3)

    assert values.tolist() == [[1.0, 0.0], [3.0, 2.0], [5.0, 4.0]]
    assert mask.tolist() == [[True, True], [False, True], [True, True]]


def test_select_forcing_ignores_columns_the_model_does_not_use():
    values, mask = rollout.select_forcing(make_trajectory(["co2", "sst"]), ("co2",), 3)

    assert values.shape == mask.shape == (3, 1)
    assert values[:, 0].tolist() == [0.0, 2.0, 4.0]


def test_select_forcing_rejects_a_missing_forcing():
    with pytest.raises(ValueError, match="missing: \\['sst'\\]"):
        rollout.select_forcing(make_trajectory(["co2"]), ("co2", "sst"), 3)


def test_select_forcing_rejects_a_trajectory_shorter_than_the_rollout():
    with pytest.raises(ValueError, match="needs at least one step"):
        rollout.select_forcing(make_trajectory(["co2"], steps=2), ("co2",), 3)
