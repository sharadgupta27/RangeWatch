"""MLflow registration goes through the client API, which works on 2.x and 3.x servers."""

from __future__ import annotations

from types import SimpleNamespace

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS

from src.persistence.model_registry import MlflowModelRegistry


def test_every_model_version_is_registered_with_its_run(monkeypatch):
    names, versions = set(), []

    class FakeClient:
        def create_registered_model(self, name):
            if name in names:
                raise MlflowException("exists", error_code=RESOURCE_ALREADY_EXISTS)
            names.add(name)

        def create_model_version(self, name, source, run_id, tags):
            versions.append((name, source, run_id, tags))

    registry = MlflowModelRegistry(None)
    monkeypatch.setattr(registry, "_mlflow", SimpleNamespace(MlflowClient=FakeClient))
    registry._register("sdm_7", "r1", "mlflow-artifacts:/1/r1/artifacts", 1)
    registry._register("sdm_7", "r2", "mlflow-artifacts:/1/r2/artifacts", 2)
    assert versions == [
        ("sdm_7", "mlflow-artifacts:/1/r1/artifacts", "r1", {"model_version": "1"}),
        ("sdm_7", "mlflow-artifacts:/1/r2/artifacts", "r2", {"model_version": "2"}),
    ]
