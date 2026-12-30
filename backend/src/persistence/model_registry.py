"""MLflow model registry integration: every trained model gets a run, metrics and artifacts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger(__name__)


class ModelRegistry(Protocol):
    def log_model_version(
        self,
        taxon_key: int,
        model_version: int,
        params: dict[str, Any],
        metrics: dict[str, float],
        tags: dict[str, str],
        artifact_paths: list[Path],
    ) -> str | None: ...


class MlflowModelRegistry:
    def __init__(self, tracking_uri: str | None) -> None:
        import mlflow

        self._mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

    def log_model_version(
        self,
        taxon_key: int,
        model_version: int,
        params: dict[str, Any],
        metrics: dict[str, float],
        tags: dict[str, str],
        artifact_paths: list[Path],
    ) -> str | None:
        mlflow = self._mlflow
        mlflow.set_experiment(f"sdm-taxon-{taxon_key}")
        with mlflow.start_run(run_name=f"v{model_version}") as run:
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})  # drop NaN
            mlflow.set_tags(
                {**tags, "taxon_key": str(taxon_key), "model_version": str(model_version)}
            )
            for p in artifact_paths:
                if p.exists():
                    mlflow.log_artifact(str(p))
            run_id = run.info.run_id
            artifact_uri = run.info.artifact_uri
        try:
            self._register(f"sdm_{taxon_key}", run_id, artifact_uri, model_version)
        except Exception as exc:  # registry may be unavailable with a file store
            log.warning("MLflow model registration skipped: %s", exc)
        return run_id

    def _register(self, name: str, run_id: str, artifact_uri: str, model_version: int) -> None:
        """Register the run's artifact directory (which holds model.pkl) as a model version.

        Not `mlflow.register_model`: since MLflow 3 it only accepts models saved with
        `log_model`, and it calls endpoints a 2.x tracking server does not have."""
        from mlflow.exceptions import MlflowException

        client = self._mlflow.MlflowClient()
        try:
            client.create_registered_model(name)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        client.create_model_version(
            name, source=artifact_uri, run_id=run_id, tags={"model_version": str(model_version)}
        )

    def log_backtest_run(
        self,
        experiment: str,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
        tags: dict[str, str],
        artifact_paths: list[Path],
    ) -> str | None:
        """An as-of backtest run in its own experiment: never a model version, never
        registered in the model registry."""
        mlflow = self._mlflow
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})
            mlflow.set_tags(tags)
            for p in artifact_paths:
                if p.exists():
                    mlflow.log_artifact(str(p))
            return str(run.info.run_id)


class NullModelRegistry:
    """Used in tests / when MLflow is intentionally disabled."""

    def __init__(self) -> None:
        self.logged: list[dict[str, Any]] = []
        self.backtests: list[dict[str, Any]] = []

    def log_model_version(
        self,
        taxon_key: int,
        model_version: int,
        params: dict[str, Any],
        metrics: dict[str, float],
        tags: dict[str, str],
        artifact_paths: list[Path],
    ) -> str | None:
        self.logged.append(
            {
                "taxon_key": taxon_key,
                "model_version": model_version,
                "params": params,
                "metrics": metrics,
                "tags": tags,
            }
        )
        return None

    def log_backtest_run(
        self,
        experiment: str,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
        tags: dict[str, str],
        artifact_paths: list[Path],
    ) -> str | None:
        self.backtests.append(
            {
                "experiment": experiment,
                "run_name": run_name,
                "params": params,
                "metrics": metrics,
                "tags": tags,
            }
        )
        return None
