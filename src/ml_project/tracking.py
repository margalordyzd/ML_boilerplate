"""Framework-neutral experiment tracking with an optional MLflow backend.

Pipeline code depends on :class:`ExperimentTracker`, so the same calls work for
classical models and LLM applications, and tracking can be disabled without
code changes. MLflow is imported lazily and is only required when enabled.
"""

import importlib
import logging
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Protocol

from ml_project.config import TrackingSettings

logger = logging.getLogger(__name__)

type ParamValue = str | int | float | bool | None

_INSTALL_HINT = (
    "MLflow tracking is enabled but mlflow is not installed. "
    "Install it with `uv sync --extra mlflow` or set ML_PROJECT_MLFLOW_ENABLED=false."
)


class ExperimentTracker(Protocol):
    """Record parameters, metrics, artifacts and models for one run."""

    def log_params(self, params: Mapping[str, ParamValue]) -> None:
        """Record run parameters such as hyperparameters or model names."""
        ...

    def log_metrics(
        self, metrics: Mapping[str, float], step: int | None = None
    ) -> None:
        """Record numeric metrics, optionally at a training or evaluation step."""
        ...

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Attach searchable string tags such as dataset versions."""
        ...

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        """Upload a local file or directory as a run artifact."""
        ...

    def log_dict(self, data: Mapping[str, object], artifact_file: str) -> None:
        """Store a JSON or YAML serializable mapping, such as a configuration."""
        ...

    def log_text(self, text: str, artifact_file: str) -> None:
        """Store text, such as a prompt template or a report."""
        ...

    def log_table(
        self, data: Mapping[str, Sequence[object]], artifact_file: str
    ) -> None:
        """Store column-oriented records, such as per-example evaluation results."""
        ...

    def log_model(
        self,
        model: object,
        *,
        flavor: str,
        name: str,
        registered_model_name: str | None = None,
        **kwargs: object,
    ) -> str | None:
        """Log a model with an MLflow flavor and return its URI when stored."""
        ...


class NullTracker:
    """Discard all tracking calls; used when tracking is disabled."""

    def log_params(self, params: Mapping[str, ParamValue]) -> None:
        """Ignore parameters.

        Args:
            params: Parameters that would be logged.
        """

    def log_metrics(
        self, metrics: Mapping[str, float], step: int | None = None
    ) -> None:
        """Ignore metrics.

        Args:
            metrics: Metrics that would be logged.
            step: Optional step index.
        """

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Ignore tags.

        Args:
            tags: Tags that would be set.
        """

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        """Ignore artifacts.

        Args:
            path: Local artifact path.
            artifact_path: Destination directory within the run.
        """

    def log_dict(self, data: Mapping[str, object], artifact_file: str) -> None:
        """Ignore dictionaries.

        Args:
            data: Mapping that would be stored.
            artifact_file: Destination file within the run.
        """

    def log_text(self, text: str, artifact_file: str) -> None:
        """Ignore text.

        Args:
            text: Text that would be stored.
            artifact_file: Destination file within the run.
        """

    def log_table(
        self, data: Mapping[str, Sequence[object]], artifact_file: str
    ) -> None:
        """Ignore tables.

        Args:
            data: Column-oriented records that would be stored.
            artifact_file: Destination JSON file within the run.
        """

    def log_model(
        self,
        model: object,
        *,
        flavor: str,
        name: str,
        registered_model_name: str | None = None,
        **kwargs: object,
    ) -> str | None:
        """Ignore models.

        Args:
            model: Model object or models-from-code path.
            flavor: MLflow flavor module name.
            name: Model name within the run.
            registered_model_name: Optional registry name.
            **kwargs: Flavor-specific options.

        Returns:
            Always ``None`` because nothing is stored.
        """
        return None


class MlflowTracker:
    """Forward tracking calls to the active MLflow run."""

    def __init__(self, mlflow: ModuleType) -> None:
        """Bind the tracker to an imported MLflow module.

        Args:
            mlflow: The ``mlflow`` module with an active run.
        """
        self._mlflow = mlflow

    def log_params(self, params: Mapping[str, ParamValue]) -> None:
        """Log parameters to the active run.

        Args:
            params: Parameter names and values.
        """
        self._mlflow.log_params(dict(params))

    def log_metrics(
        self, metrics: Mapping[str, float], step: int | None = None
    ) -> None:
        """Log metrics to the active run.

        Args:
            metrics: Metric names and values.
            step: Optional step index for learning curves.
        """
        self._mlflow.log_metrics(dict(metrics), step=step)

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Set tags on the active run.

        Args:
            tags: Tag names and values.
        """
        self._mlflow.set_tags(dict(tags))

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        """Log a file or directory to the active run.

        Args:
            path: Local file or directory.
            artifact_path: Destination directory within the run.
        """
        if path.is_dir():
            self._mlflow.log_artifacts(str(path), artifact_path=artifact_path)
        else:
            self._mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_dict(self, data: Mapping[str, object], artifact_file: str) -> None:
        """Log a mapping as a JSON or YAML artifact.

        Args:
            data: Serializable mapping.
            artifact_file: Destination file, ending in ``.json`` or ``.yaml``.
        """
        self._mlflow.log_dict(dict(data), artifact_file)

    def log_text(self, text: str, artifact_file: str) -> None:
        """Log text as an artifact.

        Args:
            text: Text content.
            artifact_file: Destination file within the run.
        """
        self._mlflow.log_text(text, artifact_file)

    def log_table(
        self, data: Mapping[str, Sequence[object]], artifact_file: str
    ) -> None:
        """Log column-oriented records as a table artifact.

        Args:
            data: Column names mapped to equal-length value sequences.
            artifact_file: Destination ``.json`` file within the run.
        """
        self._mlflow.log_table(
            {key: list(value) for key, value in data.items()}, artifact_file
        )

    def log_model(
        self,
        model: object,
        *,
        flavor: str,
        name: str,
        registered_model_name: str | None = None,
        **kwargs: object,
    ) -> str | None:
        """Log a model through ``mlflow.<flavor>.log_model``.

        Args:
            model: Fitted model, chain or pipeline. For ``pyfunc`` this is a
                ``PythonModel`` instance or a models-from-code file path.
            flavor: MLflow flavor module, for example ``sklearn``, ``xgboost``,
                ``pytorch``, ``transformers``, ``langchain`` or ``pyfunc``.
            name: Model name within the run.
            registered_model_name: Register a new version under this name.
            **kwargs: Flavor-specific options such as ``signature`` or
                ``input_example``.

        Returns:
            The logged model URI.

        Raises:
            ValueError: If the flavor module does not provide ``log_model``.
        """
        module = _import_flavor(flavor)
        log_model = getattr(module, "log_model", None)
        if log_model is None:
            raise ValueError(f"MLflow flavor {flavor!r} does not support log_model")
        if flavor == "pyfunc":
            info = log_model(
                name=name,
                python_model=model,
                registered_model_name=registered_model_name,
                **kwargs,
            )
        else:
            info = log_model(
                model, name=name, registered_model_name=registered_model_name, **kwargs
            )
        return info.model_uri


def _import_mlflow() -> ModuleType:
    """Import MLflow or explain how to install it.

    Returns:
        The ``mlflow`` module.

    Raises:
        RuntimeError: If MLflow is not installed.
    """
    try:
        return importlib.import_module("mlflow")
    except ModuleNotFoundError as error:
        raise RuntimeError(_INSTALL_HINT) from error


def _import_flavor(flavor: str) -> ModuleType:
    """Import an MLflow flavor module such as ``mlflow.sklearn``.

    Args:
        flavor: Flavor module name.

    Returns:
        The flavor module.

    Raises:
        ValueError: If the flavor does not exist in the installed MLflow.
        ModuleNotFoundError: If the flavor's modelling library is not installed.
    """
    _import_mlflow()
    module_name = f"mlflow.{flavor}"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        raise ValueError(f"unknown MLflow flavor {flavor!r}") from error


def configure_mlflow(settings: TrackingSettings) -> bool:
    """Apply MLflow URIs, the experiment and autologging from settings.

    Call this once at process start-up. It is also sufficient for LLM tracing
    without runs, because traces are recorded against the active experiment.

    Args:
        settings: Tracking configuration.

    Returns:
        ``True`` if MLflow was configured, ``False`` if tracking is disabled.

    Raises:
        RuntimeError: If tracking is enabled but MLflow is not installed.
        ValueError: If an autolog flavor is unknown or has no ``autolog``.
    """
    if not settings.enabled:
        return False
    mlflow = _import_mlflow()
    if settings.tracking_uri is not None:
        mlflow.set_tracking_uri(settings.tracking_uri)
    if settings.registry_uri is not None:
        mlflow.set_registry_uri(settings.registry_uri)
    mlflow.set_experiment(settings.experiment_name)
    for flavor in settings.autolog:
        module = mlflow if flavor == "all" else _import_flavor(flavor)
        autolog = getattr(module, "autolog", None)
        if autolog is None:
            raise ValueError(f"MLflow flavor {flavor!r} does not support autolog")
        autolog()
    logger.info("MLflow tracking enabled for experiment %r.", settings.experiment_name)
    return True


@contextmanager
def tracking_run(
    settings: TrackingSettings,
    *,
    run_name: str | None = None,
    tags: Mapping[str, str] | None = None,
    nested: bool = False,
) -> Generator[ExperimentTracker]:
    """Open a tracked run, or a no-op run when tracking is disabled.

    Args:
        settings: Tracking configuration.
        run_name: Optional human-readable run name.
        tags: Initial run tags, for example data or prompt versions.
        nested: Create a child run of the active run, for example per trial.

    Yields:
        A tracker bound to the run.
    """
    if not configure_mlflow(settings):
        yield NullTracker()
        return
    mlflow = _import_mlflow()
    with mlflow.start_run(run_name=run_name, tags=dict(tags or {}), nested=nested):
        yield MlflowTracker(mlflow)
