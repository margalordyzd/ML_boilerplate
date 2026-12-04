import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from ml_project.config import TrackingSettings
from ml_project.tracking import NullTracker, configure_mlflow, tracking_run


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("ENABLED", "TRACKING_URI", "REGISTRY_URI", "AUTOLOG"):
        monkeypatch.delenv(f"ML_PROJECT_MLFLOW_{name}", raising=False)


def test_autolog_parses_comma_separated_flavors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ML_PROJECT_MLFLOW_AUTOLOG", " OpenAI, langchain ,")

    assert TrackingSettings().autolog == ("openai", "langchain")


@pytest.mark.parametrize("value", ["sklearn;rm", "all,sklearn"])
def test_invalid_autolog_fails_fast(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("ML_PROJECT_MLFLOW_AUTOLOG", value)

    with pytest.raises(ValidationError):
        TrackingSettings()


def test_blank_experiment_name_fails_fast() -> None:
    with pytest.raises(ValidationError):
        TrackingSettings(experiment_name="  ")


def test_disabled_tracking_needs_no_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)

    with tracking_run(TrackingSettings()) as tracker:
        tracker.log_metrics({"accuracy": 1.0})
        assert tracker.log_model(object(), flavor="sklearn", name="model") is None

    assert isinstance(tracker, NullTracker)


def test_enabled_tracking_without_mlflow_explains_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)

    with pytest.raises(RuntimeError, match="uv sync --extra mlflow"):
        configure_mlflow(TrackingSettings(enabled=True))


@pytest.fixture
def local_mlflow(tmp_path: Path) -> Iterator[TrackingSettings]:
    mlflow = pytest.importorskip("mlflow")
    previous_uri = mlflow.get_tracking_uri()
    yield TrackingSettings(
        enabled=True,
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        experiment_name="test-experiment",
    )
    mlflow.set_tracking_uri(previous_uri)


def test_mlflow_run_records_classical_and_llm_outputs(
    local_mlflow: TrackingSettings, tmp_path: Path
) -> None:
    import mlflow
    from mlflow.pyfunc import PythonModel

    class Echo(PythonModel):
        def predict(
            self,
            context: object,
            model_input: list[str],
            params: dict[str, object] | None = None,
        ) -> list[str]:
            return model_input

    artifact = tmp_path / "notes.txt"
    artifact.write_text("data card", encoding="utf-8")

    with tracking_run(local_mlflow, run_name="smoke", tags={"data": "v1"}) as tracker:
        tracker.log_params({"model": "echo", "temperature": 0.0})
        tracker.log_metrics({"loss": 0.5}, step=1)
        tracker.log_artifact(artifact)
        tracker.log_dict({"seed": 7}, "config.json")
        tracker.log_text("Answer: {question}", "prompts/answer.txt")
        tracker.log_table({"question": ["q"], "answer": ["a"]}, "eval.json")
        model_uri = tracker.log_model(
            Echo(), flavor="pyfunc", name="echo", input_example=["hi"]
        )
        active_run = mlflow.active_run()
        assert active_run is not None
        run_id = active_run.info.run_id

    run = mlflow.get_run(run_id)
    assert run.data.params == {"model": "echo", "temperature": "0.0"}
    assert run.data.metrics == {"loss": 0.5}
    assert run.data.tags["data"] == "v1"
    artifacts = {item.path for item in mlflow.artifacts.list_artifacts(run_id=run_id)}
    assert {"notes.txt", "config.json", "prompts", "eval.json"} <= artifacts
    assert model_uri is not None
    assert mlflow.pyfunc.load_model(model_uri).predict(["hi"]) == ["hi"]


def test_unknown_flavor_is_rejected(local_mlflow: TrackingSettings) -> None:
    with (
        tracking_run(local_mlflow) as tracker,
        pytest.raises(ValueError, match="unknown MLflow flavor"),
    ):
        tracker.log_model(object(), flavor="not_a_flavor", name="model")


def test_unknown_autolog_flavor_is_rejected(local_mlflow: TrackingSettings) -> None:
    settings = local_mlflow.model_copy(update={"autolog": ("not_a_flavor",)})

    with pytest.raises(ValueError, match="unknown MLflow flavor"):
        configure_mlflow(settings)


def test_missing_flavor_library_is_not_reported_as_unknown(
    local_mlflow: TrackingSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "mlflow.keras", raising=False)
    monkeypatch.setitem(sys.modules, "keras", None)
    settings = local_mlflow.model_copy(update={"autolog": ("keras",)})

    with pytest.raises(ModuleNotFoundError) as error:
        configure_mlflow(settings)

    assert error.value.name == "keras"
