# MLflow tracking

The project includes an optional, framework-neutral MLflow integration in
`src/ml_project/tracking.py`. It does not select a model, train anything or
start a server. Tracking is **disabled by default**, and the package works
without MLflow installed.

## What is implemented

- `TrackingSettings` in `config.py`, loaded from `ML_PROJECT_MLFLOW_*` variables.
- `ExperimentTracker`: the protocol that pipeline code depends on. It covers
  parameters, metrics, tags, artifacts, dicts, text, tables and models.
- `NullTracker` (when tracking is disabled) and `MlflowTracker` (when it is
  enabled). MLflow is imported lazily.
- `configure_mlflow(settings)`: sets URIs, the experiment and autologging.
  Use it alone for LLM tracing without runs.
- `tracking_run(settings, run_name=..., tags=..., nested=...)`: a context manager
  that yields a tracker for one run.
- `tracker.log_model(model, flavor=..., name=...)`: calls
  `mlflow.<flavor>.log_model`, so any MLflow flavor can be used without adding
  wrapper code. `pyfunc` takes a `PythonModel` or a models-from-code path.
- `just mlflow-ui` opens the MLflow UI for runs, traces and registered models.
- The CLI (`just run`) validates the tracking configuration when tracking is enabled.

## Setup

```sh
just sync          # installs the optional `mlflow` extra with dev tools
```

Configure it in `.env` or in the environment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `ML_PROJECT_MLFLOW_ENABLED` | `false` | Turn tracking on |
| `ML_PROJECT_MLFLOW_TRACKING_URI` | MLflow default (`sqlite:///mlflow.db` in the working directory, or `MLFLOW_TRACKING_URI`) | Tracking server or store |
| `ML_PROJECT_MLFLOW_REGISTRY_URI` | Same as tracking | Model registry, if separate |
| `ML_PROJECT_MLFLOW_EXPERIMENT_NAME` | `ml-project` | Experiment for runs and traces |
| `ML_PROJECT_MLFLOW_AUTOLOG` | none | Comma-separated flavors (`sklearn,xgboost` or `openai,langchain`), or `all` |

Local stores (`mlflow.db`, `mlruns/`, `mlartifacts/`) are ignored by Git.
For a shared server, set the tracking URI to its address. Supply credentials
through MLflow's own variables, such as `MLFLOW_TRACKING_TOKEN` or cloud SDK
credentials, never through code. Production storage, access control and
retention are open decisions for each project.

## Usage common to both cases

```python
from ml_project.config import TrackingSettings
from ml_project.tracking import tracking_run

settings = TrackingSettings()
with tracking_run(
    settings, run_name="baseline", tags={"data_version": "v1"}
) as tracker:
    tracker.log_params({"seed": 42})
    ...  # train or evaluate
    tracker.log_metrics({"metric_name": value})
```

Pass `tracker` into your functions as an `ExperimentTracker`. In unit tests,
pass `NullTracker()` or a fake to avoid depending on MLflow.

## Adjusting for classical ML

1. Add the modelling library, for example `uv add scikit-learn`.
2. Enable autologging for it: `ML_PROJECT_MLFLOW_AUTOLOG=sklearn`. Other flavors
   include `xgboost`, `lightgbm`, `pytorch` and `keras`. Autolog records
   parameters, training metrics and models. Disable it if you prefer explicit
   logging and want to avoid duplicate entries.
3. Log what autolog misses: dataset version and split strategy as tags, seeds as
   parameters, and held-out or cross-validation metrics after fitting:
   `tracker.log_metrics(...)`. Use `step=` for per-epoch curves.
4. Log the final model with its flavor, signature and input example:

   ```python
   from mlflow.models import infer_signature

   tracker.log_model(
       pipeline,
       flavor="sklearn",
       name="model",
       signature=infer_signature(X_sample, pipeline.predict(X_sample)),
       input_example=X_sample,
       registered_model_name="my-model",  # optional
   )
   ```

5. For hyperparameter search, open one parent run and a
   `tracking_run(..., nested=True)` per trial.
6. Store plots and reports with `tracker.log_artifact(path)`. Avoid logging raw
   training data that contains personal or confidential records.

## Adjusting for an LLM application

1. Add the client library, for example `uv add openai`, `anthropic`,
   `langchain` or `transformers`. Keep API keys in the environment or `.env`.
   Never log them.
2. Enable tracing through autolog, for example
   `ML_PROJECT_MLFLOW_AUTOLOG=openai` or `openai,langchain`. Call
   `configure_mlflow(TrackingSettings())` once at start-up. Traces are recorded
   against the configured experiment, even without a run.
3. Trace your own functions (retrieval, tools, post-processing) with
   `@mlflow.trace` from `mlflow`. Keep this in the application layer, which
   already requires MLflow. Traces store prompts and responses, so review what
   personal data they capture, and redact or disable tracing where required
   (GDPR, retention).
4. Log a versioned prompt and generation settings per run:
   `tracker.log_text(template, "prompts/answer.txt")` and
   `tracker.log_params({"model": "...", "temperature": 0.0})`. Use MLflow's
   prompt registry (`mlflow.genai.register_prompt`) when prompts need shared
   versioning.
5. Evaluate with a fixed dataset. Log aggregate scores with `log_metrics`, and
   per-example inputs, outputs and judgements with
   `tracker.log_table({...}, "eval.json")`. For LLM-judge or scorer-based
   evaluation, use `mlflow.genai.evaluate` inside the run.
6. Package the application for serving or registry use, typically with
   models-from-code:
   `tracker.log_model("src/ml_project/agent.py", flavor="pyfunc", name="agent")`.
   You can also use a native flavor (`langchain`, `openai`, `transformers`).
   Hosted-API models have no weights to store; the logged model records the
   prompt, configuration and code.
7. LLM outputs are non-deterministic. Record the model version or deployment and
   the seed, if the provider supports one, and repeat evaluations when you need
   to compare results.

## Skore reports

The workspace policy in `.skore` sets `skore_mode` to `mlflow`, so skore
reports are stored in the same MLflow store as the tracked runs (by default
`sqlite:///mlflow.db`). Skore and the skills tooling live in the `agent`
dependency group (`uv sync --group agent`); the skills CLI re-runs itself in
that group. Change the mode with `python -m skore_skills policy set skore_mode
<local|hub|mlflow>`.

### Known limitation: skore 0.29.1 with skrub 0.12.0

skrub 0.12 renamed the per-split keys `_skrub_X` and `_skrub_y` to `skrub.X`
and `skrub.y`. skore 0.29.1 still reads the old names, so every fold's report
keeps the unsplit labels, its built-in metrics fail on a length mismatch and
`project.put` fails. A score attached to the DataOps pipeline is still correct.

Decision: until a skore release supports skrub 0.12, the MLflow-tracked study
(`ml_project.study`, through the `ExperimentTracker`) is the evaluation of
record, and skore reports and audits are skipped. Do not downgrade skrub or
evaluate a substitute estimator only to obtain a skore report. Record the
reason in the model report and re-run the skore evaluation and audit once
skore supports the installed skrub.

## Not included

No MLflow server deployment, authentication, CI integration, serving
configuration, evaluation dataset, prompts or models are provided. Decide on
these for each project, and document them here once they are implemented.
