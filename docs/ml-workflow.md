# Adding an ML workflow

These are the design requirements every ML project built from the template
must meet. The [ML agents](ml-agents.md) apply them step by step; see
[Ways to run it](guide/ways-to-run.md) for how to use them, or follow the
list yourself.

1. Define the prediction task, baseline, acceptance metrics, and failure costs.
2. Record dataset provenance, access controls, retention, consent or legal basis,
   and version identifiers. Keep personal or confidential data out of Git and logs.
3. Validate input schemas. Split data before fitting transforms; guard against
   target leakage and choose time-aware or group-aware splits where appropriate.
4. Put preparation, training, evaluation, and inference logic in typed package
   modules. Keep orchestration separate from pure transformations.
5. Record parameters, random seeds, dependency lockfile, dataset versions, code
   revision, hardware constraints, and evaluation results. Note nondeterminism.
6. Test boundary cases, missing values, schema changes, and model loading.
   Define task-specific quality thresholds instead of inventing a generic one.
7. Choose artifact storage and experiment tracking explicitly. Local ignored
   folders are convenient scratch space, not durable production storage.
   Optional MLflow tracking is implemented; see [MLflow tracking](mlflow.md)
   for classical-ML and LLM adjustments. A shared tracking server is not.

Add only the libraries the task needs with `uv add`. Prefer Polars for new
DataFrame work; select a modeling framework based on the workload. Optional
notebook tooling is already separated from runtime dependencies.
