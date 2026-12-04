# ML project template

This scaffold provides packaging, validated configuration, local quality checks,
and documentation. It does not implement training, inference, or data ingestion.

## Structure and boundaries

- `src/ml_project/`: importable application package. Organize new modules by domain.
- `tests/`: pytest checks; inject I/O dependencies instead of calling real services.
- `notebooks/`: optional exploration; promote reusable code into the package.
- `data/`, `models/`, `reports/`: ignored local artifacts, never a data registry.
  The `register-ml-data` skill describes the local layout of `data/`.

The CLI validates settings with pydantic-settings and logs the selected environment.
Environment variables take precedence over `.env`; invalid values fail validation.
Settings use the `ML_PROJECT_` prefix. Defaults are intended for local development.
No telemetry or external services are configured. Optional MLflow tracking is
disabled by default; see [MLflow tracking](mlflow.md).

## Tooling

uv manages the Python environment and committed lockfile. Just wraps commands;
Ruff checks and formats code, ty checks types, and pytest checks behavior.
Pre-commit runs file hygiene, Python checks, and Conventional Commit validation.
Zensical builds these pages with `just docs`; `just docs-serve` previews them.

Local hooks require installation in each clone. They do not replace CI.
There are no CI/CD jobs, documentation publishing jobs, or deployment settings.
GitHub Pages publishing and a public site URL can be configured later.

See the [ML workflow](ml-workflow.md) before introducing datasets or models.
