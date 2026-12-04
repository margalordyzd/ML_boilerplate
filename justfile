set positional-arguments

default:
    @just --list

# Install dependencies and hooks only when this template is a repository root.
install:
    #!/usr/bin/env sh
    set -eu
    root="$(git rev-parse --show-toplevel)"
    if [ "$(cd "$root" && pwd -P)" != "$(pwd -P)" ]; then
        echo "Copy the template into its own Git repository before installing hooks. Use just sync here." >&2
        exit 1
    fi
    uv sync --locked --dev --all-extras --group agent
    uv run --locked --all-extras pre-commit install

sync:
    uv sync --locked --dev --all-extras --group agent

run *args:
    uv run --locked --all-extras ml-project "$@"

lint *args:
    uv run --locked --all-extras ruff check . "$@"

format *args:
    uv run --locked --all-extras ruff format . "$@"

typing:
    uv run --locked --all-extras ty check src tests

test *args:
    uv run --locked --all-extras pytest "$@"

coverage:
    uv run --locked --all-extras pytest --cov=ml_project --cov-report=term-missing

check:
    uv lock --check
    uv run --locked --all-extras ruff check .
    uv run --locked --all-extras ruff format --check .
    uv run --locked --all-extras ty check src tests
    uv run --locked --all-extras pytest

hooks *args:
    uv run --locked --all-extras pre-commit run --all-files "$@"

# Browse local MLflow runs, traces and models; override with --backend-store-uri.
mlflow-ui *args:
    uv run --locked --all-extras mlflow ui "$@"

docs:
    uv run --locked --all-extras zensical build --strict

docs-serve *args:
    uv run --locked --all-extras zensical serve "$@"

build:
    uv build

# Intentionally updates the lockfile; review the diff before committing it.
update:
    uv lock --upgrade
    uv sync --locked --dev --all-extras --group agent

commit *args:
    uv run --locked --all-extras cz commit "$@"

# Retry the last commit after a failed hook, reusing the saved message.
commit-retry *args:
    uv run --locked --all-extras cz commit --retry "$@"
