# ML project template

A generic Python ML project scaffold combining the minimal boilerplate's local
toolchain with LumiAssist-inspired engineering conventions. No model, cloud
service, telemetry, dataset, or ML framework is selected for you.

## Included

- Python 3.12+, `src/` packaging with uv, and a committed `uv.lock`.
- Just recipes, Ruff, ty, pytest with coverage, and pre-commit.
- Pydantic v2 configuration through pydantic-settings and standard Python logging.
- Zensical documentation, Conventional Commits, and shared [AGENTS.md](AGENTS.md).
- The full Probabl Skills pack in `.claude/skills/`, which Claude Code and
  GitHub Copilot both discover automatically.
- The `ml-antipattern-validator` skill and its optional local validation scripts.
- The skills from Anthropic's Data plugin for SQL, data exploration,
  visualization, dashboards, statistics, and analysis validation.
- One agent per ML lifecycle step plus `ml-leakage-reviewer` and
  `ml-eval-reviewer` in `.claude/agents/`, with `leakage-checklist` and
  `evaluation-checklist` skills; see [ML agents](docs/ml-agents.md).
- The `register-ml-data` skill for the local `data/` layout: immutable SHA-256
  raw snapshots, a source register, manifests, and derived-data lineage.
- GitHub pull-request template and an intentionally empty workflows directory.
- Optional Jupyter tooling and ignored local data, model, and report directories.
- Optional, disabled-by-default MLflow tracking (`mlflow` extra) for classical ML
  or LLM work; see [MLflow tracking](docs/mlflow.md).

There is no CI/CD, deployment configuration, container setup, or workspace-host
integration. GitLab-specific registries, release scripts, ticket defaults, and
merge-request commands are not carried over.

The bundled Probabl Skills are from
[probabl-ai/skore-skills](https://github.com/probabl-ai/skore-skills), release
0.8.0, and are distributed under the included
[BSD 3-Clause license](.claude/skills/LICENSE). They are project-level skills
discovered by compatible agents and loaded on demand; no ML libraries are
installed by adding the skills.

The template also bundles
[ml-antipattern-validator](https://skillstore.io/skills/doyajin174-ml-antipattern-validator),
Skillstore revision r1 by Doyajin174, under its declared MIT license. Its
heuristics and scripts are advisory, not proof that a workflow is sound. The
scripts only analyze files explicitly provided by the user; they are not run
automatically, and the CSV validator requires pandas.

The Data plugin skills are from Anthropic's
[knowledge-work-plugins](https://github.com/anthropics/knowledge-work-plugins/tree/main/data)
(plugin version 1.1.0) under the Apache License 2.0. Its README, connector
guide, license, and source details are in [.claude/plugins/data/](.claude/plugins/data/SOURCE.md).
Its MCP connectors to data warehouses, notebooks, and analytics tools are not
enabled; see `mcp.example.json` there and add only the servers a project needs.

The `register-ml-data` skill is written for this template and adapted from the
data registration and lineage guidance in
[cast42/ds-skill](https://github.com/cast42/ds-skill) (commit `9820c07`). The
upstream project setup, Just recipe, modeling, and publication guidance is not
included because the other skills and this template already cover it. The
upstream repository does not declare a license.

## Documentation map

- **Template guide** (applies to every project): [Getting started](docs/guide/getting-started.md),
  [Ways to run it](docs/guide/ways-to-run.md), [Components](docs/guide/components.md)
  and [Troubleshooting](docs/guide/troubleshooting.md).
- **Reference**: [ML workflow](docs/ml-workflow.md), [ML agents](docs/ml-agents.md)
  and [MLflow tracking](docs/mlflow.md).
- **Worked example** (one real run, credit-card fraud; not part of your
  project): [summary and results](docs/example/index.md) and the
  [step-by-step walkthrough](docs/example/walkthrough.md). The example's own
  artifacts live on the `dev/faud_detection` branch.

## Use as a standalone GitHub template

This folder is the future repository root; the enclosing intake repository is
not part of the template. Copy its contents **including dotfiles** to a new folder
outside the intake repository. Initialize Git there, make an initial commit,
and push it to a new GitHub repository. In GitHub repository settings, enable
**Template repository** if other projects should use **Use this template**.
No remote repository is created by this scaffold.

Choose a license before distributing the resulting repository; none is assumed.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/),
[Just](https://just.systems/man/en/packages.html), and Git. From the standalone
repository root:

```sh
cp .env.example .env
just install
just check
just run
just docs
```

`just install` installs pre-commit and commit-message hooks. It refuses to modify
hooks when run inside another Git repository. To explore the template in place,
use `just sync` instead; it does not install hooks.

The CLI only validates configuration, applies MLflow settings when
`ML_PROJECT_MLFLOW_ENABLED=true`, and logs readiness; `just run --help`
describes it. Settings load `.env` relative to the project working directory;
process environment variables take precedence. `ML_PROJECT_ENVIRONMENT` accepts
`development`, `test`, or `production`; `ML_PROJECT_LOG_LEVEL` accepts `DEBUG`,
`INFO`, `WARNING`, `ERROR`, or `CRITICAL`. `ML_PROJECT_MLFLOW_*` variables
configure tracking (see [MLflow tracking](docs/mlflow.md)). Invalid values fail
immediately. `just` recipes include the optional `mlflow` extra.

## Local commands

| Command | Purpose |
| --- | --- |
| `just` | List recipes |
| `just sync` | Sync locked development dependencies without Git hooks |
| `just check` | Verify lockfile, lint, formatting, types, and tests |
| `just lint` / `just format` | Lint / apply formatting |
| `just typing` / `just test` / `just coverage` | Types / tests / coverage |
| `just hooks` | Run hooks against tracked files in a standalone repository |
| `just docs` / `just docs-serve` | Build / preview documentation |
| `just build` | Build source and wheel distributions |
| `just update` | Upgrade and sync dependencies; review `uv.lock` afterward |
| `just mlflow-ui` | Open the local MLflow UI for runs, traces, and models |
| `just commit` | Interactive Conventional Commit helper |
| `just commit-retry` | Retry a failed `just commit` with the saved message |

Use `uv add <package>` for runtime dependencies, `uv add --dev <package>` for
developer tools, and commit both metadata and lockfile changes. Hooks reuse the
locked Ruff and ty installations, avoiding separate tool versions.
No second dependency lock format is maintained.

For notebook exploration:

```sh
uv sync --locked --dev --group notebooks
uv run jupyter lab
```

## Adapt the template

1. Rename the distribution and console script in `pyproject.toml`, the Python
   package in `src/`, and references in tests, coverage config, hooks, recipes,
   documentation, and agent instructions.
2. Replace the `ML_PROJECT_` environment prefix and example variables.
3. Update project metadata and the documentation site name; run `uv lock`.
4. Add only task-specific libraries and domain modules. No demo training pipeline
   or artificial model metrics are included; the agents create them for your
   problem (see the [worked example](docs/example/index.md)). To use MLflow, follow the
   classical-ML or LLM steps in [MLflow tracking](docs/mlflow.md).
5. Run `just check`, `just docs`, and `just build` before the first pull request.

See [development documentation](docs/index.md) and
[ML workflow guidance](docs/ml-workflow.md). Never commit datasets, model binaries,
notebook outputs containing sensitive data, or `.env` credentials.

## Design sources

Tooling and conventions were reviewed from:

- [python-minimal-boilerplate](https://github.com/cast42/python-minimal-boilerplate):
  uv, Just, Ruff, ty, pytest, pre-commit, Zensical, and concise agent guidance.
- [LumiAssist](https://gitlab.com/luminusbe/luminusbe-neo/retail-ai/lumiassist_fa9):
  typed boundaries, validated configuration, structured logging, Google-style
  docstrings, testable dependencies, and documentation alongside code.

This is a new generic scaffold, not a copy of either application's source.
