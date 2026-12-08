# Components

!!! info "Template guide"
    Describes what ships in the template. Files that only exist in the
    fraud-detection example are marked as such and live on that example's
    branch, not on `main`.

## Map of the repository

| Path | What it is | Who writes it | In Git? |
| --- | --- | --- | --- |
| `src/ml_project/` | your importable package | you and the agents | yes |
| `tests/`, `tests/smoke/` | unit tests; one smoke test per experiment | you and the agents | yes |
| `docs/` | this site; `docs/ml/` holds your project's pages | you and the agents | yes |
| `journal/` | `JOURNAL.md` (decisions and run history) and one design note per experiment | agents, through skills | yes |
| `experiments/` | one script per experiment stem, declaring the pipeline | `ml-feature-engineer`, `ml-model-developer` | yes |
| `data_analysis/` | EDA **code** only; reports go to `docs/ml/data-analysis/` | `ml-data-engineer` | yes |
| `data/` | raw snapshots, manifests, derived data and lineage | `register-ml-data`, loaders | **no** |
| `models/`, `reports/`, `mlruns/`, `mlflow.db` | model binaries, review output, MLflow store | tools | **no** |
| `scratch/` | throwaway scripts, logs and per-run results | agents | **no** |
| `.claude/agents/` | the step agents and reviewers | template | yes |
| `.claude/skills/` | the skills the agents load | template | yes |
| `.claude/settings.json` | shared permission rules (the skills CLI runs without a prompt) | template | yes |
| `.skore` | workspace policy: environment manager, where reports are stored, Git behaviour | skills | yes |
| `AGENTS.md`, `CLAUDE.md` | the rules every agent follows | template | yes |

## Python package

Ready to use on `main`:

| Module | Purpose |
| --- | --- |
| `config.py` | typed settings with pydantic-settings; the `ML_PROJECT_` environment prefix |
| `cli.py` | the `just run` entry point; validates settings and logs readiness |
| `tracking.py` | `ExperimentTracker` protocol, a no-op tracker and an MLflow tracker |
| `splitting.py` | `ExpandingWindowSplit`, a time-ordered cross-validator that cuts on time values |

Created by the agents for the example, not part of the template: a dataset
loader with schema checks (`data.py`), the versioned training dataset
(`training_data.py`), the pipeline (`pipeline.py`), metrics (`evaluation.py`),
candidates and tuning (`candidates.py`) and the per-fold study runner
(`study.py`). Your project gets its own equivalents with the same shape.

Conventions every agent follows (they come from `AGENTS.md`): absolute imports,
typed functions, Google-style docstrings, Pydantic for external inputs,
standard logging, tests for boundary cases, Polars for DataFrames.

## Step agents

| Step | Agent | Reads | Writes |
| --- | --- | --- | --- |
| 1 | `ml-scoper` (two passes) | your goal, data facts | `docs/ml/scope.md`; locked "Modeling decisions" in `journal/JOURNAL.md` |
| 2 | `ml-data-engineer` | the scope, your data | `docs/ml/data-sources.md`, `docs/ml/data-analysis/`, a validated loader and tests |
| 3 | `ml-training-data-builder` | locked decisions, EDA | `docs/ml/training-data.md`, versioned datasets, a splitter and tests |
| 4 | `ml-feature-engineer` | training-data page | a design note, the pipeline, `experiments/NN_*.py`, a smoke test, `docs/ml/features.md` |
| 5 | `ml-model-developer` | features page, reviews | tracked runs, `docs/ml/model-report.md`, journal History |
| 6 | `ml-deployment-engineer` | a signed-off model | `docs/ml/deployment.md`, an inference entry point, parity tests |
| 7+8 | `ml-production-ops` | the deployed model | `docs/ml/operations.md`, monitoring and rollout plans |

The order, the loops and the gates are drawn in [ML agents](../ml-agents.md).

## Reviewers

| Reviewer | Question it answers | Runs |
| --- | --- | --- |
| `ml-leakage-reviewer` | Could test or future information have reached training? | after step 3 (the split), after step 4 (features), and after any change to data, split or features |
| `ml-eval-reviewer` | Is the reported result honest? (tuning on test data, missing baselines, calibration, selection bias, slices) | after model selection, before sign-off |

Both are read-only and return a verdict with ranked findings.

## Skills

Skills are loaded by agents on demand, or by you by name.

| Family | Examples | Use for |
| --- | --- | --- |
| Setup | `setup-ml-project`, `setup-workspace`, `setup-python-env`, `setup-git`, `add-python-package` | environment, scaffold, packages |
| Data | `register-ml-data`, `explore-ml-data`, `explore-data`, `validate-data` | snapshots, lineage, EDA |
| Framing | `frame-ml-problem`, `review-ml-choices` | metric, split, baseline, fold count |
| Pipeline | `build-ml-pipeline`, `smoke-test-ml-pipeline`, `model-ml-pipeline` | declare, smoke-test and approve pipelines |
| Evaluation | `evaluate-ml-pipeline`, `audit-ml-pipeline`, `manage-ml-backlog`, `review-ml-experiment` | score, audit and record experiments |
| Reviews | `leakage-checklist`, `evaluation-checklist`, `ml-antipattern-validator` | checklists and heuristics |
| Research | `research-ml-practice`, `search-ml-literature`, `shape-user-idea` | literature and ideas |
| Analysis | `analyze`, `sql-queries`, `write-query`, `create-viz`, `build-dashboard`, `statistical-analysis` | analysis outside a full ML project |
| Output | `export-ml-notebook`, `export-ml-site`, `export-ml-project` | notebooks and an offline site |

## The journal and design notes

- `journal/JOURNAL.md` has three sections: **Data understanding** (the EDA
  summary), **Modeling decisions** (the locked task, split, metric, baseline
  and folds) and **History** (one row per experiment with its headline result
  and locator).
- A **design note** `journal/NN_stem.md` states the question, motivation,
  method and risks of one experiment *before* code exists. Its state moves
  `planned` → `approved` → `done` (or `abandoned`). Pipeline code is only
  written after you approve the note.
- A **modeling lock** changes only through `frame-ml-problem`. If a later step
  shows the lock is wrong (a leaky split, the wrong metric), `ml-scoper` runs
  again.

## Commands

| Command | Purpose |
| --- | --- |
| `just install` / `just sync` | environment, hooks (install only) and the `agent` group |
| `just check` | lockfile, lint, format, types and tests: run before every commit |
| `just docs` / `just docs-serve` | build or preview this site (strict: broken links fail) |
| `just test`, `just coverage`, `just typing`, `just lint`, `just format` | single checks |
| `just run` | the CLI |
| `just mlflow-ui` | browse tracked runs |
| `just commit` | interactive Conventional Commit helper |
| `just build` | build the package |

Commits use `<type>(<component>): <summary>` with a configured type (`feat`,
`fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`,
`revert`). `wip` is not accepted.

## Tracking and reports

- **MLflow is the tracking backend.** Every run logs the dataset id and hash,
  the split, seeds, parameters, metrics, the git commit and package versions
  through the `ExperimentTracker`. Settings are in
  [MLflow tracking](../mlflow.md).
- **Skore reports** are stored in the same MLflow store (`.skore`:
  `skore_mode = mlflow`). While skore does not support the installed skrub,
  the tracked study is the evaluation of record; the reason and the decision
  are in [MLflow tracking](../mlflow.md).

## Documentation site

`docs/` is built by Zensical. Pages under `docs/guide/` and the three
reference pages are the template's; pages under `docs/example/` document the
example project; pages under `docs/ml/` are written by agents for **your**
project. Add every new page to `nav` in `zensical.toml`.
