# ML project engineering guidelines

These instructions apply to this template and projects created from it.
See [README.md](README.md) for setup and [docs/](docs/index.md) for design guidance.

## Workflow

- Inspect the relevant code and preserve unrelated user changes.
- Keep the scaffold framework-neutral; add ML libraries only for a concrete need.
- Manage packages through `uv add` and `uv add --dev`; commit `uv.lock`.
  Never edit the lockfile manually. Use `just sync` after dependency changes.
- Use the recipes in `justfile`. Before handing off, run `just check`.
  Run `just docs` for documentation changes and `just build` for packaging changes.
- Add focused pytest cases for changed behavior, including invalid boundary inputs.
- Update as-built documentation in the same pull request as the behavior change.
  Distinguish planned capabilities from implemented ones.

## Python and architecture

- Use absolute package imports, small functions, explicit dependencies, and
  domain-oriented modules. Introduce `Protocol` interfaces when they decouple I/O.
- Type every function and method. Avoid `Any`; use `Sequence` or `Mapping` for
  read-only interfaces and meaningful types for domain concepts.
- Document public and private functions with Google-style docstrings.
- Validate structured external inputs with Pydantic v2 and configuration with
  pydantic-settings. Require values where no safe default exists.
- Keep secrets out of code. Use standard-library logging, not diagnostic prints,
  and never log credentials, sensitive records, or complete configuration.
- Let invalid configuration and unexpected failures surface explicitly.
- Ruff owns formatting, import ordering, and lint rules; ty owns type checking.

## ML work

- Use relevant project skills in `.claude/skills/` for data exploration,
  experiment design, pipeline validation, evaluation, and related ML tasks.
  Load skills on demand and follow their skill-specific procedures.
- Keep every project skill as a real folder in `.claude/skills/`, the one
  location that Claude Code and GitHub Copilot both discover automatically. Do
  not add copies or symbolic links in `.agents/skills/` or `.github/skills/`.
- Use the step agents in `.claude/agents/` in the order and with the review
  gates in [docs/ml-agents.md](docs/ml-agents.md). Run `ml-leakage-reviewer`
  after a split or feature change and `ml-eval-reviewer` before sign-off.
- Keep reusable logic in `src/ml_project/`; notebooks are exploration, not the
  production source of truth.
- Prefer Polars when adding DataFrame processing; validate schemas at boundaries.
- Keep datasets, model binaries, credentials, and experiment output out of Git.
  Store and register local data under `data/` with the `register-ml-data`
  skill: immutable raw snapshots, manifests, and lineage, all ignored by Git.
- Record data/model versions, seeds where applicable, parameters, metrics, and
  dependency versions through the `ExperimentTracker` in `ml_project.tracking`
  (MLflow when enabled). MLflow is this project's tracking backend, taking
  precedence over skill guidance that assigns tracking to skore. Follow
  [docs/mlflow.md](docs/mlflow.md) for classical-ML or LLM setup.
  Document residual nondeterminism and leakage prevention.
- Add a model or pipeline only when its task, evaluation method, and requirements
  are defined. Do not invent benchmark results or claim training has occurred.

## GitHub collaboration

- Branch from `main` using `feat/<description>`, `fix/<description>`, or
  `chore/<description>`; include an issue identifier when one exists.
- Use Commitizen's Conventional Commit structure: `<type>(<component>): <summary>`.
  Always include the affected component as the scope, for example
  `feat(training): add cross-validation` or `fix(config): validate input paths`.
  Use a configured type (`feat`, `fix`, `docs`, `style`, `refactor`, `perf`,
  `test`, `build`, `ci`, `chore`, or `revert`) and a short, imperative, lowercase
  summary without a trailing period.
- Use `just commit` for interactive commits. Agents must construct the equivalent
  message non-interactively and validate it with
  `uv run cz check --message "<message>"` before committing. Never bypass the
  commit-message hook.
- Fill in the GitHub pull-request template with changes, validation, and risks.
