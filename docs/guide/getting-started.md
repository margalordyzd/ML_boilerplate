# Getting started

!!! info "Template guide"
    This page is about the **template**: it applies to every project you create
    from it. The credit-card fraud project that was used to test the template is
    documented separately under [Worked example](../example/index.md).

## What you get

- A Python project skeleton: `src/` package, tests, linting, typing, hooks,
  a documentation site and optional MLflow tracking.
- **Seven step agents and two reviewers** that take an ML project from "I have a
  goal and a dataset" to a reviewed, tracked model. Each step writes a page you
  can read and a decision you can change.
- More than 40 skills (data exploration, framing, pipelines, evaluation, audits,
  SQL, charts) that the agents load when they need them.

Nothing is trained for you. The template contains no model, dataset or
benchmark; the agents build those for *your* problem.

## What you need

| Tool | Why | Required for |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Python environment and lockfile | everything |
| [Just](https://just.systems/man/en/packages.html) | one-word commands such as `just check` | everything |
| Git | version control, commit hooks | everything |
| [Claude Code](https://claude.com/claude-code) (CLI or VS Code extension) | runs the agents | the agent-led way of working |
| An internet connection | agents call the model API; `uv` downloads packages | agent-led runs |
| `libomp` (`brew install libomp`) | OpenMP runtime on macOS | only if you train XGBoost |

Python 3.12 is installed and pinned by uv; you do not install it yourself.

## Set up in five minutes

1. **Copy the template** into a new folder and make it its own Git repository
   (see "Use as a standalone GitHub template" in the
   [README](https://github.com/margalordyzd/ML_boilerplate#use-as-a-standalone-github-template)).
   Copy the dotfiles too: `.claude/`, `.skore`, `.env.example`.
2. **Install and verify:**

   ```sh
   cp .env.example .env
   just install     # environment, Git hooks, the agent tool group
   just check       # lint, format, types, tests: should pass on a fresh copy
   just docs-serve  # preview this documentation site
   ```

3. **Put your data under `data/`**, which Git ignores. Ask for the
   `register-ml-data` skill, or let `ml-data-engineer` do it. It stores each
   raw file as an immutable, hashed snapshot with a manifest, so every later
   result can be traced to the exact rows it came from. **Never commit
   data.**
4. **Open the folder in Claude Code** and start with the first agent (below).

!!! tip "Why `just install` matters for agents"
    The skills tooling runs inside a separate `agent` dependency group
    (`skore`, `ipython`, `ipykernel`). `just install` and `just sync` include it.
    A plain `uv sync` removes it, and the agents then fail until you run
    `just sync` again.

## Your first prompt

In Claude Code, with the repository open, say something like:

> We are starting an ML analysis. Start with the first agent, `ml-scoper`.

The agent checks that the workspace is set up, reads what exists, and asks you
for the things only you know: the goal, what a wrong prediction costs, which
metric matters and what result is good enough. It never invents these. It
offers two or three options for each question with a recommended default, and
you can answer in one line each.

From there the main conversation hands work from agent to agent. The order and
the gates are described in [ML agents](../ml-agents.md); the different ways you
can drive it are in [Ways to run it](ways-to-run.md).

## Turn the template into your project

1. Rename the package, the distribution and the `ML_PROJECT_` prefix (the
   steps are in the README under "Adapt the template").
2. Keep everything in `.claude/`: the agents and skills are generic.
3. Remove nothing from `docs/guide/` and `docs/ml-*.md`, and delete the
   [worked example](../example/index.md) pages if you do not want them in your
   site (remove them from `nav` in `zensical.toml`).
4. As agents work they add pages under `docs/ml/` and entries to `nav`; those
   pages are *your* project's documentation.

## Where to read next

- [Ways to run it](ways-to-run.md): pick how much you want the agents to do.
- [Components](components.md): what each folder, agent and command is for.
- [Troubleshooting](troubleshooting.md): problems we actually hit, with fixes.
- [Worked example](../example/index.md): a complete run on a real dataset.
