# Troubleshooting

!!! info "Template guide"
    Every entry below was hit during the [worked example](../example/index.md).

| Symptom | Cause | Fix |
| --- | --- | --- |
| An agent says `skore_skills` is missing, or `api get` tries to run `--group agent` | The `agent` dependency group was removed by a plain `uv sync` | `just sync` (it includes the group), then re-run. Run the skills as `uv run --group agent python -m skore_skills …` |
| Each `skore_skills` call prompts for permission | `.claude/settings.json` is missing from your copy | Copy it from the template; it allows `uv run … python -m skore_skills *` |
| An agent will not record a design approval | Approvals must come from you, not from another agent | Approve in the main conversation. The main conversation runs `uv run --group agent python -m skore_skills design approve --stem <stem>`, then the agent continues |
| `ml-model-developer` cannot store a skore report; metrics fail on a length mismatch | skore 0.29.1 reads an old skrub key; skrub 0.12 renamed it | Use the MLflow-tracked study as the evaluation of record (documented in [MLflow tracking](../mlflow.md)). Do not downgrade skrub only to get a report |
| `import xgboost` fails on macOS | The OpenMP runtime is missing | `brew install libomp` |
| One candidate runs for hours | scikit-learn's AdaBoost is single-threaded and the grid multiplies fits across inner splits, folds and gap settings | Time one fit before launching; cap the study with `timeout`; shrink the grid in a new design note |
| The agent fails with `ENOTFOUND` or "Can't reach the API server" | The internet dropped; running agents die, local jobs keep going | Re-launch the step. Work on disk is intact. A stopped agent cannot be resumed, so a new agent continues from the files |
| `git commit` is rejected: "Conventional Commit message … Failed" | Unknown commit type (such as `wip`) or no scope | Use a configured type and a scope: `feat(model): …` |
| A commit fails and files change on disk | A hook (end-of-file fixer, formatter) rewrote files | `git add -A` and commit again with the same message |
| `just sync` removed skore or ipython | The recipe lacked `--group agent` | Update the template's `justfile`; it now syncs the group |
| `just docs` fails on a link | The docs build is strict | Fix the link or add the page to `nav` in `zensical.toml` |
| Merge conflict in a file both the template and your project edited | The same file changed on both sides | Keep the template's wording for generic files and your content for project pages |
| `skore_skills status` reports `data_analysis: missing` although the EDA exists | The tool looks for `data_analysis/data_analysis.md`; this template writes the report to `docs/ml/data-analysis/index.md` | Ignore it, or record the EDA in `journal/JOURNAL.md`, which agents trust |

## Habits that avoid most problems

- **Commit after every step.** Agents never commit for you; a checkpoint makes
  a stopped agent harmless.
- **Keep `just check` green** before launching the next agent.
- **Decide before you run.** List candidates and their grids first; the
  reviewer counts comparisons.
- **Treat reviewer findings as work items**, not as noise: in the example, a
  reviewer caught a column that depended on the label and a calibration step
  that would not transfer to the final model.
