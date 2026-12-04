# ML agents and workflow

The template ships one agent per step of the ML lifecycle below and two
independent reviewers. Agent definitions live in `.claude/agents/`. Their
skills live in `.claude/skills/`, the one location that Claude Code and GitHub
Copilot both discover, so Claude Code can preload them. Every agent follows the `AGENTS.md` rules,
which Claude Code loads through `CLAUDE.md`.

Each step writes a page under `docs/ml/`, adds it to the site navigation and
leaves `just check` and `just docs` passing. Agents never invent data,
results, thresholds or approvals: when a decision needs you, the agent stops
and returns the question.

## Agents by step

| Step | Agent | Main output | Key skills |
| --- | --- | --- | --- |
| 1. Scope the project | `ml-scoper` (runs twice) | `docs/ml/scope.md`; locked `journal/JOURNAL.md` § Modeling decisions | `frame-ml-problem`, `setup-ml-project`, `review-ml-choices` |
| 2. Data engineering | `ml-data-engineer` | `docs/ml/data-sources.md`; EDA in `data_analysis/`; input schemas | `explore-ml-data`, `explore-data`, `register-ml-data`, `sql-queries`, `data-context-extractor` |
| 3. Build the training data | `ml-training-data-builder` | `docs/ml/training-data.md`; loaders, dedup, labels, splitter | `statistical-analysis`, `research-ml-practice`, `register-ml-data` |
| 4. Feature engineering | `ml-feature-engineer` | design note, DataOps pipeline, smoke test, `docs/ml/features.md` | `model-ml-pipeline`, `build-ml-pipeline`, `smoke-test-ml-pipeline` |
| 5. Develop and evaluate the model | `ml-model-developer` | baselines, tracked experiments, audits, `docs/ml/model-report.md` | `evaluate-ml-pipeline`, `audit-ml-pipeline`, `manage-ml-backlog` |
| 6. Deployment | `ml-deployment-engineer` | `docs/ml/deployment.md`; inference entry point; parity tests | `ml-antipattern-validator` |
| 7. Monitor and adapt + 8. Continual learning and testing in production | `ml-production-ops` (merged) | `docs/ml/operations.md`; optional monitoring code | `ml-antipattern-validator`, `statistical-analysis`, `build-dashboard` |

Steps 7 and 8 share one agent because monitoring signals (drift, staleness,
delayed labels) decide when to retrain and how to test the new model; one
owner keeps those triggers and rollouts consistent. Steps 3 and 4 stay
separate so that leakage is reviewed after the split and again after feature
engineering.

`triage-ml-task` stays with the main conversation, which delegates to the
agents. `organize-ml-workspace` and `data-science-python-stack` are deprecated
Probabl compatibility skills and are not assigned.

## Reviewers

| Reviewer | Catches | When |
| --- | --- | --- |
| `ml-leakage-reviewer` | Test or future information reaching training: preprocessing fitted before the split, group or time overlap, duplicates across splits, target-derived features, CV without a pipeline | Review 1 after step 3 (the split); review 2 after step 4 (feature engineering); again whenever step 5 or a retrain changes data, split or features |
| `ml-eval-reviewer` | Overfitting and over-optimistic evaluation: test set reused for tuning, no nested CV, large train/validation gaps, missing baseline, wrong metric for class imbalance, missing calibration, slice or robustness tests | After model selection in step 5, before sign-off; before any production test of a retrained model |

Both reviewers are read-only. They report CRITICAL, HIGH and MEDIUM findings
with `file:line` and a fix. The leakage reviewer runs Deepchecks train-test
validation on the real splits through
`.claude/skills/leakage-checklist/scripts/train_test_checks.py`, which `uv`
runs in an isolated environment. Their scratch output goes to the ignored
`reports/reviews/` folder.

## Order and iterations

```text
1 ml-scoper (pass A: setup + scope brief)
2 ml-data-engineer (sources, governance, EDA)
1 ml-scoper (pass B: lock modeling decisions)          <- iteration 1
3 ml-training-data-builder
  ml-leakage-reviewer (review 1)                       <- loop until CLEAR
4 ml-feature-engineer
  ml-leakage-reviewer (review 2)                       <- loop until CLEAR
5 ml-model-developer (baseline -> experiments -> selection)  <- experiment loop
  ml-eval-reviewer                                     <- loop until READY
  user sign-off
6 ml-deployment-engineer
7+8 ml-production-ops                                  <- continual loop
```

1. **Scope ↔ data.** `ml-scoper` writes the scope brief before data work,
   then runs again after the EDA to lock metric, baseline and validation
   scheme, because those decisions depend on what the data contains.
2. **Leakage loops.** A `BLOCKED` review returns to the agent that owns the
   finding (step 3 for splits and sampling, step 4 for features, or
   `ml-scoper` if the locked validation scheme is wrong). Re-review after
   every fix until `CLEAR`.
3. **Experiment loop (step 5).** Baseline first, then one change per
   experiment: evaluate → audit → record outcome → next idea from the
   backlog. Feature changes go back through step 4 and leakage review 2.
   Stop when the acceptance criteria in scope are met or the backlog is
   exhausted.
4. **Evaluation loop.** A `NOT READY` verdict returns to `ml-model-developer`,
   or to `ml-scoper` when the metric or acceptance criteria are wrong.
   Sign-off is your decision after a `READY FOR SIGN-OFF` verdict.
5. **Deployment changes.** If compression or packaging changes predictions,
   return to step 5 and the evaluation review before shipping.
6. **Continual loop (steps 7–8).** Drift or a retraining trigger produces a
   new candidate that goes back through steps 3–5, the leakage review when
   data, split or features changed, and the evaluation review before shadow,
   canary or A/B testing. A changed business goal goes back to step 1.

## Requirements

- The Probabl skills call `python -m skore_skills`. Until the environment
  includes `skore`, agents run it with `uv run --with skore`.
- The agents use Claude Code's subagent format. VS Code also reads
  `.claude/agents/`; frontmatter fields that a tool does not support, such as
  `skills` or `effort`, are ignored there.
