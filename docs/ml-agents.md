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
| 2. Data engineering | `ml-data-engineer` | `docs/ml/data-sources.md`; EDA code in `data_analysis/`, report in `docs/ml/data-analysis/`; input schemas | `explore-ml-data`, `explore-data`, `register-ml-data`, `sql-queries`, `data-context-extractor` |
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

The diagram shows the end-to-end flow. Rectangles are step agents, hexagons
are the read-only reviewers, and the rounded node is your sign-off. Solid
arrows are the forward path; dashed arrows are the loops that send work back.

```mermaid
flowchart TD
    A["1. ml-scoper<br/>pass A: setup + scope brief"]
    B["2. ml-data-engineer<br/>sources, governance, EDA"]
    C["1. ml-scoper<br/>pass B: lock modeling decisions"]
    D["3. ml-training-data-builder<br/>labels, dedup, splitter"]
    R1{{"ml-leakage-reviewer<br/>review 1: the split"}}
    E["4. ml-feature-engineer<br/>design note, DataOps pipeline"]
    R2{{"ml-leakage-reviewer<br/>review 2: features"}}
    F["5. ml-model-developer<br/>baseline, experiments, selection"]
    R3{{"ml-eval-reviewer<br/>overfitting, baseline, calibration"}}
    S(["User sign-off"])
    G["6. ml-deployment-engineer<br/>packaging, parity tests"]
    H["7+8. ml-production-ops<br/>monitoring, retraining, rollouts"]

    A --> B --> C --> D --> R1
    R1 -- CLEAR --> E --> R2
    R2 -- CLEAR --> F --> R3
    R3 -- READY FOR SIGN-OFF --> S --> G --> H

    R1 -. BLOCKED: split or sampling .-> D
    R1 -. BLOCKED: validation scheme wrong .-> C
    R2 -. BLOCKED: features .-> E
    F -. new feature idea .-> E
    R3 -. NOT READY .-> F
    R3 -. metric or criteria wrong .-> C
    G -. compression changes predictions .-> F
    H -. drift or trigger: new candidate .-> D
    H -. changed business goal .-> A
```

Reading the diagram:

- **Scope ↔ data.** `ml-scoper` runs twice. Pass B locks the metric,
  baseline and validation scheme after the EDA shows what the data contains.
- **Gates.** Nothing moves past a reviewer until it returns `CLEAR` (leakage)
  or `READY FOR SIGN-OFF` (evaluation). Reviewers only report; the owning
  agent fixes.
- **Experiment loop.** Inside step 5, each experiment is one change:
  evaluate → audit → record outcome → next idea from the backlog. Candidates
  that do not depend on each other are listed first and evaluated in
  parallel, not one after another; only a step that needs a result (selecting
  the winner, calibrating it) waits for it.
- **Continual loop.** After deployment, `ml-production-ops` feeds new
  candidates back through steps 3–5 and both reviewers before any shadow,
  canary or A/B test.

1. **Scope ↔ data.** `ml-scoper` writes the scope brief before data work,
   then runs again after the EDA to lock metric, baseline and validation
   scheme, because those decisions depend on what the data contains.
2. **Leakage loops.** A `BLOCKED` review returns to the agent that owns the
   finding (step 3 for splits and sampling, step 4 for features, or
   `ml-scoper` if the locked validation scheme is wrong). Re-review after
   every fix until `CLEAR`.
3. **Experiment loop (step 5).** Baseline first, then one change per
   experiment: evaluate → audit → record outcome → next idea from the
   backlog. Independent candidates run in parallel. Feature changes go back through step 4 and leakage review 2.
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
