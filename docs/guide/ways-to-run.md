# Ways to run it

!!! info "Template guide"
    Applies to every project created from the template. Numbers such as
    durations come from one real run, the [worked example](../example/index.md),
    and will differ with your data and machine.

The template supports five ways of working. You can mix them: start agent-led,
then drop to a single skill when you want to take over a step.

| Way | Best for | You do | You need | Effort |
| --- | --- | --- | --- | --- |
| [1. Agent-led, end to end](#1-agent-led-end-to-end) | A new project with a dataset and a goal | Answer questions and approve gates | Claude Code, internet | Hours of wall time, minutes of your attention per step |
| [2. One step at a time](#2-one-step-at-a-time) | Taking over a step, or resuming | Name the agent and give it the inputs | Claude Code | Minutes per step |
| [3. Reviewers only](#3-reviewers-only) | A project that already exists | Point the reviewer at your code | Claude Code | 5 to 15 minutes |
| [4. Skills on demand](#4-skills-on-demand) | One task: EDA, a chart, a SQL query | Ask for the skill by name | Claude Code | Minutes |
| [5. Manual](#5-manual-no-agents) | No AI, or you want full control | Everything | uv, Just, Git | Your time |

## 1. Agent-led, end to end

**What it involves.** You talk to the main Claude Code conversation. It hands
work to one agent per step, in this order, and stops at every decision that is
yours:

```text
1 scope → 2 data → 1 scope (lock) → 3 training data → [leakage review 1]
→ 4 features → [leakage review 2] → 5 model → [evaluation review] → you sign off
→ 6 deployment → 7+8 operations
```

Agents write their results to files (`docs/ml/*.md`, `journal/`, code under
`src/`, `experiments/`, `tests/`) and tell you what they decided and why. The
full table of agents, inputs and outputs is in [ML agents](../ml-agents.md).

**What you do.**

- Say what the project is and start the first agent.
- Answer the questions agents return. Each comes with options and a
  recommended default. Replying "take the recommended choices and carry on"
  is allowed, and it is recorded as your decision.
- Approve **design notes** before any pipeline code is written, and answer the
  **Evaluate / Modify / Stop** question after the smoke test.
- Read each reviewer's verdict. A review that is `BLOCKED` or `NOT READY`
  sends work back to the agent that owns the problem.

**What you can expect.**

| Stage | Typical wall time (one real run) | Questions you will get |
| --- | --- | --- |
| Step 1, scope brief | 1 to 3 minutes | goal, metric, error costs, acceptance, what a flagged item triggers |
| Step 2, data engineering and EDA | about 10 minutes | licence and governance (often unknown), whether production can reproduce the inputs |
| Step 1, lock decisions | 2 to 3 minutes | how to judge "beats the baseline" across folds |
| Step 3, training data and splitter | about 8 minutes | whether to hold a final sign-off window |
| Leakage reviews | 5 to 10 minutes each | none; you read a verdict |
| Step 4, features and pipeline | about 10 minutes plus your approval | approve the baseline design note; Evaluate / Modify / Stop |
| Step 5, model development | 30 to 60 minutes of agent time, plus the training jobs | where reports are stored, which candidates to try, which model to sign off |
| Evaluation review | about 12 minutes | confirm or change the selected model |

Training jobs are the unpredictable part: tuned logistic regression and
gradient boosting took a few minutes each, a random forest about six minutes
on nine cores, and an AdaBoost grid ran over five hours on one core before the
owner dropped it. Ask the agent to time one fit and cap the budget before a
slow candidate starts.

**Rules the agents follow that you should know about.**

- They **never invent** data, thresholds, costs or approvals. Missing facts
  become open questions with options.
- **Approvals only come from you**, in the main conversation. An agent will
  refuse an approval relayed by another agent; the main conversation records it
  for you with `design approve`.
- Candidates are **listed with their tuning grids before anything runs**, so the
  number of comparisons is known to the reviewer. Independent candidates run
  in parallel.
- Reviewers are **read-only**. They report findings with evidence; the owning
  agent fixes.

**Requirements.** Claude Code with the agents in `.claude/agents/`, the shared
permission rule in `.claude/settings.json` (it lets the skills tooling run
without a prompt), an internet connection, and the `agent` dependency group.

**Caveats.** If your internet drops, running agents fail; local training jobs
keep running. A stopped agent cannot be resumed, so a new one picks up from the
files on disk. Commit often.

## 2. One step at a time

Every agent can be started on its own as long as its inputs exist.

| To do this | Start | It needs |
| --- | --- | --- |
| Frame the problem and define the metric | `ml-scoper` | your goal and any data facts you have |
| Document sources and run an EDA | `ml-data-engineer` | `docs/ml/scope.md`, data under `data/` |
| Build labels, dedup and the time or group splitter | `ml-training-data-builder` | locked decisions in `journal/JOURNAL.md` |
| Declare the preprocessing pipeline | `ml-feature-engineer` | a `CLEAR` split review |
| Compare models and tune | `ml-model-developer` | a `CLEAR` features review |
| Package and test serving | `ml-deployment-engineer` | a signed-off model |
| Plan monitoring and retraining | `ml-production-ops` | a deployed or deployable model |

Use this when you already have a scope, want to redo a step after a change, or
want to keep one step manual. An agent tells you which input is missing and
sends you back to the owning step.

## 3. Reviewers only

`ml-leakage-reviewer` and `ml-eval-reviewer` work on any project, not only ones
the agents built. Give them the code, the split and the results. They return a
verdict (`CLEAR` / `BLOCKED`, `READY FOR SIGN-OFF` / `NOT READY`) with ranked
findings and a concrete fix for each. The leakage reviewer also runs
Deepchecks train/test validation on your real folds and re-fits models only
when needed to check a guard. Their scratch output goes to the ignored
`reports/reviews/` folder.

## 4. Skills on demand

Skills are small, focused procedures in `.claude/skills/`. Ask for one by name
when you only need that task, for example:

- `explore-ml-data` to profile a table and write an EDA report;
- `frame-ml-problem` to record the metric, split, baseline and fold count;
- `explore-data`, `sql-queries`, `create-viz`, `build-dashboard` for analysis
  work that is not a full ML project;
- `leakage-checklist` and `evaluation-checklist` as review checklists.

The full list is in [Components](components.md#skills).

## 5. Manual (no agents)

The template is also a normal Python project. Use the docs as a checklist, the
package as a toolbox and the commands for quality:

1. Follow [Adding an ML workflow](../ml-workflow.md) for the design
   requirements.
2. Put reusable code in `src/ml_project/` (the time-ordered splitter and the
   `ExperimentTracker` are ready to use), tests in `tests/`.
3. Track runs with the `ExperimentTracker` and the optional MLflow extra
   ([MLflow tracking](../mlflow.md)); browse them with `just mlflow-ui`.
4. Run `just check` before every commit and `just docs` for documentation.

## Choosing a way

- New project, you can spare short check-ins: **1**.
- Existing project that needs a second pair of eyes: **3**.
- You know exactly which step is missing: **2**.
- Quick data question or chart: **4**.
- No Claude Code available: **5**.
