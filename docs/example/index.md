# Worked example: credit-card fraud

!!! warning "This is the example project, not the template"
    These pages describe one real run of the template on a public dataset. They
    show what the agents asked, decided and produced, so you know what to
    expect. They are **not** instructions for your project; those are in the
    [Template guide](../guide/getting-started.md). The full artifacts of the run
    (scope, EDA, training data, features, model report, code, tests, journal)
    live on the
    [`dev/faud_detection` branch](https://github.com/margalordyzd/ML_boilerplate/tree/dev/faud_detection)
    and are not part of `main`.

## The problem

Credit card companies need to recognise fraudulent transactions so that
customers are not charged for purchases they did not make.

| Input given by the owner | Value |
| --- | --- |
| Dataset | European cardholders' card transactions, September 2013, two days |
| Size | 284,807 rows, 31 columns, no missing values |
| Target `Class` | 1 = fraud: 492 rows (0.172 %) |
| Features | `Time` (seconds since the first transaction), `Amount` (euros), `V1`..`V28` (anonymised PCA components) |
| Not available | card, cardholder and merchant identifiers; the original features; label delay |

Decisions the owner made when asked:

| Question | Answer |
| --- | --- |
| What does a flagged transaction trigger? | A real-time decline (owner's assumption) |
| Which metric compares models? | Average precision, no alert budget |
| What do the errors cost? | A missed fraud costs its `Amount`; a false decline costs 5 euros (owner's assumption) |
| What counts as good enough? | Higher **mean** average precision than the baseline |
| Can production reproduce the PCA features? | Assume yes |
| Final sign-off window? | None (the recommended default) |

These produced a decision rule the model has to serve: decline when
`p > 5 / (Amount + 5)`, which needs well-calibrated probabilities, not only a
good ranking.

## Where the run ended

| Step | Agent | Outcome |
| --- | --- | --- |
| 1 | `ml-scoper` | Scope brief; modeling decisions locked after the EDA |
| 2 | `ml-data-engineer` | Sources documented; EDA with a validated loader |
| 3 | `ml-training-data-builder` | Time-ordered splitter and a versioned dataset |
| Review 1 | `ml-leakage-reviewer` | **CLEAR** (7 medium findings, one fixed) |
| 4 | `ml-feature-engineer` | Baseline design note approved; pipeline and smoke test |
| Review 2 | `ml-leakage-reviewer` | **CLEAR** (3 medium findings; two safeguards added) |
| 5 | `ml-model-developer` | Baseline plus four candidates evaluated and tracked |
| Review 3 | `ml-eval-reviewer` | **NOT READY**: the choice among the top three is a statistical tie |
| 6, 7+8 | `ml-deployment-engineer`, `ml-production-ops` | Not run |

The run stops at the evaluation review: the reviewer found no leakage and
confirmed every candidate beats the baseline, but it asked the owner to decide
how to pick among three tied models. That is the template working as designed:
it stops and asks instead of declaring a winner.

## Headline results

Every number below is optimistic: the PCA components were fitted on both days
together, which no split can undo. Folds are three expanding time windows
(about 100 frauds per test window).

| Model | Mean AP | Folds 1 / 2 / 3 | Mean Brier | Cost over 3 windows |
| --- | --- | --- | --- | --- |
| Random guessing | 0.0016 | 0.0014 / 0.0020 / 0.0012 | n/a | n/a |
| Best single input (heuristic) | 0.566 | 0.540 / 0.665 / 0.494 | n/a | n/a |
| Baseline: logistic regression | 0.586 ± 0.197 | 0.359 / 0.705 / 0.695 | 0.00090 | 17,416 euros |
| Logistic, tuned `C` | 0.793 ± 0.058 | 0.739 / 0.855 / 0.784 | 0.00090 | 16,761 euros |
| Histogram gradient boosting | 0.788 ± 0.017 | 0.773 / 0.807 / 0.786 | 0.00054 | 12,700 euros |
| Random forest | 0.776 ± 0.031 | 0.740 / 0.796 / 0.792 | 0.00062 | 14,021 euros |
| XGBoost | 0.790 ± 0.011 | 0.777 / 0.797 / 0.795 | 0.00056 | 13,238 euros |

What the numbers say:

- Every candidate beats the baseline in every fold, by at least 0.089.
- The top three cannot be told apart on average precision (95 % intervals on
  the differences include zero). By the rule fixed in advance, the tuned
  logistic model wins, yet it is the worst of the four on calibration and cost.
  The reviewer recommended XGBoost, uncalibrated, as a post-hoc owner decision.

## What the example shows about the template

- **Decisions are recorded, not assumed.** Every threshold, cost and metric
  traces to an owner answer, and every unknown stayed an open question.
- **Gates work.** Two leakage reviews and the evaluation review each found real
  issues before results were trusted.
- **Plans come before runs.** Candidates and grids were approved first; the
  reviewer could verify that the comparison count was 4 and that no tuning used
  the test windows.
- **Tracking is automatic.** Every run is in one MLflow store with its dataset
  hash, split edges, parameters and metrics.
- **Real life intervenes.** A slow candidate was dropped, a library
  incompatibility changed how results are reported, and a dropped connection
  stopped an agent. The [walkthrough](walkthrough.md) records each case and what
  was done.

Continue with the [step-by-step walkthrough](walkthrough.md).
