---
name: evaluation-checklist
description: "Use when reviewing ML model selection and evaluation for over-optimistic results before sign-off: test set reused for tuning or selection, missing nested CV, large train/validation gaps, missing or weak baselines, wrong metric for class imbalance, uncalibrated probabilities, and missing slice, robustness, or invariance tests."
argument-hint: "<experiment stem(s) or report locator(s)>"
---

# Evaluation checklist

Assume the reported numbers are optimistic until each item below is ruled out
with evidence. Judge the evaluation against the business goal and acceptance
criteria recorded during scoping, not against the headline metric alone.

## 1. Gather the evidence (read-only)

- Scope and acceptance criteria: `docs/ml/scope.md`.
- Locked decisions: `journal/JOURNAL.md` § Modeling decisions (metric,
  baseline, validation scheme, folds) and § History.
- Each candidate's design note `journal/<stem>.md`, experiment
  `experiments/<stem>.py`, audit `audit/<stem>.py` and its digest.
- Persisted results: `scratch/results/<stem>/` (`report.txt`,
  `metrics.html`, `checks.html`, `locator.txt`). To read a stored report,
  write a throwaway script under `reports/reviews/<stem>/` that opens the
  project with the constructor shown in the experiment file, then
  `project.summarize()` and `project.get(<id>)`. Never call
  `skore.evaluate` or `project.put`.
- MLflow runs, when enabled (`docs/mlflow.md`): parameters, tags, metrics.
- Confirm any skore or scikit-learn symbol with
  `python -m skore_skills api get <symbol>` before relying on it.

## 2. Checks

| # | Problem | Evidence of a problem |
|---|---------|-----------------------|
| E1 | Test set reused for tuning or selection | Hyperparameters, thresholds, features, or the winning model chosen using the held-out test score, or the test set scored more than once |
| E2 | No nested CV / selection bias | Many candidates or a search compared on the same folds and the best CV score reported as the expected performance, with no untouched holdout or nested CV |
| E3 | Large train/validation gap | Train score far above validation (e.g. > 0.1 absolute on a 0–1 metric, or relative error doubling), or high fold-to-fold variance |
| E4 | Missing or weak baseline | No comparison with the locked baseline (dummy, heuristic, simple model, human performance when available), or improvement within fold noise |
| E5 | Wrong metric for imbalance | Accuracy or ROC-AUC as the headline on imbalanced classes; no precision/recall, PR-AUC, or per-class report; threshold not chosen on validation data |
| E6 | Metric not tied to the business goal | Headline metric differs from the scoped one, or failure costs are ignored |
| E7 | Uncalibrated probabilities | Probabilities used downstream without a calibration curve or Brier score |
| E8 | Slices not evaluated | No per-slice metrics for the important subgroups named in scope or EDA; a good aggregate hides a failing slice |
| E9 | Robustness not tested | No perturbation, invariance (sensitive attributes), or directional expectation tests where the scope requires them |
| E10 | Uncertainty not reported | Single point estimate, no fold spread or confidence interval, differences not tested for significance |
| E11 | Evaluation differs from deployment | Validation scheme does not mirror how predictions are made (time, groups, horizon, data available at prediction time) |

## 3. Report

Report each finding as `CRITICAL`, `HIGH`, or `MEDIUM` with `file:line` (or
report id), the check (E1–E11), evidence, and a concrete fix.

- **CRITICAL** — reported performance is invalid (E1, E11, or leakage).
- **HIGH** — performance is likely overstated or not decision-ready (E2–E6, E8
  for a slice named in scope).
- **MEDIUM** — missing safeguard or reporting gap (E7, E9, E10).

End with a verdict: `NOT READY` (any CRITICAL or HIGH) or `READY FOR
SIGN-OFF`, the evidence reviewed, and anything that could not be verified.
