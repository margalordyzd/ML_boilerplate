# 03_hist_gradient_boosting

## Question / hypothesis

Does a histogram gradient-boosted tree model, tuned inside each training fold, raise mean average precision over the three time folds above the baseline's 0.586?

## Motivation

- **Sourcing strategy:** user
- **Source(s):**
  - Owner-approved candidate list, step 5
    (`docs/ml/model-report.md` § Candidates).
- **Why this matters:** The linear baseline may miss non-linear structure; boosted trees are the standard next step for tabular fraud data and handle skewed inputs without transforms.

## Method

- **Files touched:** `src/ml_project/candidates.py`, `src/ml_project/study.py`, tests, `experiments/03_hist_gradient_boosting.py`, `tests/smoke/test_03_hist_gradient_boosting.py`
- **Change versus baseline (or previous experiment):** `HistGradientBoostingClassifier(max_iter=200, l2_regularization=1.0, early_stopping=False, random_state=0)` replaces the logistic regression. Grid: learning rate {0.05, 0.1} x max leaf nodes {7, 31} (4 points). Early stopping is off because its validation split is random, not time-ordered.
- **Tuning, inside each training fold only:** for each outer fold, every
  grid point is scored by mean average precision over
  `ExpandingWindowSplit(n_splits=2).split(X_train, times=times[train_idx])`,
  built from that fold's training times only (outer fold 1 tunes on 38 then
  81 training frauds; outer fold 3's inner windows coincide with outer folds
  1 and 2, using only its own training rows). The best point (ties: the
  first in the order listed) is refitted on the whole training fold and
  scored once on the outer test window. The outer test windows are never
  used to tune. The chosen point is logged per fold.
- **Inputs and preprocessing:** unchanged from `01_logistic_baseline`:
  `log1p(Amount)` and `V1`..`V28`, standardized on the training rows of each
  fold. No `Time`-derived input, `copies` never an input.
- **Imbalance:** no class weights and no resampling (locked): the decision
  rule `p > 5 / (Amount + 5)` needs probabilities at the natural fraud rate.
- **Cross-validation:** the scheme locked under Modeling decisions
  in the journal.
- **Reporting, same as the baseline:** per-fold and mean AP with spread;
  AP weighted `1 / copies`; AP with label-delay gaps of 3,600 s and
  21,600 s (tuning repeated inside each shortened training fold); AP with
  and without recurring test rows (folds 1 and 3); calibration (Brier,
  reliability table, mean `p` against the observed rate); business cost
  under the owner's rule (reported, not used to rank); slices by amount
  band, zero amounts, repeated rows, fold and elapsed hour; perturbation
  and permutation importance; the PCA caveat on every AP. Tracked through
  `ExperimentTracker` (MLflow) with data version, digest, window edges,
  seed and package versions.
- **Out of scope for this experiment:** Class weights, monotonic constraints, more iterations, calibration (candidate 07).
- **Pipeline:** <!-- results-embed: pipeline -->

## Risks / things that could invalidate the result

- Trees can memorise the recurring legitimate vectors in folds 1 and 3; the AP without recurring rows must be checked.
- Boosted-tree probabilities are often miscalibrated; the reliability table decides whether calibration is needed.
- `V1`..`V28` were fitted on both days together, so every AP is optimistic.
- This is one of 4 candidates compared with the baseline on the same three
  windows (plus the heuristic reference). (`05_adaboost` was dropped by the owner.) The best of four is optimistic
  from selection; there is no untouched sign-off window (owner's choice).
- Each window holds about 100 frauds; a mean-AP win can hide a losing fold,
  so all three fold values are reported.

## Status

- **State:** done (not selected)
- **Approved by user on:** 2026-12-04
- **Headline result:** mean AP 0.788 ± 0.017 (0.773 / 0.807 / 0.786); above the baseline in every fold; 0.005 below `02` on the mean, above it in fold 1 and 3. Best Brier of all runs (0.00054) and lowest cost (€12,700.23 over the 3 windows). Training AP 1.000. `V1`..`V28` were fitted on both days, so every AP is optimistic.
- **Persisted report:** mlflow · tracking: sqlite:///mlflow.db · experiment: 1 · run: 6de570b972034044af50ac8d991edd91
- **Audit findings:** n/a — audit not run: no skore report can be stored (skore 0.29.1 with skrub 0.12, owner option A); the tracked study is the evaluation of record (`docs/mlflow.md`, Known limitation)
- **Implication for next iteration:** not selected on mean AP, but the best-calibrated and cheapest model under the owner's rule; the AP gap to `02` is far inside the fold spread. Details: `docs/ml/model-report.md`.

## Notebooks

### Evaluation notebook

### Audit notebook
