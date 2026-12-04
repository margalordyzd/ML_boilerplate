# 05_adaboost

## Question / hypothesis

Does AdaBoost with shallow trees, tuned inside each training fold, raise mean average precision over the three time folds above the baseline's 0.586?

## Motivation

- **Sourcing strategy:** user
- **Source(s):**
  - Owner-approved candidate list, step 5
    (`docs/ml/model-report.md` § Candidates).
- **Why this matters:** Owner request. Boosting shallow trees reweights hard examples, which may separate the rare frauds better than a linear model.

## Method

- **Files touched:** `src/ml_project/candidates.py`, `src/ml_project/study.py`, tests, `experiments/05_adaboost.py`, `tests/smoke/test_05_adaboost.py`
- **Change versus baseline (or previous experiment):** `AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), random_state=0)` replaces the logistic regression. Grid: n_estimators {100, 300} x learning_rate {0.1, 0.5} (4 points).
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
- **Out of scope for this experiment:** Deeper base trees, class weights, calibration (candidate 07).
- **Pipeline:** <!-- results-embed: pipeline -->

## Risks / things that could invalidate the result

- AdaBoost scores are known to be poorly calibrated (pushed away from 0 and 1); its cost under the owner's rule is only meaningful after calibration.
- Reweighting focuses on hard rows, including possible label noise among frauds.
- `V1`..`V28` were fitted on both days together, so every AP is optimistic.
- This is one of 5 candidates compared with the baseline on the same three
  windows (plus the heuristic reference). The best of five is optimistic
  from selection; there is no untouched sign-off window (owner's choice).
- Each window holds about 100 frauds; a mean-AP win can hide a losing fold,
  so all three fold values are reported.

## Status

- **State:** abandoned (dropped by the owner)
- **Approved by user on:** 2026-12-04
- **Headline result:** n/a — abandoned: dropped by the owner on 2026-12-04. The approved grid ran for over 5 hours on one core without finishing and the run was killed; no result exists. It is not part of the comparison, which counts 4 candidates against the baseline. The experiment script and smoke test were removed and the candidate is no longer registered (`ml_project.candidates.DROPPED_CANDIDATES`); this note stays as the record.
- **Persisted report:** mlflow · tracking: sqlite:///mlflow.db · experiment: 1 · run: 34fe3a5b516e44558cfb10a3bd66771c (status KILLED, no metrics)
- **Audit findings:** n/a — no result to audit
- **Implication for next iteration:** scikit-learn's AdaBoost fits its trees one after another on one core; with inner tuning and label-delay re-tuning on up to 192,216 rows it does not fit the compute budget. Boosting is covered by `03` and `06`.

## Notebooks

### Evaluation notebook

### Audit notebook
