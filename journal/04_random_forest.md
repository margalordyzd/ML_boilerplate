# 04_random_forest

## Question / hypothesis

Does a random forest, tuned inside each training fold, raise mean average precision over the three time folds above the baseline's 0.586?

## Motivation

- **Sourcing strategy:** user
- **Source(s):**
  - Owner-approved candidate list, step 5
    (`docs/ml/model-report.md` § Candidates).
- **Why this matters:** Owner request. Bagged trees average many deep trees, so they may rank frauds well and vary less across folds than boosting.

## Method

- **Files touched:** `src/ml_project/candidates.py`, `src/ml_project/study.py`, tests, `experiments/04_random_forest.py`, `tests/smoke/test_04_random_forest.py`
- **Change versus baseline (or previous experiment):** `RandomForestClassifier(max_features="sqrt", random_state=0, n_jobs=-1)` replaces the logistic regression. Grid: n_estimators {200, 400} x max_depth {8, 16} x min_samples_leaf {1, 10} (8 points).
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
- **Out of scope for this experiment:** Class weights or balanced bootstrap, other `max_features`, calibration (candidate 07).
- **Pipeline:** <!-- results-embed: pipeline -->

## Risks / things that could invalidate the result

- Forest probabilities are vote shares and are usually under-confident at the extremes; calibration must be read from the reliability table.
- Deep trees can memorise recurring vectors in folds 1 and 3.
- `V1`..`V28` were fitted on both days together, so every AP is optimistic.
- This is one of 4 candidates compared with the baseline on the same three
  windows (plus the heuristic reference). (`05_adaboost` was dropped by the owner.) The best of four is optimistic
  from selection; there is no untouched sign-off window (owner's choice).
- Each window holds about 100 frauds; a mean-AP win can hide a losing fold,
  so all three fold values are reported.

## Status

- **State:** done (not selected)
- **Approved by user on:** 2026-12-04
- **Headline result:** mean AP 0.776 ± 0.031 (0.740 / 0.796 / 0.792); above the baseline in every fold; lowest mean AP of the 4 candidates. Brier 0.00062; mean predicted rate 2.4 times the observed rate in fold 2; 1,426 false declines and cost €14,021.23 over the 3 windows. `V1`..`V28` were fitted on both days, so every AP is optimistic.
- **Persisted report:** mlflow · tracking: sqlite:///mlflow.db · experiment: 1 · run: b685bf8e91bc45508d762c1e8125b357
- **Audit findings:** n/a — audit not run: no skore report can be stored (skore 0.29.1 with skrub 0.12, owner option A); the tracked study is the evaluation of record (`docs/mlflow.md`, Known limitation)
- **Implication for next iteration:** not selected; its probabilities are the least stable (most decision flips under 10 % noise, 257 in fold 2). Details: `docs/ml/model-report.md`.

## Notebooks

### Evaluation notebook

### Audit notebook
