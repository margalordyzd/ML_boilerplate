# 06_xgboost

## Question / hypothesis

Does XGBoost with a fixed number of trees, tuned inside each training fold, raise mean average precision over the three time folds above the baseline's 0.586?

## Motivation

- **Sourcing strategy:** user
- **Source(s):**
  - Owner-approved candidate list, step 5
    (`docs/ml/model-report.md` § Candidates).
- **Why this matters:** Owner request. XGBoost is a widely used gradient-boosting implementation for tabular fraud data; it is compared on the same footing as the scikit-learn models.

## Method

- **Files touched:** `pyproject.toml` / `uv.lock` (xgboost, added), `src/ml_project/candidates.py`, `src/ml_project/study.py`, tests, `experiments/06_xgboost.py`, `tests/smoke/test_06_xgboost.py`
- **Change versus baseline (or previous experiment):** `XGBClassifier(n_estimators=300, tree_method="hist", random_state=0, n_jobs=-1)` with no `scale_pos_weight` and no early stopping on any test data replaces the logistic regression. Grid: learning_rate {0.05, 0.1} x max_depth {3, 6} (4 points).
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
- **Out of scope for this experiment:** `scale_pos_weight`, subsampling, early stopping, calibration (candidate 07).
- **Pipeline:** <!-- results-embed: pipeline -->

## Risks / things that could invalidate the result

- XGBoost needs the OpenMP runtime on macOS (`libomp`); without it the library does not load.
- Multi-threaded tree building can differ slightly between runs; the residual nondeterminism is recorded.
- `V1`..`V28` were fitted on both days together, so every AP is optimistic.
- This is one of 4 candidates compared with the baseline on the same three
  windows (plus the heuristic reference). (`05_adaboost` was dropped by the owner.) The best of four is optimistic
  from selection; there is no untouched sign-off window (owner's choice).
- Each window holds about 100 frauds; a mean-AP win can hide a losing fold,
  so all three fold values are reported.

## Status

- **State:** done (not selected)
- **Approved by user on:** 2026-12-04
- **Headline result:** mean AP 0.790 ± 0.011 (0.777 / 0.797 / 0.795); above the baseline in every fold; smallest spread; 0.003 below `02` on the mean but above it in folds 1 and 3. Brier 0.00056; cost €13,237.80 over the 3 windows. `V1`..`V28` were fitted on both days, so every AP is optimistic.
- **Persisted report:** mlflow · tracking: sqlite:///mlflow.db · experiment: 1 · run: c7af472bd73045fa9ba8b715735384d4
- **Audit findings:** n/a — audit not run: no skore report can be stored (skore 0.29.1 with skrub 0.12, owner option A); the tracked study is the evaluation of record (`docs/mlflow.md`, Known limitation)
- **Implication for next iteration:** not selected by the mean-AP rule; the runner-up, and steadier across folds and label-delay gaps than `02`. Details: `docs/ml/model-report.md`.

## Notebooks

### Evaluation notebook

### Audit notebook
