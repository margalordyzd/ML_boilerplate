# 02_logistic_tuned_c

## Question / hypothesis

Does an L2 penalty strength chosen inside each training fold raise mean average precision over the three time folds above the baseline's 0.586, mainly by fixing fold 1?

## Motivation

- **Sourcing strategy:** user
- **Source(s):**
  - Owner-approved candidate list, step 5
    (`docs/ml/model-report.md` § Candidates).
- **Why this matters:** The baseline overfits fold 1 (training AP 0.835 against test 0.359) and its coefficients shrink sharply as data grows; a stronger penalty chosen on earlier training data may generalize better.

## Method

- **Files touched:** `src/ml_project/candidates.py` (new: estimator builders and inner tuning), `src/ml_project/study.py` (register the stem), tests, `experiments/02_logistic_tuned_c.py`, `tests/smoke/test_02_logistic_tuned_c.py`
- **Change versus baseline (or previous experiment):** Same pipeline as the baseline; only `C` of `LogisticRegression(max_iter=1000)` changes, chosen per fold from {0.001, 0.01, 0.1, 1} (4 grid points).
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
- **Out of scope for this experiment:** Any other penalty or solver, class weights, other inputs, calibration.
- **Pipeline:** <!-- results-embed: pipeline -->

## Risks / things that could invalidate the result

- With 38 training frauds in fold 1's first inner split, the inner AP that picks `C` is itself noisy.
- `V1`..`V28` were fitted on both days together, so every AP is optimistic.
- This is one of 4 candidates compared with the baseline on the same three
  windows (plus the heuristic reference). (`05_adaboost` was dropped by the owner.) The best of four is optimistic
  from selection; there is no untouched sign-off window (owner's choice).
- Each window holds about 100 frauds; a mean-AP win can hide a losing fold,
  so all three fold values are reported.

## Status

- **State:** done (selected)
- **Approved by user on:** 2026-12-04
- **Headline result:** mean AP 0.793 ± 0.058 (0.739 / 0.855 / 0.784); above the baseline (0.586) in every fold (+0.381 / +0.150 / +0.089); highest mean AP of the 4 candidates, 0.003 above `06_xgboost`, which wins folds 1 and 3. C = 0.001 chosen in every fold. Brier 0.00090 (baseline 0.00090); cost €16,760.86 over the 3 windows (baseline €17,416.36). `V1`..`V28` were fitted on both days, so every AP is optimistic.
- **Persisted report:** mlflow · tracking: sqlite:///mlflow.db · experiment: 1 · run: e55a7d360a0b475f972b1d0d95a86f82
- **Audit findings:** n/a — audit not run: no skore report can be stored (skore 0.29.1 with skrub 0.12, owner option A); the tracked study is the evaluation of record (`docs/mlflow.md`, Known limitation)
- **Implication for next iteration:** selected by the pre-registered rule (highest mean AP). Two flags: C sits on the lower edge of the grid and the inner AP rises as C falls in every fold, so the optimum may lie below 0.001 (a new experiment, which would add a comparison); and the strong penalty compresses the probabilities (fold 1 rows scored 0.01 to 0.1 are 98 % fraud), so the owner's rule catches 0 of 50 frauds under €5 in fold 1. Calibration (07) addresses the second. Details: `docs/ml/model-report.md`.

## Notebooks

### Evaluation notebook

### Audit notebook
