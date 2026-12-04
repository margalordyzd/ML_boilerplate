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
- This is one of 5 candidates compared with the baseline on the same three
  windows (plus the heuristic reference). The best of five is optimistic
  from selection; there is no untouched sign-off window (owner's choice).
- Each window holds about 100 frauds; a mean-AP win can hide a losing fold,
  so all three fold values are reported.

## Status

- **State:** approved
- **Approved by user on:** 2026-12-04
- **Headline result:** <fill in after run, or `n/a — abandoned: <reason>`>
- **Persisted report:** <backend locator after `project.put`, or `n/a — backend did not expose a locator`>
- **Audit findings:** n/a — audit not run
- **Implication for next iteration:** <fill in after run — what it suggests to try next. For abandonment: one line on what the abandonment teaches (e.g., "rules out monotonic-NN direction without paid GPU env")>

## Notebooks

### Evaluation notebook

### Audit notebook
