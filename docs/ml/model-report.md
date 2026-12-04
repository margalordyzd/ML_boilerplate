# Model report

Status: step 5 (develop and evaluate the model), **in progress**. The
reference baselines are evaluated and tracked. The candidates are listed
below but **not run yet**: each needs the owner's approval of its design
note first. **No model is selected** and nothing is signed off.

It follows the [scope](scope.md), the [training data](training-data.md) and
the [features](features.md). Every number below comes from a tracked run
(see [Runs and locators](#runs-and-locators)); none is estimated.

**Caveat that applies to every average precision (AP) in this report:** the
principal components `V1`..`V28` were fitted by the data publisher on both
days together. Every test window therefore shares some information with the
inputs, and every AP here is somewhat optimistic. This cannot be removed.

## How the evaluation runs

| Item | Value |
| --- | --- |
| Data | `transactions-keep@20261204T141009Z`, Parquet SHA-256 `c0894198…3e8b94af`, pinned in `ml_project.pipeline.DATASET_SHA256` |
| Split | `ExpandingWindowSplit(n_splits=3, gap=0.0, horizon=0.0)` on `Time`; window edges 0, 43,198, 86,396, 129,594 and 172,792 s |
| Headline | AP per fold and the mean over the 3 folds (locked). Spread is the sample standard deviation over the 3 folds. |
| Chance level | Each window's fraud rate: 0.00139, 0.00202, 0.00124 (mean 0.00155) |
| Code | `ml_project.evaluation` (metrics) and `ml_project.study` (fits a fresh model on each fold's training rows, scores the next window, tracks the run) |
| Command | `ML_PROJECT_MLFLOW_ENABLED=true uv run python -m ml_project.study --stem <stem> --git-commit <sha>` |
| Tracking | MLflow, project default store `sqlite:///mlflow.db`, experiment `ml-project` (id 1). Each run logs the dataset id and digest, snapshot, splitter, the five window edges, seed, decline fee, git commit, package versions, model parameters, per-fold and summary metrics, and the full result as `evaluation.json`. |
| Seeds | The logistic fit (lbfgs) and the heuristic are deterministic. Seed 0 drives only the perturbation noise and permutation shuffles. |

Fold sizes: train 47,397 / 144,784 / 192,216 rows (146 / 281 / 377 frauds);
test 97,387 / 47,432 / 92,591 rows (135 / 96 / 115 frauds).

## Baselines

| Baseline | What it is | Mean AP ± sd | Fold 1 | Fold 2 | Fold 3 |
| --- | --- | --- | --- | --- | --- |
| Random guessing | A constant score; AP equals the fraud rate | 0.0016 | 0.0014 | 0.0020 | 0.0012 |
| Heuristic `00_heuristic_best_single_input` | The single input (and sign) with the best AP on the fold's **training** rows; chose `−V14`, `−V14`, `−V17` | 0.566 ± 0.088 | 0.540 | 0.665 | 0.494 |
| **Simple model (locked baseline) `01_logistic_baseline`** | Logistic regression, C = 1, on `log1p(Amount)` and `V1`..`V28`, standardized per fold, no class weights | **0.586 ± 0.197** | 0.359 | 0.705 | 0.695 |
| Human performance | Unknown: no analyst review data or production rule exists (scope) | n/a | | | |

**Reading.**

- The locked baseline beats chance by a wide margin in every fold.
- Its mean AP is 0.020 above the heuristic, but it **loses fold 1 by 0.182**
  and wins folds 2 and 3 by 0.041 and 0.201. With three folds and these
  spreads, the two are not distinguishable on the mean. This is the
  "mean win can hide a losing fold" case the scope warns about.
- The acceptance bar for every candidate stays the locked baseline: **mean
  AP 0.586**, reported with all three fold values.

## Locked baseline: evaluation beyond the headline

All views below are for `01_logistic_baseline`.

### Sensitivity views requested by leakage review 1

| View | Fold 1 | Fold 2 | Fold 3 | Mean |
| --- | --- | --- | --- | --- |
| AP (headline) | 0.359 | 0.705 | 0.695 | 0.586 |
| AP weighted `1 / copies` | 0.293 | 0.665 | 0.695 | 0.551 |
| AP without recurring test rows | 0.359 | 0.705 | 0.695 | 0.586 |
| Recurring test rows removed (all legitimate) | 1,523 | 0 | 1,610 | |
| AP, gap 1 h (training frauds 103 / 264 / 367) | 0.238 | 0.696 | 0.678 | 0.537 |
| AP, gap 6 h (training frauds 55 / 217 / 350) | 0.112 | 0.680 | 0.642 | 0.478 |

- **Copies.** Weighting by `1 / copies` lowers fold 1 by 0.066: 14 of its
  135 test frauds are repeated rows that the model ranks first (AP 1.0 on
  the `copies > 1` slice), so counting each copy inflates fold 1. Folds 2
  and 3 move by 0.04 or less.
- **Recurring transactions.** Removing test rows whose input vector already
  occurs in training changes AP by less than 0.001. The linear model does
  not profit from them. This must be re-checked for any flexible candidate.
- **Label delay.** Folds 2 and 3 lose at most 0.053 with a 6-hour gap. Fold
  1 collapses (0.359 → 0.238 → 0.112), because its training block shrinks
  to 103 and then 55 frauds. If frauds are confirmed late, results for a
  model trained on less than a day are much worse than reported.

### Calibration under the falling fraud rate

| Fold | Training fraud rate | Test fraud rate | Mean predicted `p` | Ratio | Brier | Brier of a constant training rate |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.00308 | 0.00139 | 0.00111 | 0.80 | 0.00108 | 0.00139 |
| 2 | 0.00194 | 0.00202 | 0.00216 | 1.07 | 0.00100 | 0.00202 |
| 3 | 0.00196 | 0.00124 | 0.00138 | 1.11 | 0.00061 | 0.00124 |

- The feared overestimate from training on a more fraudulent period does
  not appear on average: the mean `p` is within −20 % to +11 % of the
  observed rate, and the Brier score beats the constant forecast in every
  fold.
- The reliability table (in `evaluation.json`, key `reliability`) shows
  the tails are off: in the `[0.5, 1)` bin the mean `p` is 0.81, 0.95 and
  0.84 against observed rates of 0.67, 0.79 and 0.80, so the model is
  over-confident at the top. In fold 3 the `[0.1, 0.5)` bin has a mean `p`
  of 0.28 against an observed 0.56 (52 rows). Below `p = 0.01`, predicted
  and observed rates agree within the noise.
- The decision rule acts mostly in the `[0.01, 0.5)` range for typical
  amounts, which is where the bins hold the fewest frauds, so a
  calibration candidate is worth testing (below).

### Business cost under the owner's rule

Decline iff `p > 5 / (Amount + 5)`. Cost = missed fraud `Amount` + €5 per
false decline (owner's assumptions). Reported next to AP, **not used to rank
models**.

| Fold | Declines | False declines | Frauds caught | Missed fraud € | Cost € | Approve-all cost € | Saving |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 221 | 173 | 48 of 135 | 5,771.20 | 6,636.20 | 18,526.75 | 64.2 % |
| 2 | 130 | 72 | 58 of 96 | 6,084.13 | 6,444.13 | 10,475.63 | 38.5 % |
| 3 | 194 | 130 | 64 of 115 | 3,686.03 | 4,336.03 | 16,413.23 | 73.6 % |

Total over the three windows: €17,416.36 against €45,415.61 for approving
everything. Each window holds about 100 frauds and a few large ones, so these
euro figures are noisy (scope).

### Slices

**Amount bands** (per fold; AP, frauds, missed fraud €):

| Band | Fold 1 | Fold 2 | Fold 3 |
| --- | --- | --- | --- |
| `0` | 0.852 (7 frauds, never declined) | 1.000 (7) | 0.788 (9) |
| `(0, 5]` | 0.514 (50; €47.94 missed) | 0.781 (30; €12.93) | 0.794 (48; €33.74) |
| `(5, 20]` | 0.179 (15; €148.39) | 0.427 (12; €88.40) | 0.575 (11; €90.49) |
| `(20, 100]` | 0.262 (17; €396.88) | 0.763 (23; €239.78) | 0.787 (14; €182.79) |
| `(100, 500]` | 0.368 (37; €3,284.20) | 0.850 (18; €860.36) | 0.653 (22; €1,647.72) |
| `> 500` | 0.305 (9; €1,893.79) | **0.023** (6; **€4,882.66**) | 0.564 (11; €1,731.29) |

- High-value fraud dominates the cost. In fold 2 the six frauds over €500
  are ranked barely above chance (AP 0.023 against a band fraud rate of
  0.004), and they account for €4,882.66, 80 % of that window's missed
  amount.
- Zero-amount frauds are ranked well but the rule never declines them
  (scope), so they add nothing to cost and never will.

**Repeated rows (`copies > 1`)**: 600 / 275 / 624 test rows with 14 / 16 / 2
frauds, all ranked at the top (AP 1.0 in each fold); the rule declines 10
of 14, 16 of 16 and 2 of 2 of them. Without them, AP on `copies = 1`
rows is 0.253 / 0.625 / 0.692: fold 1's headline leans on repeated frauds.

**Elapsed hour** (pooled over the three windows, a slice only; there is no
clock origin): hours 2 and 4 hold 36 and 17 frauds at AP 0.959 and 0.925;
hour 22 is the weakest with 9 frauds at AP 0.132. Hours 5 and 7 have no
fraud. Per-hour counts are small; full table in `evaluation.json`
(`slices.elapsed_hour_pooled`).

**Per fold**: reported throughout. Fold 1 (train on the first 12 hours, test
on the rest of day 1) is the weak fold in every view.

### Robustness

| Test | Result |
| --- | --- |
| Perturbation: Gaussian noise at 1 % of each input's training spread | AP changes by at most 0.005; 2 / 0 / 1 decline decisions flip out of 97,387 / 47,432 / 92,591 |
| Perturbation: noise at 10 % | AP drops by 0.010 / 0.002 / 0.001; 15 / 7 / 14 decisions flip |
| Invariance on sensitive attributes | Not possible: the data has no demographic, card or merchant column (scope). |
| Invariance on non-inputs | Predictions are unchanged when `Class` and `Time` change in the scored rows, and the fitted steps see only `log1p_Amount` and `V1`..`V28` (`tests/test_pipeline.py`). `copies` is never an input. |
| Directional expectation | Not run: the owner states no monotone relation for any input (the components are anonymous, and the fraud rate is not monotone in `Amount`), so no expectation exists to test. The decision rule's direction in `Amount` is fixed by its formula, outside the model. |

### Generalization and feature importance

| Fold | Training AP (in-sample) | Test AP | Gap |
| --- | --- | --- | --- |
| 1 | 0.835 | 0.359 | 0.476 |
| 2 | 0.755 | 0.705 | 0.050 |
| 3 | 0.775 | 0.695 | 0.080 |

Fold 1 overfits: 146 training frauds, a large in-sample/out-of-sample gap,
and coefficients that shrink sharply between folds (on standardized
inputs, `V26` 0.82 → 0.29 → 0.11, `V6` −0.70 → −0.08 → −0.05, `V5`
−0.56 → −0.19 → −0.07). With more data (folds 2 and 3) the gap is small.

Permutation importance (AP drop when one input is shuffled in the test
window, mean over folds): `V14` 0.421, `V4` 0.190, `V10` 0.188, `V21`
0.107, `V6` 0.064, `V9` 0.047, `V5` 0.037; the other 22 inputs are below
0.025 each. The largest coefficients in magnitude are `V4`, `V14`, `V10`,
`V9` and `V26`.

**Feedback to step 4 (features): no change.** The importance above is
measured on the test windows, so dropping inputs because of it would select
on the comparison data. No input is sent back for removal and none is added:
`Time`-derived inputs stay excluded (scope). Shrinking weak coefficients is
left to the regularised candidate below, which chooses its strength inside
each training fold.

## Candidates (listed before running; not run)

The owner approved C1 to C3 and added a random forest, AdaBoost and XGBoost.
Each candidate has its own design note in `journal/`, waiting for formal
approval. None has been run.

Selection rule, fixed before any candidate runs (option A of the training
data note, owner's choice):

- **Comparisons.** **5 candidates are compared with the baseline on mean
  AP**: `02`, `03`, `04`, `05` and `06`. The heuristic is a reference, not a
  candidate. `07` changes probabilities only (Platt scaling is monotone), so
  it is **not** an AP comparison. `ml-eval-reviewer` checks this count.
- **One change each.** Every candidate keeps the baseline's inputs and
  standardization and changes only the estimator (or, for `02`, its
  penalty strength). No class weights, no resampling (locked), so
  probabilities stay at the natural fraud rate for the decision rule.
- **Tuning inside each fold only.** Per outer fold, every grid point is
  scored by mean AP on `ExpandingWindowSplit(n_splits=2).split(X_train,
  times=times[train_idx])`, built from that fold's training times only. The
  best point (ties: first in the order listed) is refitted on the whole
  training fold and scored once on the outer test window. The outer test
  windows are never used to tune. Inner splits see 38 then 81 training
  frauds in outer fold 1, 81 then 191 in fold 2, and 146 then 281 in fold 3.
  Fold 3's inner windows coincide with outer folds 1 and 2 (its own
  training rows only).
- **Seeds.** `random_state=0` everywhere a model takes one.
- **Acceptance.** A candidate is accepted only if its mean AP over the three
  outer folds is higher than 0.586. All three fold APs and every view above
  are reported for it. A candidate that wins the mean but loses a fold is
  flagged, not hidden.
- **No untouched holdout.** The owner chose not to keep a sign-off window, so
  the selected candidate's mean AP is optimistic from selecting the best of
  five.

| Stem | Change against the baseline | Inner grid (points) | Fixed settings |
| --- | --- | --- | --- |
| `02_logistic_tuned_c` | `LogisticRegression` penalty strength tuned | C ∈ {0.001, 0.01, 0.1, 1} (4) | L2, `max_iter=1000` |
| `03_hist_gradient_boosting` | `HistGradientBoostingClassifier` | learning rate ∈ {0.05, 0.1} × max leaf nodes ∈ {7, 31} (4) | 200 iterations, L2 1.0, `early_stopping=False` (its validation split is random, not time-ordered) |
| `04_random_forest` | `RandomForestClassifier` | n_estimators ∈ {200, 400} × max_depth ∈ {8, 16} × min_samples_leaf ∈ {1, 10} (8) | `max_features="sqrt"` |
| `05_adaboost` | `AdaBoostClassifier` on depth-2 trees | n_estimators ∈ {100, 300} × learning_rate ∈ {0.1, 0.5} (4) | base `DecisionTreeClassifier(max_depth=2)` |
| `06_xgboost` | `XGBClassifier` | learning_rate ∈ {0.05, 0.1} × max_depth ∈ {3, 6} (4) | 300 trees, `tree_method="hist"`, no `scale_pos_weight`, no early stopping |
| `07_platt_calibrated_winner` | Sigmoid calibration of the selected model, fitted on inner out-of-fold predictions within each training fold (`CalibratedClassifierCV(method="sigmoid", ensemble=False)`) | none | Kept only if mean Brier improves; isotonic is excluded because its ties can change AP |

## Selected model

None yet. Until a candidate is accepted, the locked baseline
`01_logistic_baseline` is the reference.

## Known limitations

- The PCA caveat above: every AP is optimistic by an unknown amount.
- Three test windows of 135, 96 and 115 frauds: fold AP has a large spread
  (baseline sd 0.197), and euro cost depends on a handful of large frauds.
- Fold 1 is fragile: it overfits, it depends on repeated frauds, and it
  collapses under a label-delay gap.
- High-value frauds (> €500) were ranked poorly in fold 2; most of the
  missed euro amount comes from that band.
- The decision rule never declines zero-amount transactions, whatever the
  model does.
- The costs, real-time decline and production availability of `V1`..`V28`
  are owner assumptions, not measurements.
- Two days only: no weekly or seasonal drift is measured.

## Runs and locators

All runs are in MLflow, tracking `sqlite:///mlflow.db` at the repository
root, experiment `ml-project` (id 1), code at `ca5c1a3` with uncommitted
changes (`-dirty`). Each run also wrote
`scratch/results/<stem>/evaluation.json` (not in Git).

| Stem | Run id |
| --- | --- |
| `00_heuristic_best_single_input` | `e18bba041f894d5b8f923ecc0b161a15` |
| `01_logistic_baseline` | `452e4e1d7b0f4f8a88c8d22a9d9c199d` |

### skore report: blocked by a library incompatibility

The owner chose to store skore reports in the same MLflow store. The skore
evaluation of `01_logistic_baseline` ran but **cannot be stored**, and its
per-fold metrics are wrong, because of an incompatibility between skore
0.29.1 and skrub 0.12.0 (both the latest releases):

- skrub 0.12 renamed the key that holds a split's materialized inputs from
  `_skrub_X` to `skrub.X` (and likewise for `y`).
- skore 0.29.1 still reads `_skrub_y`, which keeps the **unsplit** labels
  (284,807 rows) in every fold's report. All of skore's built-in metrics
  (accuracy, precision, recall, ROC AUC, log loss, Brier) then fail on a
  length mismatch, and so does the export to MLflow. The average precision
  attached to the pipeline is computed correctly (mean 0.5864, std 0.1973,
  identical to the study above).
- With skrub 0.11, the fold labels are correct but the attached
  average-precision scorer fails inside skore.

The two failed export attempts are recorded in MLflow as runs `3186fa7a…`
and `3d51450f…` with status `FAILED`; they hold no results. The study runs
above remain the evaluation of record until this is resolved.
