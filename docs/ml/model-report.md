# Model report

Status: step 5 (develop and evaluate the model), **model selected, awaiting
evaluation review and sign-off**. The baselines and the four candidates are
evaluated and tracked. By the pre-registered rule (highest mean AP), the
selected model is `02_logistic_tuned_c` with the Platt calibration of
`07_platt_calibrated_winner`. It has **not** been reviewed by
`ml-eval-reviewer` or signed off by the owner. `05_adaboost` was dropped by
the owner and is not part of the comparison.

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
| Code | `ml_project.evaluation` (metrics), `ml_project.candidates` (candidate models, tuning inside each training fold, Platt map) and `ml_project.study` (fits a fresh model on each fold's training rows, scores the next window, tracks the run) |
| Command | `ML_PROJECT_MLFLOW_ENABLED=true uv run python -m ml_project.study --stem <stem> --git-commit <sha>`; for `07`, add `--platt-base 02_logistic_tuned_c` |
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

## Candidates and selection rule

The owner approved C1 to C3 and added a random forest, AdaBoost and XGBoost.
Each candidate has an approved design note in `journal/`. The selection rule
below was fixed before any candidate ran (option A of the training data
note, owner's choice).

- **Comparisons: 4.** `02`, `03`, `04` and `06` are compared with the
  baseline on mean AP. The heuristic is a reference, not a candidate. `07`
  changes probabilities only (the Platt map is increasing), so it is **not**
  an AP comparison. `ml-eval-reviewer` checks this count.
- **`05_adaboost` was dropped by the owner.** Its approved grid ran for over
  5 hours on one core without finishing; the run was killed (MLflow run
  `34fe3a5b…`, status `KILLED`, no metrics). The owner removed it from the
  comparison and asked for no further probes or runs. Its experiment script
  and smoke test were removed and the stem is no longer registered
  (`ml_project.candidates.DROPPED_CANDIDATES`); the design note stays as the
  record. No AdaBoost result exists or is used anywhere in this report.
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
- **Selection.** Among accepted candidates, the highest mean AP is selected.
  `07` then calibrates it and is kept only if the mean Brier score improves.
- **No untouched holdout.** The owner chose not to keep a sign-off window, so
  the selected candidate's mean AP is optimistic from selecting the best of
  four on the same three windows.

| Stem | Change against the baseline | Inner grid (points) | Fixed settings |
| --- | --- | --- | --- |
| `02_logistic_tuned_c` | `LogisticRegression` penalty strength tuned | C ∈ {0.001, 0.01, 0.1, 1} (4) | L2, `max_iter=1000` |
| `03_hist_gradient_boosting` | `HistGradientBoostingClassifier` | learning rate ∈ {0.05, 0.1} × max leaf nodes ∈ {7, 31} (4) | 200 iterations, L2 1.0, `early_stopping=False` (its validation split is random, not time-ordered) |
| `04_random_forest` | `RandomForestClassifier` | n_estimators ∈ {200, 400} × max_depth ∈ {8, 16} × min_samples_leaf ∈ {1, 10} (8) | `max_features="sqrt"` |
| ~~`05_adaboost`~~ | **Dropped by the owner** (not run to completion, not compared) | n_estimators ∈ {100, 300} × learning_rate ∈ {0.1, 0.5} (4) | base `DecisionTreeClassifier(max_depth=2)` |
| `06_xgboost` | `XGBClassifier` | learning_rate ∈ {0.05, 0.1} × max_depth ∈ {3, 6} (4) | 300 trees, `tree_method="hist"`, no `scale_pos_weight`, no early stopping |
| `07_platt_calibrated_winner` | Platt map `sigmoid(a · logit(p) + b)` on the selected model, fitted on the selected grid point's inner out-of-fold predictions within each training fold | none | Kept only if mean Brier improves; isotonic is excluded because its ties can change AP |

## Candidate results

Every AP in this section carries the PCA caveat at the top of the report:
`V1`..`V28` were fitted on both days, so all values are optimistic by an
unknown amount, and equally so for every model.

### Headline: average precision per fold

| Model | Mean AP ± sd | Fold 1 | Fold 2 | Fold 3 | Gain over baseline per fold | Chosen grid point per fold |
| --- | --- | --- | --- | --- | --- | --- |
| `01` baseline | 0.586 ± 0.197 | 0.359 | 0.705 | 0.695 | | C = 1 (fixed) |
| **`02` logistic, tuned C** | **0.793 ± 0.058** | 0.739 | **0.855** | 0.784 | +0.381 / +0.150 / +0.089 | C = 0.001 in all three |
| `03` hist. gradient boosting | 0.788 ± 0.017 | 0.773 | 0.807 | 0.786 | +0.414 / +0.101 / +0.090 | (0.1, 7) / (0.1, 7) / (0.1, 31) |
| `04` random forest | 0.776 ± 0.031 | 0.740 | 0.796 | 0.792 | +0.382 / +0.091 / +0.096 | (200, 8, 10) / (200, 16, 1) / (400, 16, 10) |
| `06` XGBoost | 0.790 ± 0.011 | **0.777** | 0.797 | **0.795** | +0.418 / +0.092 / +0.100 | (0.1, 3) / (0.05, 3) / (0.05, 3) |

Grid points are (learning rate, max leaf nodes) for `03`, (n_estimators,
max_depth, min_samples_leaf) for `04` and (learning rate, max depth) for
`06`.

- **All four candidates are accepted**: each beats the baseline's mean AP
  and also wins **every** fold against it, by at least 0.089.
- **`02` has the highest mean AP and is selected by the rule.** Its margin
  over `06` is 0.003 and over `03` 0.005, far inside the fold spread
  (sd 0.011 to 0.058). Against the other candidates, `02` wins only fold 2,
  by 0.048 or more; it **loses fold 1** to all three (by 0.001 to
  0.037) and **loses fold 3** to `03`, `04` and `06` (by up to 0.011). This
  is the "mean win hides losing folds" case: three folds cannot separate
  `02`, `03` and `06`. What the data does establish is that each of them is
  far better than the baseline.
- **Fold 1 is no longer the weak fold of a candidate by much**: every
  candidate lifts it from 0.359 to 0.739 or more. It is still the lowest
  fold of every candidate.
- **`02`'s C sits on the edge of its grid.** In every fold the inner AP
  rises as C falls (fold 1: 0.637, 0.680, 0.812, 0.832 for C = 1 down to
  0.001), so the inner optimum may lie below 0.001. Testing that is a new
  experiment and would add a fifth comparison.

### Sensitivity views requested by leakage review 1

| View (mean; folds 1 / 2 / 3) | `01` | `02` | `03` | `04` | `06` |
| --- | --- | --- | --- | --- | --- |
| AP (headline) | 0.586 | 0.793 (0.739 / 0.855 / 0.784) | 0.788 (0.773 / 0.807 / 0.786) | 0.776 (0.740 / 0.796 / 0.792) | 0.790 (0.777 / 0.797 / 0.795) |
| AP weighted `1 / copies` | 0.551 | 0.777 (0.709 / 0.838 / 0.783) | 0.773 (0.755 / 0.779 / 0.784) | 0.764 (0.719 / 0.781 / 0.790) | 0.774 (0.760 / 0.769 / 0.794) |
| AP without recurring test rows | 0.586 | 0.793 (0.740 / 0.855 / 0.785) | 0.788 (0.773 / 0.807 / 0.786) | 0.776 (0.740 / 0.796 / 0.792) | 0.790 (0.777 / 0.797 / 0.795) |
| AP, gap 1 h | 0.537 | 0.789 (0.726 / 0.856 / 0.785) | 0.739 (0.701 / 0.751 / 0.765) | 0.770 (0.720 / 0.790 / 0.801) | 0.752 (0.725 / 0.767 / 0.764) |
| AP, gap 6 h | 0.478 | 0.710 ± 0.191 (**0.493** / 0.855 / 0.780) | 0.712 (0.658 / 0.788 / 0.691) | 0.744 (0.658 / 0.794 / 0.779) | **0.753** (0.693 / 0.790 / 0.776) |

The gap runs repeat the inner tuning inside each shortened training fold
(training frauds 103 / 264 / 367 at 1 h, 55 / 217 / 350 at 6 h).

- **Copies.** Weighting by `1 / copies` lowers every candidate by 0.013 to
  0.016 on the mean; `02` loses the most in fold 1 (0.739 → 0.709). The
  ranking of the candidates does not change.
- **Recurring transactions.** The 1,523 and 1,610 recurring test rows of
  folds 1 and 3 (all legitimate) change no candidate's AP by more than
  0.001, flexible models included: no candidate profits from memorizing
  recurring rows.
- **Label delay.** At 1 h, `02` keeps its lead. At 6 h, `02`'s fold 1
  falls to 0.493 (55 training frauds) and its mean falls to 0.710, the
  lowest of the four (`03` 0.712, `04` 0.744, `06` 0.753). If frauds are confirmed hours late, the
  selected model is the most exposed of the four in a short-history window;
  the tree ensembles degrade more gently.

### Calibration under the falling fraud rate

| Model | Brier fold 1 / 2 / 3 | Mean Brier | Mean `p` / observed rate, fold 1 / 2 / 3 |
| --- | --- | --- | --- |
| Constant training rate | 0.00139 / 0.00202 / 0.00124 | 0.00155 | |
| `01` baseline | 0.00108 / 0.00100 / 0.00061 | 0.00090 | 0.80 / 1.07 / 1.11 |
| `02` logistic, tuned C | 0.00112 / 0.00081 / 0.00077 | 0.00090 | 0.96 / 0.99 / 0.94 |
| **`07` = `02` + Platt** | 0.00122 / 0.00067 / 0.00050 | **0.00080** | 0.46 / 1.15 / 1.17 |
| `03` hist. gradient boosting | 0.00051 / 0.00073 / 0.00039 | 0.00054 | 0.65 / 1.16 / 0.79 |
| `04` random forest | 0.00059 / 0.00084 / 0.00045 | 0.00062 | 0.83 / 2.38 / 1.00 |
| `06` XGBoost | 0.00043 / 0.00086 / 0.00039 | 0.00056 | 0.72 / 1.29 / 1.02 |

Every model beats the constant forecast in every fold. The reliability
tables are in each run's `evaluation.json` (key `reliability`).

- **`02` is right on average but compressed.** Its mean `p` is within 6 %
  of the observed rate in every fold, yet it is strongly **under-confident**
  on the risky rows: in fold 1, the 55 rows scored in `[0.01, 0.1)` are 98 %
  fraud (mean `p` 0.031) and the 30 rows in `[0.1, 0.5)` are 90 % fraud
  (mean `p` 0.24); folds 2 and 3 show the same in `[0.1, 0.5)` (94 % and
  97 % fraud at mean `p` 0.24 and 0.27). The heavy penalty (C = 0.001)
  shrinks every coefficient and squeezes the probabilities towards the base
  rate. Its mean Brier equals the baseline's.
- **The tree ensembles are the best calibrated** (mean Brier 0.00054 to
  0.00062), even with no calibration step. They over-predict in fold 2
  (`04` by 2.4 times, `06` by 1.3 times), the window whose fraud rate rose.
  `03` and `06` match the top bin closely in folds 1 and 3 (mean `p` 0.89
  to 0.96 against 0.88 to 0.98 observed).
- **Platt on `02` (`07`) improves the mean Brier from 0.000901 to 0.000799
  (−11 %), so it is kept** under the approved rule. But **fold 1 gets
  worse** (0.00112 → 0.00122): the map fitted on fold 1's short inner
  windows (slope 0.99, intercept −0.85) lowers probabilities that were
  already too low, to 0.46 times the observed rate; in that fold, 1,167
  rows scored in `[0.001, 0.01)` hold 49 frauds (4.2 %). Folds 2 and 3 get
  the expected stretch (slopes 2.79 and 2.63, intercepts 10.4 and 9.9) and
  improve (0.00081 → 0.00067, 0.00077 → 0.00050), but their top bin becomes
  over-confident (mean `p` 0.92 and 0.93 against 0.75 and 0.77 observed).
  This is the risk named in `07`'s design note: the calibration slice is
  the later part of each training fold, and its fraud rate differs again in
  the test window.
- Even after Platt, the selected model's mean Brier (0.00080) is worse than
  that of `03`, `04` and `06` without calibration.

### Business cost under the owner's rule

Decline iff `p > 5 / (Amount + 5)`; cost = missed fraud `Amount` + €5 per
false decline (owner's assumptions). Reported next to AP, **not used to
rank models**.

| Model | Cost € fold 1 / 2 / 3 | Total cost € | Saving vs approve-all | False declines | Frauds caught (of 346) |
| --- | --- | --- | --- | --- | --- |
| Approve everything | 18,526.75 / 10,475.63 / 16,413.23 | 45,415.61 | | 0 | 0 |
| `01` baseline | 6,636.20 / 6,444.13 / 4,336.03 | 17,416.36 | 61.7 % | 375 | 170 |
| `02` logistic, tuned C | 6,141.67 / 5,730.88 / 4,888.31 | 16,760.86 | 63.1 % | 97 | 139 |
| **`07` = `02` + Platt** | 6,997.96 / 5,619.21 / 4,360.80 | 16,977.97 | 62.6 % | 116 | 181 |
| `03` hist. gradient boosting | 3,861.62 / 4,485.88 / 4,352.73 | **12,700.23** | 72.0 % | 88 | 226 |
| `04` random forest | 5,260.97 / 2,816.78 / 5,943.48 | 14,021.23 | 69.1 % | 1,426 | 181 |
| `06` XGBoost | 3,599.15 / 5,463.03 / 4,175.62 | 13,237.80 | 70.9 % | 309 | 224 |

- The selected model (`02`, with or without Platt) is the **most costly**
  candidate under the owner's rule, about €3,500 to €4,300 above `03` and
  `06` over the three windows, and only €440 to €660 below the baseline.
  It declines few transactions (97 false declines in total) but misses
  frauds, because its compressed probabilities rarely cross the threshold.
- Platt catches more frauds (181 against 139) but misses more euros, all
  of it in fold 1 (fold 1 cost +€856; folds 2 and 3 −€112 and −€528).
- `04` misses the fewest euros (€6,891) but pays for 1,426 false declines.
- About 100 frauds per window and a few large ones make these figures noisy
  (scope).

### Slices

**Amount bands** for the selected model (`07`; AP equals `02`'s, declines
differ). AP, frauds, frauds caught, missed fraud €:

| Band | Fold 1 | Fold 2 | Fold 3 |
| --- | --- | --- | --- |
| `0` | 0.962 (7; never declined) | 0.982 (7; never declined) | 0.792 (9; never declined) |
| `(0, 5]` | 0.736 (50; **0 caught**; €56) | 0.867 (30; 24; €8) | 0.849 (48; 36; €19) |
| `(5, 20]` | 0.717 (15; 0; €168) | 0.757 (12; 9; €23) | 0.588 (11; 5; €72) |
| `(20, 100]` | 0.709 (17; 7; €531) | 0.950 (23; 22; €34) | 0.862 (14; 12; €65) |
| `(100, 500]` | 0.756 (37; 16; **€5,154**) | 0.942 (18; 17; €451) | 0.774 (22; 17; €1,410) |
| `> 500` | 0.781 (9; 7; €1,069) | **0.194** (6; 1; **€4,883**) | 0.677 (11; 8; €2,454) |

Uncalibrated `02` catches 0 / 17 / 14 of the `(0, 5]` frauds and 18 / 17 /
16 of the `(100, 500]` frauds.

- **High-value fraud in fold 2 remains the weakest slice for every model.**
  AP in the `> 500` band of fold 2 is 0.194 (`02`), 0.312 (`03`), 0.232
  (`04`) and 0.354 (`06`), against 0.023 for the baseline. The selected model
  catches 1 of those 6 frauds and misses €4,883, 87 % of its fold 2 cost
  after Platt; `04` catches all 6.
- **Fold 1 cost of the selected model** comes from the `(100, 500]` band
  (€5,154 missed after Platt, €4,346 before), where the trees miss €2,044
  to €2,306.
- **Small amounts.** The threshold for `Amount ≤ 5` is `p > 0.5`. The
  compressed `02` never reaches it in fold 1, so all 50 frauds under €5 pass
  (€56). The money is small, but it shows that the selected model's
  probabilities are not usable at face value without calibration.
- **Zero amounts.** 7 / 7 / 9 frauds; every model ranks them well (`02`:
  0.962 / 0.982 / 0.792) and the rule never declines them, so they add
  nothing to cost, whatever the model.

**Repeated rows (`copies > 1`)**: 600 / 275 / 624 test rows with 14 / 16 /
2 frauds. Every candidate ranks them at the top (AP 1.0, except `04` fold 2
at 0.95). On `copies = 1` rows, `02` scores 0.681 / 0.824 / 0.782 (headline
0.739 / 0.855 / 0.784): fold 1 still leans on repeated frauds by 0.058,
much less than the baseline's 0.106. The trees lean on them less (`03`
0.744, `06` 0.750 in fold 1).

**Elapsed hour** (pooled over the three windows, a slice only): hours 2 and
4 (36 and 17 frauds) stay easy for every model (`02` AP 0.970 and 0.931).
Hour 22 (9 frauds) is the weakest for every model: `02` 0.273, `07` 0.213,
`03` 0.509, `04` 0.315, `06` 0.488, baseline 0.132. Pooled AP differs
between `02` and `07` because each fold has its own Platt map, which
changes the order of rows across windows. Per-hour counts are small; full
tables in each `evaluation.json` (`slices.elapsed_hour_pooled`).

**Per fold**: reported throughout.

### Robustness

| Test | `02` (and `07`) | `03` | `04` | `06` |
| --- | --- | --- | --- | --- |
| Noise at 1 % of each input's training spread: largest AP change; decisions flipped per fold | 0.0001; 0 / 0 / 0 (`07`: 0 / 0 / 1) | 0.0024; 4 / 3 / 4 | 0.0028; 10 / 57 / 17 | 0.0028; 2 / 5 / 10 |
| Noise at 10 %: AP change per fold; decisions flipped | −0.002 / +0.001 / −0.000; 4 / 1 / 5 (`07`: 0 / 1 / 7) | −0.009 / −0.012 / −0.013; 11 / 40 / 14 | −0.004 / +0.002 / −0.002; 71 / 257 / 82 | −0.002 / −0.015 / −0.010; 9 / 52 / 52 |

- The selected model is the most stable under input noise; `04` flips the
  most decisions because many of its probabilities sit near the threshold.
- **Invariance on sensitive attributes**: not possible, the data has no
  demographic, card or merchant column (scope). **Invariance on
  non-inputs**: every candidate uses the same graph as the baseline, which
  sees only `log1p_Amount` and `V1`..`V28` (`tests/test_pipeline.py`);
  `Time`, `Class` and `copies` are never inputs.
- **Directional expectation**: not run, as for the baseline: the owner
  states no monotone relation for any input.

### Generalization and feature importance

| Model | Training AP (in-sample), fold 1 / 2 / 3 | Test AP | Reading |
| --- | --- | --- | --- |
| `01` | 0.835 / 0.755 / 0.775 | 0.359 / 0.705 / 0.695 | Fold 1 overfits (gap 0.476) |
| `02` | 0.786 / 0.723 / 0.765 | 0.739 / 0.855 / 0.784 | No overfitting gap; test above training in folds 2 and 3 |
| `03` | 1.000 / 1.000 / 1.000 | 0.773 / 0.807 / 0.786 | Memorizes the training rows, yet the test AP is the most even |
| `04` | 0.964 / 1.000 / 0.950 | 0.740 / 0.796 / 0.792 | Near-memorization |
| `06` | 1.000 / 0.982 / 0.966 | 0.777 / 0.797 / 0.795 | Near-memorization |

C = 0.001 removes the baseline's fold 1 overfit. The trees fit their
training rows almost perfectly; their test AP is what matters, and it is
stable across folds, but the in-sample gap means the outer test windows are
the only valid estimate (no in-sample number is used anywhere for
selection).

Permutation importance (AP drop when one input is shuffled in the test
window, mean over folds):

| Model | Largest drops |
| --- | --- |
| `02` | `V14` 0.223, `V10` 0.021, `V17` 0.016, `V16` 0.012, `V12` 0.012, `V4` 0.010 |
| `03` | `V14` 0.325, `V10` 0.220, `V4` 0.055, `V12` 0.050, `V17` 0.022, `Amount` 0.010 |
| `04` | `V17` 0.077, `V14` 0.068, `V12` 0.016, `V4` 0.014, `V10` 0.014 |
| `06` | `V14` 0.329, `V10` 0.039, `V4` 0.038, `V12` 0.022, `V22` 0.013, `Amount` 0.011 |

The selected model leans on `V14` far more than on anything else; it is
close to a shrunken few-input score. The forest spreads importance over
correlated inputs, so shuffling one input costs it little.

**Feedback to step 4 (features): no change.** As for the baseline, these
importances are measured on the test windows, so dropping or adding inputs
because of them would select on the comparison data. No input is sent back
for removal and none is added; `Time`-derived inputs stay excluded (scope).

## Selected model

**`02_logistic_tuned_c` with the Platt map of `07_platt_calibrated_winner`**,
selected by the pre-registered rule and pending `ml-eval-reviewer` and the
owner's sign-off.

| Item | Value |
| --- | --- |
| Model | `log1p(Amount)` and `V1`..`V28`, standardized on the training rows; `LogisticRegression(C, L2, max_iter=1000)` with C tuned on inner time splits (C = 0.001 in every fold); Platt map fitted on the inner out-of-fold predictions of the selected C |
| Mean AP ± sd (3 folds) | 0.793 ± 0.058 (0.739 / 0.855 / 0.784); baseline 0.586; the PCA caveat applies |
| AP weighted `1 / copies` | 0.777 (0.709 / 0.838 / 0.783) |
| AP at gap 1 h / 6 h | 0.789 / 0.710 (fold 1 at 6 h: 0.493) |
| Mean Brier | 0.00080 after Platt (0.00090 before); fold 1 0.00122, worse than before Platt |
| Cost under the owner's rule (3 windows) | €16,977.97 (approve-all €45,415.61); highest of the candidates |
| Comparisons behind the selection | 4 candidates against the baseline, on the same 3 windows, no untouched holdout |

What the selection does **not** show: that `02` is better than `03` or `06`.
Their mean APs differ by 0.003 to 0.005 with fold spreads up to 0.058, and
`02` loses folds 1 and 3 to them. Under the owner's rule, and on Brier, both
are better than the selected model. The rule chose on mean AP before the
results were seen; changing it now would select on the test windows. The
decision to keep or revisit the rule is the owner's (see the open questions
returned with this step).

## Known limitations

- The PCA caveat: every AP is optimistic by an unknown amount.
- Three test windows of 135, 96 and 115 frauds: fold AP has a large spread,
  the top three candidates are not separable, and euro cost depends on a
  handful of large frauds.
- Selection optimism: the selected mean AP is the best of four on the same
  windows, with no untouched holdout (owner's choice).
- `02`'s C is on the edge of its grid in every fold; the inner optimum may
  lie below 0.001.
- The selected model's probabilities are compressed; Platt fixes folds 2
  and 3 but makes fold 1 worse. The decision rule depends on calibration, so
  its cost is the highest of the candidates.
- Label delay: with a 6-hour gap the selected model's fold 1 falls to 0.493;
  it degrades more than the tree ensembles.
- High-value frauds (> €500) in fold 2 are ranked poorly by every model; the
  selected model misses €4,883 there.
- The decision rule never declines zero-amount transactions, whatever the
  model does.
- The costs, real-time decline and production availability of `V1`..`V28`
  are owner assumptions, not measurements.
- Two days only: no weekly or seasonal drift is measured.
- No skore report or audit exists for any run (see below).

## Runs and locators

All runs are in MLflow, tracking `sqlite:///mlflow.db` at the repository
root, experiment `ml-project` (id 1). Each finished run also wrote
`scratch/results/<stem>/evaluation.json` (not in Git).

| Stem | Run id | Status | Code commit |
| --- | --- | --- | --- |
| `00_heuristic_best_single_input` | `e18bba041f894d5b8f923ecc0b161a15` | finished | `ca5c1a3` (dirty) |
| `01_logistic_baseline` | `452e4e1d7b0f4f8a88c8d22a9d9c199d` | finished | `ca5c1a3` (dirty) |
| `02_logistic_tuned_c` | `e55a7d360a0b475f972b1d0d95a86f82` | finished | `cb36782` (dirty) |
| `03_hist_gradient_boosting` | `6de570b972034044af50ac8d991edd91` | finished | `cb36782` (dirty) |
| `04_random_forest` | `b685bf8e91bc45508d762c1e8125b357` | finished | `cb36782` (dirty) |
| `05_adaboost` | `34fe3a5b516e44558cfb10a3bd66771c` | killed, no metrics (dropped) | `cb36782` |
| `06_xgboost` | `c7af472bd73045fa9ba8b715735384d4` | finished | `cb36782` (dirty) |
| `07_platt_calibrated_winner` (base `02`) | `e156819843d143d38660cf903efc2628` | finished | `430067d` (clean) |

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
and `3d51450f…` with status `FAILED`; they hold no results. By the owner's
decision (option A, `docs/mlflow.md`), the tracked study runs above are the
evaluation of record, and no skore evaluation or audit was run for `02` to
`07`. Re-run the skore evaluation and audit once skore supports the
installed skrub.
