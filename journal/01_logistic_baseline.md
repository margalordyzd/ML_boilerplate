# 01_logistic_baseline

## Question / hypothesis

How well does a plain logistic regression on `Amount` and `V1`..`V28` rank frauds in the next time window (mean average precision over the three expanding-window folds), as the reference every later candidate must beat?

## Motivation

- **Sourcing strategy:** user
- **Source(s):**
  - Journal § Modeling decisions (locked): baseline "logistic regression on
    Amount and V1..V28", metric average precision, 3 time folds.
  - `docs/ml/scope.md` § Business goal and metric link — acceptance is
    "higher mean average precision than the baseline over the three folds".
- **Why this matters:** no candidate can be accepted until this number
  exists, and the owner has no production fraud rule to compare against. It
  is also the first check of whether a simple model's probabilities are good
  enough for the amount-dependent decline rule `p > 5 / (Amount + 5)`.

## Method

- **Files touched:** `src/ml_project/pipeline.py` (new: the pipeline
  declaration), `experiments/01_logistic_baseline.py`,
  `tests/smoke/test_01_logistic_baseline.py`, `docs/ml/features.md`,
  `zensical.toml` (navigation).
- **Change versus baseline (or previous experiment):** this is the baseline.
  The pipeline, in order:
  1. **Source.** The versioned dataset `transactions-keep@20261204T141009Z`
     (every row kept, duplicates included), loaded and checked against its
     lineage digest. The data folder is a pipeline input, not a fixed path.
  2. **Inputs and target, marked before any fitted step.** Inputs are exactly
     `Amount` and `V1`..`V28`; the target is `Class`. `Time` is passed only to
     the splitter as the sort key and is never an input. The `copies` count
     is never an input (it is an evaluation weight and slice key only). No
     `Time`-derived input such as hour of day.
  3. **`Amount` on a log scale.** `log(1 + Amount)` replaces `Amount`. The
     exploratory analysis shows `Amount` is strongly right-skewed (mean 88.35,
     median 22.00, standard deviation 250.12, maximum 25,691.16), and the
     class difference sits at the low end: 45 % of frauds are under 5 euros
     against 24 % of legitimate rows (fraud median 9.25). On the raw scale a
     handful of very large purchases would dominate the one `Amount`
     coefficient, while the analysis already reads `Amount` on a
     `log10(Amount + 1)` axis. The transform is per row with a fixed constant, so
     it learns nothing from the data and gives the same result in training
     and at authorization. Zero amounts map to 0. `V1`..`V28` are left as they
     are.
  4. **Standardization fitted inside each training fold.** Means and standard
     deviations of the 29 inputs are learned on the training rows of each
     fold only and reused unchanged on that fold's test window. The
     components have very different spreads, and the regularized logistic
     fit needs comparable scales.
  5. **Logistic regression fitted inside each training fold**, with the
     library's default L2 penalty strength (C = 1), no class weights and no
     resampling, so it learns at the natural fraud rate. The iteration limit
     is raised only so the solver converges; nothing is tuned.
  6. **Missing values:** none exist in the data, and the loader rejects any
     missing value. There is no imputation step: an imputer would never see a
     missing value in training and would silently fill gaps at authorization
     instead of failing.
  7. **No categorical inputs** exist, so there is no encoding step.
- **Calibration:** no separate calibration step. A logistic regression
  trained without reweighting estimates the fraud probability directly; how
  well it does so in each later window is measured, not assumed.
- **Cross-validation:** the scheme locked under Modeling decisions
  in the journal.
- **Out of scope for this experiment:** class weights, resampling and
  cost-sensitive weights from `Amount`; any extra calibration step; any other
  learner; hyperparameter search; any input built from `Time`, including hour
  of day; duplicate handling other than keeping every row; a separate
  sign-off window.
- **Pipeline:** <!-- results-embed: pipeline -->

## Risks / things that could invalidate the result

- The fraud rate falls from 0.308 % in the first training fold to 0.124 %
  to 0.202 % in the test windows. Probabilities learned on an earlier, more
  fraudulent period may run high in later windows, which would make the
  decline rule refuse too many purchases even if the ranking is good.
- Each test window holds about 100 frauds (135, 96 and 115) and fraud
  arrives in bursts, so a fold's average precision can move a lot with a few
  frauds; the mean can hide a weak fold.
- `V1`..`V28` were fitted on both days together, so every fold shares some
  test-period information in its inputs. This cannot be removed and makes
  every model, this one included, slightly optimistic.
- Putting `Amount` on a log scale is a representation choice made for this
  baseline. Later candidates must be compared against this exact pipeline,
  not against a raw-`Amount` variant.

## Status

- **State:** done
- **Approved by user on:** 2026-12-04
- **Headline result:** mean average precision 0.586 over the three folds (0.359 / 0.705 / 0.695, sd 0.197); chance 0.0016; best-single-input heuristic 0.566 (0.540 / 0.665 / 0.494). Inputs `V1`..`V28` were fitted on both days, so every AP is optimistic.
- **Persisted report:** mlflow · tracking: sqlite:///mlflow.db · experiment: 1 · run: 452e4e1d7b0f4f8a88c8d22a9d9c199d
- **Audit findings:** n/a — audit not run: no skore report can be stored (skore 0.29.1 with skrub 0.12, owner option A); the tracked study is the evaluation of record (`docs/mlflow.md`, Known limitation)
- **Implication for next iteration:** fold 1 overfits (training AP 0.835 against test 0.359, unstable coefficients) and collapses under a label-delay gap, so a per-fold tuned regularisation strength comes first; the top probability bins are over-confident, so calibration is worth testing. Details: `docs/ml/model-report.md`.

## Notebooks

### Evaluation notebook

### Audit notebook
