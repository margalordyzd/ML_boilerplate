# Features

Status: step 4 (feature engineering), as built for the baseline experiment
`01_logistic_baseline`. It follows the locked modeling decisions in the
journal (§ Modeling decisions), the [scope](scope.md), the
[training data](training-data.md) and the
[exploratory data analysis](data-analysis/index.md). The pipeline is
declared and smoke-tested. Its step 5 evaluation is in the
[model report](model-report.md).

## Model inputs

The model sees 29 columns, built from the two inputs the scope locks as known
at authorization: `Amount` and `V1`..`V28`.

| Feature | Source column | Exists at prediction time | Training | Serving | Leakage guard |
| --- | --- | --- | --- | --- | --- |
| `log1p_Amount` | `Amount` (euros) | Yes: the amount is part of the authorization request (owner's assumption) | `log(1 + Amount)`, row by row, then standardized | The same function on the request's amount, then the standardization learned by the deployed refit | Fixed formula, no statistic learned, so the value does not depend on which rows are in a fold. Missing, non-finite or negative amounts are rejected, not filled. |
| `V1`..`V28` | `V1`..`V28` (principal components) | Unknown: production must reproduce the withheld transform (scope assumption, not verified) | Passed through unchanged, then standardized | The same components from the issuer, then the deployed standardization | Used as supplied. The transform behind them was fitted on both days, so every fold shares some test information; this cannot be removed and is a reported limitation. |

**Standardization.** All 29 columns are centred and scaled with a
`StandardScaler` whose means and standard deviations are learned from the
training rows of each fold only, then reused unchanged on that fold's test
window. At serving, the statistics are those of the refit that is deployed.

### Why `Amount` goes on a log scale

`Amount` is strongly right-skewed: mean 88.35, median 22.00, standard
deviation 250.12, maximum 25,691.16. The class difference sits at the low
end: 45 % of frauds are under 5 euros against 24 % of legitimate rows, and
the fraud median is 9.25 ([EDA](data-analysis/index.md#amount-and-the-cost-model)).
On the raw scale a few very large purchases would dominate the one `Amount`
coefficient of the linear baseline. `log(1 + Amount)` keeps zero amounts at 0
and keeps the order of amounts, so the amount-based slices and the decision
rule, which use the raw `Amount`, are unaffected.

## Columns that are not inputs

| Column | Role | Why it is excluded |
| --- | --- | --- |
| `Time` | Sort key: passed to the splitter as `times` only | Seconds since the first row of this file, with no clock origin, so it cannot be reproduced at authorization. |
| Hour of day (from `Time`) | Not built | Rejected: the EDA measured it on the full data, over two observations per hour, and `Time` has no clock origin, so it would be an elapsed-time hour, not a wall-clock hour. It stays an evaluation slice (scope). |
| `copies` | Evaluation weight (`1 / copies`) and slice key, step 5 | Counts rows sharing `Time` and inputs, which is not known at authorization. It is computed by `to_training_data` but never selected into the inputs. |
| `Class` | Target | The label. |

## Steps not used

| Step | Decision |
| --- | --- |
| Missing-value imputation | None. The data has no missing values and the loader and `log_amount` reject any. An imputer would never see a missing value in training and would silently fill gaps at authorization. |
| Categorical encoding or hashing | None. There are no categorical inputs. |
| Discretization | None. The baseline keeps the inputs continuous. |
| Feature crosses | None. Out of scope for the baseline. |
| Class weights or resampling | None (see [training data](training-data.md#class-imbalance)): the decision rule needs probabilities at the natural fraud rate. |
| Feature selection | None. All 29 inputs are kept. |

## Pipeline

The pipeline is a skrub DataOps graph in `src/ml_project/pipeline.py`
(`build_learner`). Its layers are:

1. **Source.** The learner takes the `data/` folder as its `data_dir` input.
   `load_baseline_frame` loads `transactions-keep@20261204T141009Z` after
   checking its Parquet file against the digest pinned in
   `ml_project.pipeline.DATASET_SHA256` (`c0894198…3e8b94af`) and then
   against its lineage entry. A rebuild that changes the rows fails instead
   of silently changing results; any other snapshot is rejected. `to_training_data` then separates inputs,
   labels, `Time` and `copies`. Both steps are row-wise or exact-row
   identities: nothing is fitted on the full frame.
2. **Inputs and target.** The inputs (exactly `Amount`, `V1`..`V28`) are
   marked as `X`, and `Class` as `y`, before any fitted step. The locked
   splitter, `ExpandingWindowSplit(n_splits=3, gap=0.0, horizon=0.0)`, is
   attached to `X` with `Time` as its `times` argument.
3. **Features and model, fitted per fold.** `log_amount` (stateless,
   `.skb.apply_func`) → `StandardScaler` (`.skb.apply`) →
   `LogisticRegression(C=1.0, max_iter=1000)` (`.skb.apply`), with no class
   weights. The higher iteration limit only lets the solver converge.
   Average precision is attached as the pipeline's score.

The learner predicts fraud probabilities with `predict_proba`. Column 1 is
`P(Class = 1)`, the `p` in the decision rule `p > 5 / (Amount + 5)`.

`experiments/01_logistic_baseline.py` declares the unfitted learner and
writes its graph to `scratch/results/01_logistic_baseline/pipeline/` (not
in Git).

## Tests

| Test | Checks |
| --- | --- |
| `tests/smoke/test_01_logistic_baseline.py` | On the real dataset: fits on rows with `Time` < 21,600 s (12,340 rows, 55 frauds), predicts the next hour (1,831 rows, 3 frauds) with no earlier rows added. Exactly one probability pair per row, classes `[0, 1]`, finite values in [0, 1], and average precision above the window's fraud rate, which is average precision's chance level. |
| `tests/test_pipeline.py` | The loader rejects a file off the pinned digest and an unpinned snapshot. Through `skrub.cross_validate` on synthetic data, each fold's scaler has seen exactly that fold's training rows, and corrupting fold 1's test rows (labels flipped, inputs scaled) leaves fold 1's coefficients unchanged. The fitted scaler and model see exactly `log1p_Amount` and `V1`..`V28`, never `Time` or `copies`. Predictions are unchanged when `Class` and `Time` change in the rows scored. Scaler statistics come from the training rows only. The attached splitter gives 3 expanding folds with every training time before every test time. `log_amount` is row-wise and rejects negative, missing, infinite or NaN amounts and any other column set. |

## Open points for later steps

- **Serving input (step 6).** The learner's source is the labelled
  training dataset, so the rows it scores must have the full raw schema,
  including `Time` and `Class`. Their values do not change predictions
  (tested), but the deployment entry point needs its own input binding for
  `Amount` and `V1`..`V28` that reuses `log_amount` and the fitted scaler and
  model.
- **Copy weights (step 5, done).** The `1 / copies` view is computed outside
  the graph by `ml_project.evaluation.fold_metrics` from each test window's
  own rows; it never reaches the model. Results: [model report](model-report.md).
- **Calibration (step 5, measured).** No calibration step is in the
  baseline. The [model report](model-report.md) measures it per fold; a
  Platt-calibrated candidate is listed there.
- **Step 5 feedback: no feature change.** See the
  [model report](model-report.md#generalization-and-feature-importance).
