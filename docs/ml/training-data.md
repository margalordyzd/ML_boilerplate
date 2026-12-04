# Training data

Status: step 3 (build the training data). It follows the locked modeling
decisions in the journal (§ Modeling decisions) and the [scope](scope.md).
Every count below was measured on snapshot `20261204T141009Z` with the code
named next to it. No model has been fitted.

One decision is still waiting for the owner: whether to keep a separate
sign-off window ([Open decision](#open-decision-a-separate-sign-off-window)).
Until the owner answers, the default applies: the three locked folds are the
only evaluation.

## Summary

| Item | Choice |
| --- | --- |
| Sampling | Use every row of the extract. No subsampling, no reweighting. |
| Label | `Class` as supplied (1 = fraud). No relabelling, delay or censoring. |
| Exact copies (1,081 rows, 19 frauds) | **Keep** every row. Copies share one `Time`, so no split separates them. Step 5 also reports AP with copies weighted `1 / copies` (sensitivity); `copies` ignores `Class` and is never a model input. |
| Zero amounts (1,825 rows, 27 frauds) | **Keep**. Reported as a slice. |
| Class imbalance | No resampling and no class weights for the baseline. Test windows are never resampled. |
| Augmentation | None. |
| Split | `ExpandingWindowSplit(n_splits=3, gap=0, horizon=0)` on `Time`: 3 expanding refits, test windows of equal duration. |
| Dataset version | `transactions-keep@20261204T141009Z`, Parquet SHA-256 `c0894198…3e8b94af`. |

## Sampling

**Population vs sample.** The model will score every card authorization the
issuer receives, every day, for as long as it is deployed. The sample is two
consecutive days of September 2013 for European cardholders: 284,807
transactions, 492 frauds. How these rows were extracted from the full flow is
unknown (publisher unknown, see [data sources](data-sources.md)).

**Selection-bias risks**, none of which this data can measure:

| Risk | Why it matters | What we do |
| --- | --- | --- |
| Two days only | No weekly cycle, month end, holidays or seasonal fraud campaigns. Weekday unknown. | Report the limitation. Per-fold results show day-to-day variation only. |
| Unknown extraction rule | If the extract is a filtered or sampled subset (for example only approved or only disputed-eligible transactions), the fraud rate and mix differ from production. | Treat the 0.173 % fraud rate as specific to this extract. |
| Transactions already declined by an existing system | Frauds stopped by a current rule may be missing, so the frauds that remain are the ones the old system missed (feedback-loop bias). | Unknown whether a rule existed. Flag for the owner (label question in [data sources](data-sources.md), question 7). |
| Region and period | European cardholders in 2013; fraud patterns change over time. | Results do not transfer to other regions or years without new data. |

**Method: use every row (a census of the extract).** No stratified,
weighted or reservoir sampling is applied, because:

- The whole file fits in memory: it loads and validates in under a second
  (0.19 s measured in step 2), so there is no compute reason to subsample.
- Subsampling legitimate rows would change the fraud rate the model sees,
  which biases the probabilities the decision rule needs (see
  [Class imbalance](#class-imbalance)) and changes the average-precision
  baseline of each window.
- With 492 frauds, dropping any fraud loses scarce signal.

## Labels

| Item | Finding |
| --- | --- |
| Source | `Class` as shipped. How it was assigned (chargeback, cardholder dispute, analyst review) is unknown and the owner has no data on it. Most likely a natural label from later customer or bank behaviour, not a hand label made for this project. |
| Construction | `ml_project.training_data.build_labels`: `Class` unchanged, validated to be 0 or 1. Nothing is derived from other columns. |
| Delay | Unknown. The locked gap is 0 s, which assumes every label is known before the next refit. If fraud is confirmed days later, as chargebacks usually are, the evaluation is optimistic and a real deployment would refit on partly unlabelled recent data. |
| Noise | One-sided noise is likely: unreported fraud is labelled legitimate, never the reverse. No two identical rows disagree on `Class` (0 conflicts among 773 sets of exact copies, and 0 among the 4,383 feature vectors that recur at different times). This shows the labels are consistent with themselves, not that they are correct. |
| Late labels at the end of the file | If labels are delayed, frauds near the end of day 2 would be missing. The last test window has a fraud rate of 0.124 % against 0.139 % and 0.202 % in the earlier windows. That is within the burst-driven variation seen in the EDA, so the data neither shows nor rules out this effect. |
| Cost | None to this project: the labels came with the file. No active, weak or semi-supervised labelling is planned. |

## Duplicates

Measured with `ml_project.training_data.copy_counts` on the full frame, before
any split. A row's `copies` is the number of rows with the same `Time`,
`Amount` and `V1`..`V28`, itself included. `Class` is deliberately not part of
that key, so the count can never depend on the label (leakage review 1, M3).
On this snapshot the count equals the all-column count, because no two rows
with the same time and inputs disagree on `Class`.

| Fact | Value |
| --- | --- |
| Sets of exact copies (all 31 columns equal) | 773 (760 legitimate, 13 fraud) |
| Extra rows beyond the first of each set | 1,081 (1,062 legitimate, 19 fraud) |
| Largest set | 18 copies (legitimate, €1.51 and €7.56, two sets in the same second); fraud: 6 copies of €1.00 |
| Sets whose copies disagree on `Class` | 0 |
| Sets spanning more than one `Time` | 0 (by construction: `Time` is part of the row) |

**Decision: keep every row (`DuplicatePolicy.KEEP`).**

- **No leakage either way.** Copies share one `Time`, and the splitter cuts on
  `Time` values, so every set of copies lands on one side of each fold. This
  is checked by `test_rows_sharing_a_time_stay_on_one_side`.
- **Copies are more likely to be real events.** Frauds repeat at about ten
  times the rate of legitimate rows (3.9 % against 0.37 %), and the largest
  fraud set is six €1.00 charges in one second, which looks like card testing.
  An extraction artifact would most likely not depend on the label. Production
  would score each such authorization, so keeping them mirrors deployment if
  they are real.
- **The effect is a weight, not a leak.** Within a training fold a copy
  counts as an extra example; within a test window all copies get the same
  score, so a repeated fraud counts more than once in AP. Collapsing copies
  would leave 126, 87 and 114 test frauds instead of 135, 96 and 115.
- **The sensitivity check stays cheap.** `TrainingData.copies` holds the size
  of each row's set. Step 5 reports per-fold AP twice: as is, and with sample
  weight `1 / copies`, which scores as if copies were collapsed. The
  `transactions-drop@20261204T141009Z` dataset is built for a full refit
  check if the two differ.
- **The scope slice still exists.** "Rows that repeat an earlier row" is
  `copies > 1`. `copies` is an evaluation weight and slice key, never a
  model input: production cannot know at authorization how many identical
  rows will arrive in the same second.
- **`DROP` stays strict.** The drop policy removes a row only when all 31
  columns, `Class` included, match an earlier row. Rows with the same inputs
  but different labels would both be kept (there are none in this snapshot).

**Recurring feature vectors (not copies).** 4,383 vectors of
`Amount` + `V1`..`V28` occur at two or more different `Time` values (12,456
rows, up to 77 times, all legitimate, never across the day boundary). In
folds 1 and 3, 1,523 and 1,610 test rows (all legitimate) repeat a vector
seen earlier in training; fold 2 has none. These are earlier transactions,
which deployment would also have seen, so this is not future information. It
is reported because a flexible model can memorise them, which favours folds 1
and 3 over fold 2. They are kept.

## Zero amounts

1,825 rows have `Amount` = 0, 27 of them fraud (1.48 %, about 8.6 times the
overall rate). Per test window: 547, 391 and 486 rows with 7, 7 and 9 frauds.

**Decision: keep.** Zero-amount authorizations are plausible real events (for
example card checks, which fraudsters also use to test a card), and
production will score them. The decision rule never declines them and they
add nothing to the euro cost, but they do count in AP. They are reported as
the `Amount = 0` slice the scope already lists. Dropping them would remove
5.5 % of frauds on an assumption we cannot check.

## Class imbalance

| Measure | Value |
| --- | --- |
| Overall | 492 frauds in 284,807 rows (0.173 %), about 1 : 578 |
| First training fold | 146 frauds in 47,397 rows (0.308 %) |
| Test windows | 135 / 97,387 (0.139 %), 96 / 47,432 (0.202 %), 115 / 92,591 (0.124 %) |

**Metric.** Average precision (locked). Its chance level equals each window's
fraud rate (about 0.001 to 0.002), so every report gives the positive count
and fraud rate next to AP. Accuracy and ROC AUC are not used to compare
models.

**Remedy: none for the baseline.**

- The decision rule `p > 5 / (Amount + 5)` needs calibrated probabilities.
  Random undersampling, oversampling and SMOTE give strongly overestimated
  minority probabilities without improving discrimination in logistic
  regression ([van den Goorbergh et al., JAMIA 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395/)),
  and a follow-up across learners found uncorrected models equally or better
  calibrated ([arXiv 2404.19494](https://arxiv.org/abs/2404.19494), a
  preprint).
- AP depends only on the ranking. The evidence above shows imbalance
  corrections rarely improve the ranking and reliably distort the
  probabilities, so the baseline starts without them. Whether class weights
  help AP is a step 5 experiment, not a step 3 default.
- If a later candidate uses class weights, a cost-sensitive loss (for example
  sample weights from `Amount`, as the owner suggests) or resampling, it must
  run inside the training fold through the pipeline, and its probabilities
  must be recalibrated on a later slice of that same training fold.
  Resampling before the split inflates scores
  ([Demircioğlu, Sci. Rep. 2024](https://www.nature.com/articles/s41598-024-62585-z);
  [Vandewiele et al., arXiv 2001.06296](https://arxiv.org/abs/2001.06296)).
- Test windows are never resampled or reweighted, apart from the
  `1 / copies` sensitivity view above.

## Augmentation

None. The inputs are anonymous principal components with no known
invariances (no image, text or audio transform applies), and synthetic frauds
would bias calibration as above. If a later step tries synthetic oversampling,
it runs on training folds only, after the split, inside the pipeline.

## Split

The locked deployment: a model refitted on every labelled transaction so far
scores the next transactions as they arrive. The splitter copies that.

`ml_project.splitting.ExpandingWindowSplit(n_splits=3, gap=0.0, horizon=0.0)`:

- Takes `times` (the `Time` column) as a keyword and cuts on its values, so
  rows sharing a second, including copies, stay together.
- Splits the span from the first to the last `Time` into `n_splits + 1`
  blocks of equal duration. Fold *k* trains on every row before cut *k* and
  tests on block *k + 1*. Rows inside `[cut − gap − horizon, cut)` would be in
  neither side; with the locked gap and horizon of 0 that embargo is empty.
- Uses only the span (minimum and maximum) of `Time`, never features or
  labels. The span is a property of the evaluation design, fixed by the
  snapshot, not a statistic fitted on the data.
- Rejects bad input instead of guessing: missing or misaligned `times`,
  NaN or infinite values, a zero-length span, a `groups` argument (there is no
  group column), invalid `n_splits`, `gap` or `horizon`, and any fold with an
  empty side.

Measured on `transactions-keep@20261204T141009Z` with
`ml_project.splitting.describe_folds`:

| Fold | Train `Time` (s) | Train rows | Train frauds | Test `Time` (s) | Test rows | Test frauds |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 – 43,197 | 47,397 | 146 | 43,199 – 86,395 | 97,387 | 135 |
| 2 | 0 – 86,395 | 144,784 | 281 | 86,398 – 129,593 | 47,432 | 96 |
| 3 | 0 – 129,593 | 192,216 | 377 | 129,594 – 172,792 | 92,591 | 115 |

The cuts are at 43,198 s, 86,396 s and 129,594 s. The second cut is 4 s
before the day boundary (86,400 s), so fold 2 trains on day 1 and tests on
day 2 and shows the shift between days. The table matches the fold counts in
the scope.

| Deployment feature | How the split mirrors it |
| --- | --- |
| Time order | Every training `Time` is before every test `Time` in each fold (tested). |
| Groups | None exist (no card, cardholder or merchant key). Grouped splits are impossible; the only grouping, exact copies, is kept together by the time cut. |
| Horizon and gap | 0 s and 0 s, as locked. |
| Shipped test set | None ships with the data. |
| Refits | 3 expanding refits, as locked. |

**Limitations the split cannot remove:** the principal components were
fitted on both days together, so every fold shares some test information
(scope); and a gap of 0 assumes labels arrive immediately (see
[Labels](#labels)).

### Open decision: a separate sign-off window

**Question for the owner.** Should a final time window be kept aside, never
used to compare or tune models, and scored once at sign-off?

**Context.** The locked acceptance test is "higher mean AP than the baseline
over the three folds". If step 5 compares or tunes several candidates on the
same three windows, the winner's mean AP is slightly optimistic. A separate
window removes that bias but takes frauds from an already small total.

| Option | Layout | Frauds per test window | Trade-off |
| --- | --- | --- | --- |
| **A. No sign-off window (recommended default)** | The locked 3 folds over the full span | 135, 96, 115 | Keeps the locked decision and the largest windows. Selection bias is controlled by process: list the candidates before running them, tune only with inner time splits inside each training fold, report per-fold AP, and let `ml-eval-reviewer` check how many comparisons were made. |
| B. Hold out the last quarter | Sign-off window 129,594 – 172,792 s; 3 folds on the first three quarters | Folds: 131, 112, **48**; first fit has **86**; sign-off: 115 | Clean sign-off number, but one fold has 48 frauds and the first fit 86, so fold AP becomes very noisy. Changes the locked fold layout, so it goes back to `ml-scoper`. |
| C. Use fold 3 as sign-off | Select and tune on folds 1–2 only; score fold 3 once at the end | 135, 96 for selection; 115 for sign-off | Keeps the cut points, but acceptance becomes "fold 3 AP" instead of the 3-fold mean, which changes the owner's acceptance rule. |

**Recommended default: A**, because 492 frauds cannot fill both enough folds
and a meaningful sign-off window. The splitter supports B and C without code
changes (B: pass only rows with `Time` < 129,594; C: score only the third
pair). Until the owner chooses, A applies.

### Step 5 hand-offs from leakage review 1

The locked values do not change: 3 folds, gap 0 s, horizon 0 s. The items
below are sensitivity checks and reporting duties for `ml-model-developer`.

- **Label-delay sensitivity.** Report per-fold AP again with
  `ExpandingWindowSplit(n_splits=3, gap=3_600)` and `gap=21_600`. The test
  windows stay the same; only the most recent training rows are dropped.
  Training frauds per fold become 103, 264 and 367 with a 1-hour gap, and
  55, 217 and 350 with a 6-hour gap (146, 281 and 377 at gap 0).
- **Recurring transactions.** In folds 1 and 3, report per-fold AP with and
  without the test rows whose `Amount` + `V1`..`V28` vector already occurs
  in that fold's training rows (1,523 and 1,610 rows, all legitimate).
- **Fold edges.** Log the five edges from `splitter.window_edges(data.times)`
  (0, 43,198, 86,396, 129,594 and 172,792 s) through the
  `ExperimentTracker`, beside the dataset id and digest.
- **Inner tuning splits.** Any tuning or calibration split inside a fold
  is built only on that fold's training rows, for example
  `ExpandingWindowSplit(n_splits=k).split(X_train, times=times[train_idx])`.
  Its edges then come from training times only.
- **PCA caveat.** Every reported AP states that `V1`..`V28` were fitted on
  both days together, so each test window shares some information with its
  inputs.

## Dataset versions

Built with the `register-ml-data` layout. Files are under `data/`, ignored by
Git; lineage is in `data/processed/lineage.json`.

| Dataset id | Rows | Frauds | Parquet SHA-256 | Use |
| --- | --- | --- | --- | --- |
| `transactions-keep@20261204T141009Z` | 284,807 | 492 | `c08941980a5940ff127d174f07067063756c586dc2496e631ce9d3e40e8b94af` | Training and evaluation (default) |
| `transactions-drop@20261204T141009Z` | 283,726 | 473 | `91abc2fab7dd83fa420a5566f4fa9a62818946d9c3ddb7982d6b039acfb1d833` | Duplicate sensitivity only |

- **Upstream:** source `creditcard-transactions`, SHA-256
  `76274b69…98551a89`, manifest `20261204T141009Z`.
- **Build:** `uv run python -m ml_project.training_data --snapshot
  20261204T141009Z --policy keep --git-commit "$(git rev-parse HEAD)"`. The
  build verifies the raw digest, applies the duplicate policy, and writes
  Parquet in raw file order (so a row's position is its raw row number). It
  replaces the lineage entry for that file. A rebuild with the same code and
  Polars version gives the same digest (checked).
- **Code version:** both entries were rebuilt after the step 3 commit and
  record `cb3cb0b…-dirty`. They are dirty because the `copies` fix from
  leakage review 1 is not committed yet. Rebuild both datasets once it is
  committed, so the lineage names a clean commit. The rebuild after the fix
  gave the same two digests, as expected: `copies` is computed when the data
  is loaded, not stored in the Parquet file.
- **Tracking:** each run logs `dataset_id`, the Parquet SHA-256 and
  `snapshot_id` through `ExperimentTracker.log_params`.

## Materializing train and test for each fold

```python
from ml_project.splitting import ExpandingWindowSplit
from ml_project.training_data import (
    DuplicatePolicy,
    load_training_dataset,
    to_training_data,
)

frame = load_training_dataset("20261204T141009Z", DuplicatePolicy.KEEP)
data = to_training_data(frame)  # inputs, labels, times, copies
splitter = ExpandingWindowSplit(n_splits=3, gap=0.0, horizon=0.0)
for train_idx, test_idx in splitter.split(data.inputs, times=data.times):
    X_train, y_train = data.inputs[train_idx], data.labels[train_idx]
    X_test, y_test = data.inputs[test_idx], data.labels[test_idx]
```

With skrub, attach the splitter to the inputs node:
`X.skb.mark_as_X(cv=splitter, split_kwargs={"times": data.times})`. `Time` is
passed only as `times` and is never in `data.inputs`.

## Code

| Module | Responsibility |
| --- | --- |
| `ml_project.data` | Load the raw snapshot from a manifest, verify its digest, validate the schema. No task logic. |
| `ml_project.training_data` | Duplicate policy and copy counts, label construction, the split into inputs, labels and time key, and the versioned Parquet build with lineage. |
| `ml_project.splitting` | `ExpandingWindowSplit` and `describe_folds`. |

Tests: `tests/test_training_data.py` (copies, including that `copies`
ignores `Class` and is unchanged when labels are flipped, both policies, rows
with the same inputs but different labels kept by `DROP`, zero amounts kept,
labels, missing values rejected, build and load round trip, tampered
data and bad lineage rejected) and `tests/test_splitting.py` (fold order and
expansion, no time overlap, rows sharing a second kept together, the
boundary row going to the test side, the embargo, and rejection of invalid
settings and timestamps).
