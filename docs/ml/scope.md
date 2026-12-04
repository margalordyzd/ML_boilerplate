# Scope

Status: pass B. The modeling decisions are locked in the journal
(§ Modeling decisions), using the [exploratory data analysis](data-analysis/index.md).

## Project context

Owner-supplied:

- **Goal:** credit card companies must recognize fraudulent transactions so
  that customers are not charged for items they did not purchase.
- **Dataset:** card transactions by European cardholders, September 2013,
  over two days. Registered as source `creditcard-transactions`. Publisher,
  licence and download URL are unknown.
- **Inputs:** numerical only.
  - `V1`..`V28` are PCA principal components. The original features and their
    background are withheld for confidentiality.
  - `Time` is the seconds elapsed since the first transaction in the dataset.
  - `Amount` is the transaction amount, in euros. The owner notes it can be
    used for example-dependent cost-sensitive learning.
  - The data has no cardholder, card or merchant identifier and no absolute
    timestamp.
- **Target:** `Class` (1 = fraud, 0 otherwise).

Facts checked at registration:

| Fact | Value |
| --- | --- |
| Snapshot | manifest `20261204T141009Z`, SHA-256 `76274b69…98551a89` |
| Rows × columns | 284,807 × 31 |
| Frauds (`Class = 1`) | 492 (0.172 %) |
| Missing values | 0 |
| `Time` range | 0–172,792 s (about two days) |
| `Amount` range | €0.00–€25,691.16 |

## Business goal and metric link

- **Business outcome:** fewer fraudulent charges reach customers, at a low
  cost in declined legitimate purchases.
- **Action on a flag:** the transaction is declined in real time (owner's
  assumption).
- **Failure costs** (owner's assumptions, not measured):

  | Error | Meaning | Cost |
  | --- | --- | --- |
  | False negative | A fraud is approved and charged | The transaction `Amount` |
  | False positive | A legitimate purchase is declined | €5 |

- **ML metric:** average precision (area under the precision-recall curve) to
  compare models (owner). There is no alert budget.
- **Link:**
  - Average precision rewards ranking frauds above legitimate transactions at
    every threshold.
  - A better ranking lets the decision rule below decline more fraud for the
    same number of false declines, which lowers the business cost.
  - Business cost = sum of `Amount` over missed frauds + €5 × false declines.
    It is reported alongside average precision but not used to rank models.
- **Acceptance** (owner): higher mean average precision than the baseline over
  the three folds. No absolute recall or precision threshold was given.
  - With about 100 frauds per test window, a mean-AP win can hide a losing
    fold, so per-fold AP is still reported.

## Problem framing and objectives

| Item | Framing |
| --- | --- |
| Output type | Binary classification. The output is a fraud probability `p`. |
| Prediction unit | One transaction (one row), scored at authorization. Each row stands alone, and there is no cardholder or merchant key to aggregate on, so scoring stays linear in volume. |
| Inputs at prediction time | `Amount`, `V1`..`V28`. `Time` orders and splits rows only: it is relative to this file and has no clock origin, so neither it nor an hour-of-day feature can be reproduced at authorization. |
| Competing objectives | Stop fraud losses and avoid declining legitimate customers. One label, so one model. The trade-off is set by the cost figures in the decision rule. |
| Decision rule | Decline when `p × Amount > (1 − p) × 5`, i.e. when `p > 5 / (Amount + 5)`. The threshold varies with each transaction's amount, and the rule never declines a zero-amount transaction. `p` must be calibrated for the rule to be meaningful. If the costs change, only the rule changes; the model is not retrained. |

## Important slices

| Slice | Why |
| --- | --- |
| `Amount` bands, including `Amount = 0` | Missed-fraud cost equals amount, so high-value misses dominate (top 10 % of frauds hold 61 % of fraud amount), and the rule threshold changes with amount. 27 frauds have `Amount = 0` and can never be declined. |
| Test window (fold) | Day 1 and day 2 differ (largest KS 0.52, `V3`) and fraud arrives in bursts, so each fold's result is reported, not only the mean. |
| Elapsed hour of day | Folded hours 2 and 4 have fraud rates of 1.71 % and 1.04 % against 0.173 % overall, on two observations per hour. Evaluated as a slice, not used as a feature. |
| Rows that repeat an earlier row | 1,081 rows, 19 of them fraud (about ten times the legitimate repeat rate). Shows whether scores depend on repeated frauds. |

No demographic, card or merchant slices are possible: those columns are absent.

## Decisions, assumptions and open questions

**Owner decisions:** the label meaning, the goal, the action on a flag, the
costs, the comparison metric and the acceptance criterion, as recorded above.

**Modeling decisions (pass B, locked in the journal):**

| Decision | Value | Why |
| --- | --- | --- |
| Prediction goal | Probabilities | The decision rule needs a calibrated `p`. |
| Deployment and split | Time: train on earlier rows, test on the next window, cut on a `Time` value | Production scores future transactions. A time cut keeps identical rows (same `Time`) on one side and exposes the day-to-day shift; a random split would put copies of repeated frauds on both sides and hide the shift. |
| Horizon and gap | 0 s and 0 s | The label belongs to the transaction scored now. Two days cannot simulate a realistic label delay. |
| Time role | Ordering only | No clock origin, so no time feature can be reproduced at authorization. |
| Comparison metric | Average precision | Owner. |
| Baseline | Logistic regression on `Amount` and `V1`..`V28` | The owner has no production fraud rule and asked for a naive baseline. This is the simplest model that uses every input and emits probabilities. A single-input score would mean picking the input from correlations that include the test windows. A constant-score model has AP equal to the fraud rate (about 0.002) and would make acceptance trivial. |
| Folds | 3 expanding-window refits, test windows of equal duration | Test windows hold 135, 96 and 115 frauds; the first fit has 146 frauds. Four or more folds leave a window with 45 frauds; one fold gives no spread. The second cut falls at the day boundary, so the shift is measured. |

**Assumptions and limitations:**

- The real-time decline and the €5 / `Amount` costs are the owner's
  assumptions, not measurements, so cost results are estimates.
- Production can compute `V1`..`V28` and `Amount` at authorization (owner's
  assumption, not verified).
- The PCA was fitted on both days together (EDA). Every split shares that fit,
  so some test information sits in the inputs. It cannot be removed and is
  reported as a limitation.
- Gap 0 assumes labels are known before the next refit. The label source and
  its delay are unknown, and the owner has no data on them. If frauds are
  confirmed late, the evaluation is optimistic.
- What the 1,081 repeated rows and the 1,825 zero amounts mean is unknown, and
  the owner has no data on it. Step 3 decides how to handle them (keep, drop
  or group).
- Each test window holds about 100 frauds, so average precision and especially
  euro cost are noisy. Two days cannot show seasonality or long-term drift.

**Open questions:** none blocking modeling.
