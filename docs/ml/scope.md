# Scope

Status: pass A (scope brief). Modeling decisions are locked in pass B, after
the exploratory data analysis.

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
  compare models. There is no alert budget.
- **Link:**
  - Average precision rewards ranking frauds above legitimate transactions at
    every threshold.
  - A better ranking lets the decision rule below decline more fraud for the
    same number of false declines, which lowers the business cost.
  - Business cost = sum of `Amount` over missed frauds + €5 × false declines.
    It is reported alongside average precision but not used to rank models.
- **Acceptance:** beat a baseline on average precision (owner). No absolute
  recall or precision threshold was given, so sign-off criteria beyond beating
  the baseline are unset. Pass B fixes which baseline.

## Problem framing and objectives

| Item | Framing |
| --- | --- |
| Output type | Binary classification. The output is a fraud probability `p`. |
| Prediction unit | One transaction (one row), scored at authorization. Each row stands alone, and there is no cardholder or merchant key to aggregate on, so scoring stays linear in volume. |
| Inputs at prediction time | `Amount`, `V1`..`V28`. Raw `Time` is relative to this file, so it cannot be reproduced in production as is (see Assumptions). |
| Competing objectives | Stop fraud losses and avoid declining legitimate customers. One label, so one model. The trade-off is set by the cost figures in the decision rule. |
| Decision rule | Decline when `p × Amount > (1 − p) × 5`, i.e. when `p > 5 / (Amount + 5)`. The threshold varies with each transaction's amount, and the rule never declines a zero-amount transaction. `p` must be calibrated for the rule to be meaningful. If the costs change, only the rule changes; the model is not retrained. |

## Important slices

| Slice | Why |
| --- | --- |
| `Amount` bands, including `Amount = 0` | Missed-fraud cost equals amount, so high-value misses dominate, and the rule threshold changes with amount. Zero-amount rows exist (registered minimum €0.00). |
| Day 1 vs day 2 (from `Time`) | Checks stability across the only time span available. |
| Hour of day (derived from `Time`) | Traffic and fraud rate may vary by hour; the EDA should confirm or reject this. |

No demographic, card or merchant slices are possible: those columns are absent.

## Decisions, assumptions and open questions

**Decisions** (owner): the label meaning, the goal, the action on a flag, the
costs, the comparison metric and the acceptance criterion, as recorded in the
sections above. Pass B records the modeling decisions in the journal.

**Assumptions:**

- Owner's assumptions: the real-time decline action and the €5 / `Amount`
  costs. They are not measured, so cost results are estimates.
- From the registered limitations:
  - `V1`..`V28` and `Amount` are assumed to be available at authorization.
    Whether production can reproduce the PCA transform is unknown.
  - Whether the PCA was fitted on all rows, including future test rows, is
    unknown. If it was, every split carries some leakage that the project
    cannot remove; this is reported as a limitation.
  - Two days of data: seasonality and long-term drift cannot be evaluated.
- Raw `Time` is used for ordering and splitting only. At most an hour-of-day
  feature is derived from it (to be settled in step 4).
