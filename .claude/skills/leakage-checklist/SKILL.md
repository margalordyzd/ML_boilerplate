---
name: leakage-checklist
description: "Use when reviewing ML code, data splits, or feature engineering for data leakage: preprocessing fitted before the split, group or time overlap between train and test, duplicates across splits, target-derived or future features, and cross-validation without a pipeline. Includes a Deepchecks train-test runner."
argument-hint: "<experiment stem, pipeline module, or split files>"
---

# Leakage checklist

Assume leakage exists until each item below is ruled out with evidence from
the code or the actual splits. A clean Deepchecks run does not prove the code
is leak-free; a code finding does not need Deepchecks to confirm it.

## 1. Locate what to review

- Locked decisions: `journal/JOURNAL.md` § Modeling decisions (deployment,
  validation scheme, groups, time column, horizon) and the design note
  `journal/<stem>.md`.
- Data facts: `data_analysis/data_analysis.md` (time columns, entity IDs,
  duplicates, suspicious target correlations).
- Code: `src/<pkg>/`, `experiments/NN_*.py`, `tests/smoke/`, and any
  training-data or feature modules named in `docs/ml/`.

## 2. Code review — ask for each item: can test or future information reach training?

| # | Leak | Where to look | Evidence of a problem |
|---|------|---------------|-----------------------|
| L1 | Random split of time-ordered data | splitter / `cv=` on `mark_as_X`, `train_test_split`, `KFold(shuffle=True)` | Time column exists or deployment predicts the future, but split is not date-based |
| L2 | Statistics from the full dataset | scalers, imputers, encoders, target encoders, feature selection, PCA, vocabularies | `.fit`/`.fit_transform` on full data before the split; stateful step attached with `.skb.apply_func` instead of `.skb.apply` |
| L3 | Duplicates or near-duplicates across splits | dedup logic, augmentation, joins that fan out rows | Dedup after splitting, augmentation before splitting, exploding joins |
| L4 | Group overlap | entity IDs (user, patient, device, session) | Same entity in train and test; `GroupKFold` missing or `groups` not routed via `split_kwargs` |
| L5 | Target-derived features | features computed from, or after, the label | Columns recorded after the outcome (refunds, status changes, resolution codes); very high single-feature score |
| L6 | Features unavailable at prediction time | loaders and Layer-1 sources | Look-ahead `shift(-n)`, windows centred or right-aligned past the cutoff, horizon baked into the loader, side tables without as-of joins |
| L7 | CV without a pipeline | `cross_val_score`, `cross_validate`, manual fold loops | Preprocessing outside the estimator/DataOps graph that CV refits per fold |
| L8 | Test data used in development | notebooks, threshold tuning, feature selection | Any decision made with the held-out test set or with all folds' scores before the final run |
| L9 | Sampling or resampling before the split | SMOTE, over/undersampling, stratified resampling | Resampling applied to the full dataset rather than inside the training fold |

## 3. Data review — run Deepchecks on the actual splits

Materialize the real train and test (or each CV fold's train/validation)
rows produced by the project's splitter into ignored files, for example
`reports/reviews/<stem>/train.parquet` and `test.parquet`, using a throwaway
script in `reports/reviews/<stem>/`. Do not edit tracked files. Then run:

```bash
uv run --no-project --python 3.12 \
  .claude/skills/leakage-checklist/scripts/train_test_checks.py \
  --train reports/reviews/<stem>/train.parquet \
  --test reports/reviews/<stem>/test.parquet \
  --label <target> [--date-col <ts>] [--index-col <row id>] \
  [--group-col <entity id> ...] [--cat-features a,b] \
  --out-dir reports/reviews/<stem>
```

The script runs the Deepchecks train-test validation suite, a train-set
feature/label predictive-power check (target leakage), and group-overlap
checks. It writes `findings.json` and an HTML report (large) and exits 1 when
a CRITICAL or HIGH check fails. Dependencies are pinned in the script and run
in an isolated environment; the project is not modified.

- For CV, check at least the first and last fold; for date-based splitters
  check every fold boundary.
- Drift findings (MEDIUM) are expected for a time split. Report them as
  context for evaluation, not as leakage.
- If the splits cannot be materialized (no data, no locked splitter), say so
  and report the code review only. Never claim Deepchecks ran.

## 4. Report

Report each finding as `CRITICAL`, `HIGH`, or `MEDIUM` with `file:line`, the
leak (L1–L9 or Deepchecks check name), the evidence, and a concrete fix.

- **CRITICAL** — test or future information demonstrably reaches training
  (overlap, full-data fit, target-derived feature in use). Blocks evaluation.
- **HIGH** — likely leakage that needs a fix or a written justification
  (suspicious feature, missing group routing, unverified as-of join).
- **MEDIUM** — risk or missing safeguard (no dedup check, drift worth noting).

End with a verdict: `BLOCKED` (any CRITICAL or HIGH) or `CLEAR`, plus the
list of checks that could not be run and why.
