# 07_platt_calibrated_winner

## Question / hypothesis

Does Platt (sigmoid) calibration, fitted inside each training fold, improve the selected model's Brier score and reliability without changing its ranking?

## Motivation

- **Sourcing strategy:** user
- **Source(s):**
  - Owner-approved candidate list, step 5
    (`docs/ml/model-report.md` § Candidates).
- **Why this matters:** The owner's rule `p > 5 / (Amount + 5)` needs calibrated probabilities, and the baseline's top probability bins are over-confident; tree ensembles are often worse.

## Method

- **Files touched:** `src/ml_project/candidates.py`, `src/ml_project/study.py`, tests, `experiments/07_platt_calibrated_winner.py`, `tests/smoke/test_07_platt_calibrated_winner.py`
- **Change versus baseline (or previous experiment):** The model selected among the baseline and candidates 02 to 06 (its own tuned settings) is wrapped in `CalibratedClassifierCV(method="sigmoid", ensemble=False)` whose calibration data are the inner out-of-fold predictions of `ExpandingWindowSplit(n_splits=2)` on that fold's training times. Platt scaling is monotone, so AP is unchanged up to ties: this is **not** an AP comparison. It is kept only if mean Brier improves.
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
- **Out of scope for this experiment:** Isotonic calibration (it creates ties and could change AP); recalibrating on any outer test window.
- **Pipeline:** <!-- results-embed: pipeline -->

## Risks / things that could invalidate the result

- The calibration slice is the later part of each training fold; with a falling fraud rate it may calibrate to a rate that differs again in the test window.
- If no candidate beats the baseline, the baseline itself is calibrated.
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
