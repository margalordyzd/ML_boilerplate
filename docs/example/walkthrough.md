# Walkthrough: what happened at each step

!!! warning "Example project"
    This page narrates the fraud run. It is a story, not a procedure. For
    instructions use the [Template guide](../guide/getting-started.md). The
    artifacts mentioned here are on the
    [`dev/faud_detection` branch](https://github.com/margalordyzd/ML_boilerplate/tree/dev/faud_detection).

Each block shows what you say or decide, what the agent does, and what you get.
Durations are from this run.

## Step 1, pass A: scope the project (about 1.5 minutes)

- **You say:** "We are starting an ML analysis; start with the first agent,
  `ml-scoper`."
- **Agent:** found the workspace already set up and the dataset already
  registered, and found no goal, metric or cost anywhere in the repository. It
  wrote `docs/ml/scope.md` with five fixed sections and turned each missing
  fact into an open question with 2 to 3 options, a trade-off and a
  recommended default.
- **You decide:** you pasted the dataset description and answered four
  questions in one message (real-time decline; average precision; error costs;
  beat a baseline).
- **Result:** a scope brief that states the decision rule `p > 5/(Amount+5)`
  and lists the slices to evaluate (amount bands, zero amounts, folds, repeated
  rows).

## Step 2: data engineering and EDA (about 9 minutes)

- **Agent:** documented the single source and its snapshot hash, ran the EDA
  once, validated the schema with Pydantic, wrote a loader with 23 tests and
  checked that the raw file's hash still matches its manifest.
- **Findings that shaped later steps:** 1,081 exact duplicate rows (fraud
  repeats about ten times as often as legitimate rows); fraud is mostly small
  (45 % under 5 euros) but cost is concentrated in a few large frauds; day 1
  and day 2 differ (largest KS statistic 0.52); the PCA components were fitted
  on both days.
- **You decide:** whether to commit the EDA HTML (it embeds one raw row), and
  to allow the skills tooling in your permission settings.
- **Surprise:** the skills CLI needed an `agent` dependency group that the
  template lacked. It was added to the template, and `just sync` now includes it.

## Step 1, pass B: lock the modeling decisions (about 3 minutes)

- **Agent:** used the EDA to lock the task in `journal/JOURNAL.md`:
  probabilities; a **time-ordered** split cut on `Time` values (a random split
  would separate the duplicates and hide the day-to-day shift); horizon and gap
  of 0; `Time` as a sort key only; average precision; a logistic-regression
  baseline; 3 folds (4 folds would leave one test window with 45 frauds).
- **You decide:** how "beats the baseline" is judged (higher mean AP), that a
  naive baseline is fine, and to assume production can reproduce the PCA features.

## Step 3: build the training data (about 8 minutes)

- **Agent:** built a splitter (`ExpandingWindowSplit`, now part of the template)
  and two versioned datasets with SHA-256 digests. It kept exact duplicates
  (a time cut keeps them on one side), kept zero amounts as a slice, and used no
  resampling or class weights, because the decision rule needs calibrated
  probabilities.
- **You decide:** whether to hold out a final sign-off window. You took the
  recommended default: no, with selection bias controlled by process instead.

## Leakage review 1 (about 6 minutes): CLEAR

The reviewer rebuilt the real folds and ran Deepchecks on every boundary. It
found no critical issue and seven medium ones, the most important being:

- a `copies` column was computed over a grouping that included the label, so it
  could never be used as a feature (fixed and tested);
- the PCA fitted on both days leaks input structure upstream of the project, so
  every reported number carries a caveat;
- later steps must also report results with a 1-hour and a 6-hour label delay.

## Step 4: features and pipeline (about 10 minutes plus your approval)

- **Agent:** first wrote a **design note** and stopped: *question, motivation,
  method, risks*. It declared the pipeline as `log(1 + Amount)`, a scaler and a
  logistic regression, all fitted **inside each training fold**, with the
  splitter attached to the pipeline.
- **You decide:** approve the note. The main conversation recorded it with
  `design approve`; the agent refused to treat a relayed message as approval.
- **Agent, after approval:** built the pipeline and a **smoke test** that fits
  on the first six hours and predicts the next hour, then stopped at
  **Evaluate / Modify / Stop**. You chose Evaluate.

## Leakage review 2 (about 5 minutes): CLEAR

The reviewer ran the real cross-validation path with a dummy scorer, so no
average precision was seen, and showed that scaler and model coefficients match a
fit on training rows only. Flipping the labels of later rows left earlier folds
bit-identical. Two safeguards were added: a pinned dataset digest and a per-fold
fitting test; the third finding (feature drift between folds) is reported
alongside every result instead.

## Step 5: models (about an hour of agent time, hours of training)

1. **Baseline first.** Mean AP 0.586 ± 0.197, strong in folds 2 and 3, weak in
   fold 1 where its training AP was 0.835 against a test AP of 0.359.
2. **Required sensitivity reports** came from the reviews: AP weighted by
   `1/copies`, AP with 1-hour and 6-hour label delay, AP with and without recurring
   rows, calibration, business cost, and slices.
3. **Where reports are stored.** You chose MLflow. The first skore report then
   failed because skore 0.29.1 and skrub 0.12 are incompatible. You chose to keep
   the MLflow-tracked study as the evaluation of record; the decision is written
   into the template documentation.
4. **Candidates were approved before any ran:** tuned logistic regression, gradient
   boosting, random forest and XGBoost (you added random forest, AdaBoost and XGBoost to the agent's list).
   Tuning used inner time splits built only from each fold's training rows.
5. **AdaBoost** ran for over five hours on one core at its approved grid and was
   killed. You dropped it. The template now says to time a fit and cap the budget first.
6. **XGBoost** needed `brew install libomp` on macOS.
7. **A dropped internet connection** killed the running agent. The training jobs
   continued locally; a new agent finished from the files on disk.
8. **Selection** followed the rule fixed in advance (highest mean AP): the tuned
   logistic model, then Platt calibration (kept because mean Brier improved).

## Evaluation review (about 12 minutes): NOT READY

The reviewer recomputed every headline number from the persisted results and
confirmed they reproduce. It found no leakage but two high findings:

- **The choice is a tie.** A paired bootstrap puts the tuned logistic model
  ahead of XGBoost by +0.003 with an interval of [−0.018, +0.021]. The selected
  model is last of the four on calibration and cost.
- **The Platt map does not transfer** to the model refit on the full fold,
  because logistic regularisation weakens as rows grow.

Its recommendation: sign off XGBoost without calibration as a post-hoc owner
decision, and record the numbers as optimistic. The decision is the owner's, and
the run stops there.

## Time and effort

| Stage | Agent time (approx.) |
| --- | --- |
| Steps 1 to 4 and reviews 1 and 2 | 45 minutes |
| Step 5 (agent time) | about an hour |
| Training jobs | a few minutes to hours each (AdaBoost: over 5 hours, dropped) |
| Evaluation review | 12 minutes |
| Your attention | a short message at each gate |

Agent token use per step ranged from roughly 60 thousand to 300 thousand.

## What we changed in the template because of this run

- `ExpandingWindowSplit`, a time-ordered cross-validator.
- The `agent` dependency group; `just sync` and `just install` include it.
- A shared permission rule for the skills tooling.
- MLflow as the default store for skore reports, and the documented skore and
  skrub limitation.
- A rule that independent candidates run in parallel.
- EDA reports live in `docs/ml/data-analysis/`; `data_analysis/` holds code only.
- These guide pages.
