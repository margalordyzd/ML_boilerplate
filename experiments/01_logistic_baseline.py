# %% [markdown]
# # 01_logistic_baseline: logistic regression baseline
#
# The reference every later fraud model must beat on mean average precision
# over the three expanding time windows.
#
# **Inputs.** `Amount` and `V1`..`V28` only. `Time` orders the rows and
# defines the folds but is never an input, and neither is anything derived
# from it. The `copies` count is an evaluation weight and slice key, never an
# input.
#
# **Pipeline.**
#
# 1. Load the versioned dataset `transactions-keep@20261204T141009Z` (every
#    row kept) and check it against its lineage digest.
# 2. Mark `Amount`, `V1`..`V28` as the inputs and `Class` as the target before
#    any fitted step; attach the expanding-window split on `Time`
#    (3 refits, gap 0 s, horizon 0 s).
# 3. Replace `Amount` with `log(1 + Amount)`, a fixed per-row formula.
# 4. Standardize the 29 inputs with statistics learned on each fold's
#    training rows only.
# 5. Fit a logistic regression (C = 1, no class weights, no resampling) on
#    each fold's training rows; it outputs the fraud probability `p` the
#    decline rule `p > 5 / (Amount + 5)` needs.
#
# The comparison metric, average precision, is attached to the pipeline.
# There is no imputation step (the loader rejects missing values) and no
# encoding step (there are no categorical inputs).

# %%
"""Declare the unfitted logistic-regression baseline and draw its graph."""

from ml_project import PROJECT_ROOT
from ml_project.pipeline import build_learner

STEM = "01_logistic_baseline"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS = PROJECT_ROOT / "scratch" / "results" / STEM

learner = build_learner()
learner.report(
    eval=False,
    open=False,
    overwrite=True,
    output_dir=RESULTS / "pipeline",
)
learner
