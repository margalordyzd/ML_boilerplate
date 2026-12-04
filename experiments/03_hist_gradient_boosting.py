# %% [markdown]
# # 03_hist_gradient_boosting: histogram gradient boosting
#
# One change against `01_logistic_baseline`: the model. Inputs
# (`log1p(Amount)`, `V1`..`V28`) and per-fold standardization are unchanged;
# no class weights or resampling.
#
# **Grid, tuned inside each training fold only:** learning rate in {0.05, 0.1} x max
# leaf nodes in {7, 31}; 200 iterations, L2 1.0, no early stopping. Each point is
# scored by mean average precision on `ExpandingWindowSplit(n_splits=2)`
# built from the fold's own training times; the best point (ties: first)
# is refitted on the whole training fold and scored once on the next window.
#
# The evaluation of record is the tracked study
# (`ML_PROJECT_MLFLOW_ENABLED=true uv run python -m ml_project.study --stem
# 03_hist_gradient_boosting --git-commit <sha>`), with per-fold and mean AP, the
# sensitivity
# views, calibration, cost, slices and robustness. `V1`..`V28` were fitted
# on both days, so every AP is optimistic.

# %%
"""Declare the tuned candidate and the study that evaluates it."""

from ml_project import PROJECT_ROOT
from ml_project.candidates import CANDIDATES, TunedScorer
from ml_project.pipeline import SNAPSHOT_ID, load_baseline_frame
from ml_project.study import run_study

STEM = "03_hist_gradient_boosting"
candidate = CANDIDATES[STEM]
frame = load_baseline_frame(str(PROJECT_ROOT / "data"), SNAPSHOT_ID)

# %%
study = run_study(STEM, lambda: TunedScorer(candidate), frame)
study["summary"]
