# %% [markdown]
# # 07_platt_calibrated_winner: Platt calibration of the selected model
#
# The selected model is the candidate with the highest mean average precision
# over the three folds (`02_logistic_tuned_c`, mean AP 0.793). Inside each
# training fold it is tuned as before; a sigmoid map
# `sigmoid(a * logit(p) + b)` is then fitted on the selected grid point's
# inner out-of-fold predictions (`ExpandingWindowSplit(n_splits=2)` on that
# fold's training times) and applied to the refitted model. The map is
# increasing, so the ranking and AP are unchanged: this is not an AP
# comparison. It is kept only if the mean Brier score improves.
#
# The evaluation of record is the tracked study
# (`ML_PROJECT_MLFLOW_ENABLED=true uv run python -m ml_project.study --stem
# 07_platt_calibrated_winner --platt-base 02_logistic_tuned_c --git-commit
# <sha>`). `V1`..`V28` were fitted on both days, so every AP is optimistic.

# %%
"""Declare the calibrated candidate and the study that evaluates it."""

from ml_project import PROJECT_ROOT
from ml_project.candidates import TunedScorer, platt_candidate
from ml_project.pipeline import SNAPSHOT_ID, load_baseline_frame
from ml_project.study import PLATT_BASES, PLATT_STEM, run_study

PLATT_BASE = "02_logistic_tuned_c"
candidate = platt_candidate(PLATT_BASES[PLATT_BASE], PLATT_STEM)
frame = load_baseline_frame(str(PROJECT_ROOT / "data"), SNAPSHOT_ID)

# %%
study = run_study(PLATT_STEM, lambda: TunedScorer(candidate), frame)
study["summary"]
