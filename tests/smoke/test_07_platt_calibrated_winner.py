"""Smoke test for `experiments/07_platt_calibrated_winner.py`.

Candidate: Platt (sigmoid) calibration of the selected model, fitted on the
inner out-of-fold predictions of the first six hours of the real dataset;
scores the next hour with no earlier rows added.
"""

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from ml_project.candidates import TunedScorer, platt_candidate
from ml_project.study import PLATT_BASES, PLATT_STEM
from ml_project.training_data import build_labels

PLATT_BASE = "02_logistic_tuned_c"
"""Model selected by mean average precision over the three folds."""


def test_07_platt_calibrated_winner(
    smoke_windows: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    """One calibrated probability per row, ranking unchanged by calibration."""
    train, predict = smoke_windows
    n_predict_grid_rows = predict.height
    y_true = build_labels(predict).to_numpy()

    scorer = TunedScorer(platt_candidate(PLATT_BASES[PLATT_BASE], PLATT_STEM))
    scorer.fit(train)
    proba = scorer.score(predict)
    raw = TunedScorer(PLATT_BASES[PLATT_BASE])
    raw.fit(train)

    # HARD: one prediction per predict-window row.
    assert proba.shape == (n_predict_grid_rows,), proba.shape
    # SOFT: usable probabilities; the increasing map keeps the AP.
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()
    assert y_true.sum() > 0, "the predict window must contain a fraud"
    smoke_ap = float(average_precision_score(y_true, proba))
    assert smoke_ap > float(y_true.mean())
    assert smoke_ap == float(average_precision_score(y_true, raw.score(predict)))
