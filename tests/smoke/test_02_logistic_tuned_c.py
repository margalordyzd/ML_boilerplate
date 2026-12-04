"""Smoke test for `experiments/02_logistic_tuned_c.py`.

Candidate: logistic regression with C tuned per fold.

Tunes the candidate on inner time splits of the first six hours of the real
dataset, refits it there, and scores the next hour with no earlier rows added.
"""

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from ml_project.candidates import CANDIDATES, TunedScorer
from ml_project.training_data import build_labels


def test_02_logistic_tuned_c(smoke_windows: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    """One fraud probability per transaction in the predict window."""
    train, predict = smoke_windows
    n_predict_grid_rows = predict.height
    y_true = build_labels(predict).to_numpy()

    scorer = TunedScorer(CANDIDATES["02_logistic_tuned_c"])
    scorer.fit(train)
    proba = scorer.score(predict)

    # HARD: one prediction per predict-window row.
    assert proba.shape == (n_predict_grid_rows,), proba.shape
    # SOFT: usable probabilities that rank frauds above chance.
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()
    assert y_true.sum() > 0, "the predict window must contain a fraud"
    chance = float(y_true.mean())
    smoke_ap = float(average_precision_score(y_true, proba))
    assert smoke_ap > chance, f"smoke AP {smoke_ap:.4f} <= fraud rate {chance:.4f}"
    assert scorer.details["selected_params"]
