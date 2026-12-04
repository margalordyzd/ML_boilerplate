"""Smoke test for `experiments/01_logistic_baseline.py`.

Fits the declared baseline on the first six hours of the real versioned
dataset and scores the next hour, with no earlier rows added to the predict
window, as a refit at authorization would.
"""

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score

from ml_project import PROJECT_ROOT
from ml_project.data import TIME_COLUMN
from ml_project.pipeline import SNAPSHOT_ID, build_learner, load_baseline_frame
from ml_project.training_data import build_labels

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_END_SECONDS = 21_600.0
"""Training rows: ``Time`` before 6 h (12,340 rows, 55 frauds)."""
PREDICT_END_SECONDS = 25_200.0
"""Predict window: the next hour, ``[6 h, 7 h)`` (1,831 rows, 3 frauds)."""

# No cross-validated headline exists yet (journal/01_logistic_baseline.md,
# Status). The soft bound is therefore average precision's chance level, the
# fraud rate of the predict window, rather than a multiple of a CV mean.
# Replace it with a bound from the headline once step 5 records one.


@pytest.fixture
def train_predict_envs() -> tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame]]:
    """Split the real dataset into an earlier training block and the next hour.

    The loader runs for real (lineage digest and schema checked). Each
    environment supplies the loaded rows to the ``transactions`` step, so the
    graph after the loader runs on exactly these rows. The predict
    environment holds only the rows to score, with no earlier history.

    Returns:
        The training environment and the predict environment.
    """
    if not (DATA_DIR / "processed" / "lineage.json").is_file():
        pytest.skip("versioned dataset not built under data/processed")
    frame = load_baseline_frame(str(DATA_DIR), SNAPSHOT_ID)
    time = pl.col(TIME_COLUMN)
    train = frame.filter(time < TRAIN_END_SECONDS)
    predict = frame.filter((time >= TRAIN_END_SECONDS) & (time < PREDICT_END_SECONDS))
    return {"transactions": train}, {"transactions": predict}


def test_01_logistic_baseline(
    train_predict_envs: tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame]],
) -> None:
    """One fraud probability per transaction in the predict window."""
    train_env, predict_env = train_predict_envs
    predict_rows = predict_env["transactions"]
    n_predict_grid_rows = predict_rows.height
    y_true = build_labels(predict_rows).to_numpy()

    learner = build_learner()
    learner.fit(train_env)
    proba = np.asarray(learner.predict_proba(predict_env))

    # HARD: one prediction per predict-window row; two columns, classes 0 and 1.
    assert len(proba) == n_predict_grid_rows, (
        f"got {len(proba)} predictions for {n_predict_grid_rows} rows to score"
    )
    assert proba.shape == (n_predict_grid_rows, 2), proba.shape
    model = learner.find_fitted_estimator("logistic_regression")
    assert list(model.classes_) == [0, 1]

    # SOFT: probabilities are usable numbers and rank frauds above chance.
    fraud_probability = proba[:, 1]
    assert np.isfinite(fraud_probability).all()
    assert ((fraud_probability >= 0) & (fraud_probability <= 1)).all()
    assert y_true.sum() > 0, "the predict window must contain a fraud"
    chance = float(y_true.mean())
    smoke_ap = float(average_precision_score(y_true, fraud_probability))
    assert smoke_ap > chance, (
        f"smoke average precision {smoke_ap:.4f} does not beat the window's "
        f"fraud rate {chance:.4f}; predictions may be broken"
    )
