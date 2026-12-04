"""Shared real-data windows for the candidate smoke tests."""

import polars as pl
import pytest

from ml_project import PROJECT_ROOT
from ml_project.data import TIME_COLUMN
from ml_project.pipeline import SNAPSHOT_ID, load_baseline_frame

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_END_SECONDS = 21_600.0
"""Training rows: ``Time`` before 6 h (12,340 rows, 55 frauds)."""
PREDICT_END_SECONDS = 25_200.0
"""Predict window: the next hour, ``[6 h, 7 h)`` (1,831 rows, 3 frauds)."""


@pytest.fixture(scope="session")
def smoke_windows() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load the pinned dataset and cut an earlier training block and the next hour.

    Returns:
        The training rows and the rows to score, with no earlier history added
        to the predict window.
    """
    if not (DATA_DIR / "processed" / "lineage.json").is_file():
        pytest.skip("versioned dataset not built under data/processed")
    frame = load_baseline_frame(str(DATA_DIR), SNAPSHOT_ID)
    time = pl.col(TIME_COLUMN)
    train = frame.filter(time < TRAIN_END_SECONDS)
    predict = frame.filter((time >= TRAIN_END_SECONDS) & (time < PREDICT_END_SECONDS))
    return train, predict
