import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import skrub

from ml_project.data import (
    AMOUNT_COLUMN,
    PCA_COLUMNS,
    RAW_COLUMNS,
    TIME_COLUMN,
    DataValidationError,
)
from ml_project.pipeline import (
    DUPLICATE_POLICY,
    LOG_AMOUNT_COLUMN,
    N_SPLITS,
    SNAPSHOT_ID,
    build_learner,
    load_baseline_frame,
    log_amount,
)
from ml_project.splitting import ExpandingWindowSplit
from ml_project.training_data import INPUT_COLUMNS, dataset_relative_path

EXPECTED_FEATURES = [LOG_AMOUNT_COLUMN, *PCA_COLUMNS]


def make_frame(n: int = 400, seed: int = 0) -> pl.DataFrame:
    """Synthetic transactions in the raw schema; one fraud every 10 rows."""
    rng = np.random.default_rng(seed)
    columns: dict[str, object] = {
        name: rng.normal(size=n).tolist() for name in PCA_COLUMNS
    }
    columns[TIME_COLUMN] = [float(index) for index in range(n)]
    columns[AMOUNT_COLUMN] = rng.exponential(50.0, size=n).round(2).tolist()
    frame = pl.DataFrame(columns).with_columns(
        pl.Series("Class", [int(index % 10 == 0) for index in range(n)], pl.Int64)
    )
    return frame.select(RAW_COLUMNS)


def inputs(amounts: list[float | None]) -> pl.DataFrame:
    """Model inputs with the given amounts and zero components."""
    columns: dict[str, object] = {AMOUNT_COLUMN: amounts}
    columns.update({name: [0.0] * len(amounts) for name in PCA_COLUMNS})
    return pl.DataFrame(columns, schema_overrides={AMOUNT_COLUMN: pl.Float64})


def test_log_amount_replaces_amount_in_place() -> None:
    result = log_amount(inputs([0.0, 9.0, 25_691.16]))
    assert result.columns == EXPECTED_FEATURES
    assert result[LOG_AMOUNT_COLUMN].to_list() == pytest.approx(
        [0.0, math.log(10.0), math.log1p(25_691.16)]
    )
    assert result.select(PCA_COLUMNS).equals(
        inputs([0.0, 9.0, 25_691.16]).select(PCA_COLUMNS)
    )


def test_log_amount_is_row_wise() -> None:
    whole = log_amount(inputs([1.0, 2.0, 3.0]))
    parts = pl.concat([log_amount(inputs([1.0])), log_amount(inputs([2.0, 3.0]))])
    assert whole.equals(parts)


@pytest.mark.parametrize(
    ("amounts", "message"),
    [
        ([1.0, -0.01], "non-negative"),
        ([1.0, None], "missing"),
        ([1.0, math.inf], "finite"),
        ([1.0, math.nan], "finite"),
    ],
)
def test_log_amount_rejects_invalid_amounts(
    amounts: list[float | None], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        log_amount(inputs(amounts))


@pytest.mark.parametrize(
    "columns",
    [
        [TIME_COLUMN, *INPUT_COLUMNS],
        [*INPUT_COLUMNS, "copies"],
        list(INPUT_COLUMNS[1:]),
        list(reversed(INPUT_COLUMNS)),
    ],
)
def test_log_amount_rejects_other_columns(columns: list[str]) -> None:
    frame = pl.DataFrame({name: [1.0] for name in columns})
    with pytest.raises(ValueError, match="Expected input columns"):
        log_amount(frame)


def test_fitted_steps_see_only_amount_and_components() -> None:
    learner = build_learner()
    learner.fit({"transactions": make_frame()})
    for step in ("standardize", "logistic_regression"):
        fitted = learner.find_fitted_estimator(step)
        assert list(fitted.feature_names_in_) == EXPECTED_FEATURES


def test_predictions_ignore_label_and_time_columns() -> None:
    train, predict = make_frame().slice(0, 300), make_frame(seed=1).slice(0, 50)
    learner = build_learner()
    learner.fit({"transactions": train})
    baseline = learner.predict_proba({"transactions": predict})
    changed = predict.with_columns(
        (1 - pl.col("Class")).alias("Class"),
        (pl.col(TIME_COLUMN) + 99_999.0).alias(TIME_COLUMN),
    )
    assert np.array_equal(baseline, learner.predict_proba({"transactions": changed}))


def test_scaler_statistics_come_from_training_rows_only() -> None:
    frame = make_frame()
    learner = build_learner()
    learner.fit({"transactions": frame.slice(0, 200)})
    scaler = learner.find_fitted_estimator("standardize").transformer_
    position = EXPECTED_FEATURES.index("V1")
    assert scaler.mean_[position] == pytest.approx(frame["V1"].head(200).mean())
    assert scaler.mean_[position] != pytest.approx(frame["V1"].mean())


def test_attached_splitter_is_the_locked_expanding_window() -> None:
    frame = make_frame()
    times = frame[TIME_COLUMN].to_numpy()
    learner = build_learner()
    splits = list(learner.data_op.skb.iter_cv_splits({"transactions": frame}))
    assert len(splits) == N_SPLITS
    previous_train_rows = 0
    for split in splits:
        train_idx, test_idx = split["row_indices_train"], split["row_indices_test"]
        assert times[train_idx].max() < times[test_idx].min()
        assert len(train_idx) > previous_train_rows
        assert list(split["X_train"].columns) == list(INPUT_COLUMNS)
        previous_train_rows = len(train_idx)
    assert splits[0]["row_indices_train"].tolist() == list(range(100))


def test_load_baseline_frame_rejects_a_file_off_the_pinned_digest(
    tmp_path: Path,
) -> None:
    path = tmp_path / dataset_relative_path(SNAPSHOT_ID, DUPLICATE_POLICY)
    path.parent.mkdir(parents=True)
    make_frame().write_parquet(path)
    with pytest.raises(DataValidationError, match="pinned digest"):
        load_baseline_frame(str(tmp_path), SNAPSHOT_ID)


def test_load_baseline_frame_rejects_an_unpinned_snapshot(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="No pinned digest"):
        load_baseline_frame(str(tmp_path), "20990101T000000Z")


def _cross_validate(frame: pl.DataFrame) -> list[skrub.SkrubLearner]:
    """Fit the learner on each locked fold of ``frame``; return fitted learners."""
    results = skrub.cross_validate(
        build_learner(), {"transactions": frame}, return_learner=True
    )
    return list(results["learner"])


def test_cross_validation_fits_each_fold_on_its_training_rows_only() -> None:
    frame = make_frame()
    times = frame[TIME_COLUMN].to_numpy()
    folds = list(ExpandingWindowSplit(n_splits=N_SPLITS).split(times, times=times))
    learners = _cross_validate(frame)
    assert len(learners) == N_SPLITS
    for learner, (train_idx, _) in zip(learners, folds, strict=True):
        scaler = learner.find_fitted_estimator("standardize").transformer_
        assert scaler.n_samples_seen_ == len(train_idx)


def test_corrupting_test_rows_leaves_the_fold_model_unchanged() -> None:
    frame = make_frame()
    times = frame[TIME_COLUMN].to_numpy()
    _, test_idx = next(
        ExpandingWindowSplit(n_splits=N_SPLITS).split(times, times=times)
    )
    in_test = pl.Series(np.isin(np.arange(frame.height), test_idx))
    corrupted = frame.with_columns(
        pl.when(in_test)
        .then(1 - pl.col("Class"))
        .otherwise(pl.col("Class"))
        .alias("Class"),
        *(
            pl.when(in_test)
            .then(pl.col(name) * 100.0)
            .otherwise(pl.col(name))
            .alias(name)
            for name in INPUT_COLUMNS
        ),
    )
    clean = _cross_validate(frame)[0].find_fitted_estimator("logistic_regression")
    dirty = _cross_validate(corrupted)[0].find_fitted_estimator("logistic_regression")
    assert np.array_equal(clean.coef_, dirty.coef_)
    assert np.array_equal(clean.intercept_, dirty.intercept_)
