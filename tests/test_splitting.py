import math

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from ml_project.splitting import ExpandingWindowSplit, describe_folds


def uniform_times(n: int = 400, end: float = 399.0) -> npt.NDArray[np.float64]:
    return np.linspace(0.0, end, n)


def folds(
    splitter: ExpandingWindowSplit, times: npt.ArrayLike
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    values = np.asarray(times, dtype=float)
    return list(splitter.split(values, times=values))


def test_three_folds_expand_and_test_windows_are_equal_and_ordered() -> None:
    times = uniform_times()
    splitter = ExpandingWindowSplit(n_splits=3)
    result = folds(splitter, times)
    assert len(result) == splitter.get_n_splits() == 3
    edges = splitter.window_edges(times)
    assert edges == pytest.approx((0.0, 99.75, 199.5, 299.25, 399.0))
    previous_train = 0
    previous_test_max = -math.inf
    for fold, (train, test) in enumerate(result, start=1):
        assert np.intersect1d(train, test).size == 0
        assert times[train].max() < times[test].min()
        assert times[train].max() < edges[fold] <= times[test].min()
        assert train.size > previous_train
        assert times[test].min() > previous_test_max
        previous_train = train.size
        previous_test_max = times[test].max()
    tested = np.concatenate([test for _, test in result])
    assert np.unique(tested).size == tested.size
    assert set(tested) == set(np.flatnonzero(times >= edges[1]))
    assert times[result[-1][1]].max() == times.max()


def test_rows_sharing_a_time_stay_on_one_side() -> None:
    times = np.repeat(np.arange(0.0, 40.0), 3)
    for train, test in folds(ExpandingWindowSplit(n_splits=3), times):
        assert set(times[train]).isdisjoint(set(times[test]))


def test_row_on_cut_goes_to_test_window() -> None:
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    splitter = ExpandingWindowSplit(n_splits=3)
    assert splitter.window_edges(times) == (0.0, 1.0, 2.0, 3.0, 4.0)
    (train1, test1), (_, test2), (_, test3) = folds(splitter, times)
    assert train1.tolist() == [0]
    assert test1.tolist() == [1]
    assert test2.tolist() == [2]
    assert test3.tolist() == [3, 4]


def test_unsorted_times_give_positions_into_x() -> None:
    times = np.array([3.0, 0.0, 4.0, 1.0, 2.0])
    (train1, test1), *_ = folds(ExpandingWindowSplit(n_splits=3), times)
    assert train1.tolist() == [1]
    assert test1.tolist() == [3]


def test_gap_and_horizon_leave_an_embargo_in_neither_side() -> None:
    times = uniform_times()
    splitter = ExpandingWindowSplit(n_splits=3, gap=10.0, horizon=5.0)
    edges = splitter.window_edges(times)
    for fold, (train, test) in enumerate(folds(splitter, times), start=1):
        assert times[train].max() < edges[fold] - 15.0
        embargo = (times >= edges[fold] - 15.0) & (times < edges[fold])
        assert np.intersect1d(np.flatnonzero(embargo), train).size == 0
        assert np.intersect1d(np.flatnonzero(embargo), test).size == 0


def test_accepts_polars_series_and_dataframe_x() -> None:
    frame = pl.DataFrame({"Time": [0.0, 1.0, 2.0, 3.0, 4.0], "Amount": [1.0] * 5})
    splitter = ExpandingWindowSplit(n_splits=3)
    result = list(splitter.split(frame, times=frame["Time"]))
    assert [test.tolist() for _, test in result] == [[1], [2], [3, 4]]
    assert result[0][0].dtype == np.intp


def test_describe_folds_counts_rows_and_positives() -> None:
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    labels = [1, 0, 1, 0, 1]
    table = describe_folds(ExpandingWindowSplit(n_splits=3), times, labels)
    assert table["train_rows"].to_list() == [1, 2, 3]
    assert table["test_positives"].to_list() == [0, 1, 1]
    assert table["train_positives"].to_list() == [1, 1, 2]


def test_describe_folds_rejects_misaligned_labels() -> None:
    with pytest.raises(ValueError, match="same length"):
        describe_folds(ExpandingWindowSplit(), uniform_times(), [0, 1])


def test_repr_names_settings() -> None:
    assert repr(ExpandingWindowSplit(2, gap=1, horizon=0)) == (
        "ExpandingWindowSplit(n_splits=2, gap=1.0, horizon=0.0)"
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_splits": 0}, "at least 1"),
        ({"n_splits": -2}, "at least 1"),
        ({"n_splits": 2.0}, "must be an int"),
        ({"n_splits": True}, "must be an int"),
        ({"gap": -1.0}, "gap must be finite and non-negative"),
        ({"gap": math.nan}, "gap must be finite"),
        ({"horizon": math.inf}, "horizon must be finite"),
        ({"horizon": "0"}, "horizon must be a number"),
    ],
)
def test_invalid_settings_are_rejected(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ExpandingWindowSplit(**kwargs)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("times", "message"),
    [
        (np.array([]), "must not be empty"),
        (np.array([0.0, np.nan, 2.0]), "missing or non-finite"),
        (np.array([0.0, np.inf, 2.0]), "missing or non-finite"),
        (np.zeros((2, 2)), "one-dimensional"),
        (np.array(["a", "b"]), "must be numeric"),
        (np.array([5.0, 5.0, 5.0]), "positive duration"),
    ],
)
def test_invalid_times_are_rejected(
    times: npt.NDArray[np.generic], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        list(ExpandingWindowSplit().split(np.zeros(len(times)), times=times))


def test_polars_times_with_nulls_are_rejected() -> None:
    times = pl.Series("Time", [0.0, None, 2.0])
    with pytest.raises(ValueError, match="missing values"):
        list(ExpandingWindowSplit().split(np.zeros(3), times=times))


def test_missing_times_are_rejected() -> None:
    with pytest.raises(ValueError, match="times is required"):
        list(ExpandingWindowSplit().split(np.zeros(3)))


def test_groups_are_rejected() -> None:
    times = uniform_times()
    with pytest.raises(ValueError, match="groups is not supported"):
        list(ExpandingWindowSplit().split(times, groups=times, times=times))


def test_misaligned_times_are_rejected() -> None:
    with pytest.raises(ValueError, match="times has 3 values but X has 4 rows"):
        list(ExpandingWindowSplit().split(np.zeros(4), times=[0.0, 1.0, 2.0]))


def test_empty_training_side_is_rejected() -> None:
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    splitter = ExpandingWindowSplit(n_splits=3, gap=1.0)
    with pytest.raises(ValueError, match="Fold 1 has 0 training"):
        folds(splitter, times)


def test_empty_test_window_is_rejected() -> None:
    times = np.array([0.0, 0.1, 0.2, 10.0])
    with pytest.raises(ValueError, match="test rows; both must be non-empty"):
        folds(ExpandingWindowSplit(n_splits=3), times)
