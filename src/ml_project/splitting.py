"""Time-ordered cross-validation that mirrors the locked deployment.

Deployment scores each transaction at authorization with a model refitted on
every earlier labelled transaction. :class:`ExpandingWindowSplit` copies that:
each fold trains on all rows before a cut on the ``Time`` value and tests on
the next window of equal duration. Cuts fall on time values, never on row
positions, so rows that share one second (including exact copies) always land
on the same side.

The splitter follows the scikit-learn cross-validator contract (``split`` and
``get_n_splits``) and takes the timestamps as the ``times`` keyword, so it can
be attached with ``X.skb.mark_as_X(cv=..., split_kwargs={"times": times})``.
It never reads features or labels.
"""

import math
from collections.abc import Iterator, Sequence, Sized

import numpy as np
import numpy.typing as npt
import polars as pl

IndexArray = npt.NDArray[np.intp]


class ExpandingWindowSplit:
    """Expanding-window time split with test windows of equal duration.

    The span from the earliest to the latest timestamp is cut into
    ``n_splits + 1`` blocks of equal duration. Fold ``k`` (1-based) tests on
    block ``k + 1`` and trains on every row strictly before
    ``cut_k - gap - horizon``. Rows inside that embargo are in neither side.
    Test windows are half-open ``[cut_k, cut_{k+1})`` except the last, which
    also holds the latest timestamp.

    Attributes:
        n_splits: Number of refits (folds).
        gap: Delay, in ``times`` units, from the last training row to the
            first moment a prediction is issued.
        horizon: Lead, in ``times`` units, from prediction time to the time
            the label refers to.
    """

    def __init__(self, n_splits: int = 3, gap: float = 0.0, horizon: float = 0.0):
        """Validate and store the split settings.

        Args:
            n_splits: Number of refits; at least 1.
            gap: Non-negative, finite delay in the units of ``times``.
            horizon: Non-negative, finite lead in the units of ``times``.

        Raises:
            ValueError: If a setting is out of range or of the wrong type.
        """
        if isinstance(n_splits, bool) or not isinstance(n_splits, int):
            raise ValueError(f"n_splits must be an int, got {type(n_splits).__name__}")
        if n_splits < 1:
            raise ValueError(f"n_splits must be at least 1, got {n_splits}")
        for name, value in (("gap", gap), ("horizon", horizon)):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        self.n_splits = n_splits
        self.gap = float(gap)
        self.horizon = float(horizon)

    def __repr__(self) -> str:
        """Return the constructor call that rebuilds this splitter.

        Returns:
            A string such as ``ExpandingWindowSplit(n_splits=3, gap=0.0, ...)``.
        """
        return (
            f"{type(self).__name__}(n_splits={self.n_splits}, "
            f"gap={self.gap}, horizon={self.horizon})"
        )

    def get_n_splits(
        self, X: object = None, y: object = None, groups: object = None
    ) -> int:
        """Return the number of folds, fixed at construction.

        Args:
            X: Ignored; present for the scikit-learn contract.
            y: Ignored; present for the scikit-learn contract.
            groups: Ignored; present for the scikit-learn contract.

        Returns:
            ``n_splits``.
        """
        return self.n_splits

    def window_edges(self, times: npt.ArrayLike) -> tuple[float, ...]:
        """Compute the ``n_splits + 2`` window edges from the timestamps.

        Edge 0 is the earliest timestamp, the last edge is the latest one, and
        edges 1..n_splits are the cuts. Only the span of ``times`` is used.

        Args:
            times: One timestamp per row.

        Returns:
            The edges in ascending order.

        Raises:
            ValueError: If ``times`` is empty, not one-dimensional, not finite,
                or spans zero duration.
        """
        values = _as_times(times)
        start, end = float(values.min()), float(values.max())
        if end <= start:
            raise ValueError("times must span a positive duration")
        width = (end - start) / (self.n_splits + 1)
        inner = [start + index * width for index in range(1, self.n_splits + 1)]
        return (start, *inner, end)

    def split(
        self,
        X: Sized,
        y: object = None,
        groups: object = None,
        times: npt.ArrayLike | None = None,
    ) -> Iterator[tuple[IndexArray, IndexArray]]:
        """Yield train and test positions for each expanding-window fold.

        Args:
            X: Rows to split; only its length is used.
            y: Ignored; labels play no part in the split.
            groups: Must be ``None``; this data has no group column.
            times: One timestamp per row of ``X``, in any order.

        Yields:
            ``(train_idx, test_idx)`` integer positions into ``X``, sorted,
            disjoint, with every training time before every test time.

        Raises:
            ValueError: If ``times`` is missing, misaligned or invalid,
                ``groups`` is given, or a fold has an empty side.
        """
        if groups is not None:
            raise ValueError("groups is not supported: the split is on time only")
        if times is None:
            raise ValueError("times is required: pass split_kwargs={'times': ...}")
        values = _as_times(times)
        if values.shape[0] != len(X):
            raise ValueError(
                f"times has {values.shape[0]} values but X has {len(X)} rows"
            )
        edges = self.window_edges(values)
        embargo = self.gap + self.horizon
        for fold in range(1, self.n_splits + 1):
            cut, stop = edges[fold], edges[fold + 1]
            if fold == self.n_splits:
                in_test = (values >= cut) & (values <= stop)
            else:
                in_test = (values >= cut) & (values < stop)
            train_idx = np.flatnonzero(values < cut - embargo).astype(np.intp)
            test_idx = np.flatnonzero(in_test).astype(np.intp)
            if train_idx.size == 0 or test_idx.size == 0:
                raise ValueError(
                    f"Fold {fold} has {train_idx.size} training and "
                    f"{test_idx.size} test rows; both must be non-empty"
                )
            yield train_idx, test_idx


def _as_times(times: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Convert timestamps to a validated one-dimensional float array.

    Args:
        times: One timestamp per row.

    Returns:
        The timestamps as ``float64``.

    Raises:
        ValueError: If the array is empty, not one-dimensional, not numeric,
            or holds a missing or non-finite value.
    """
    if isinstance(times, pl.Series):
        if times.null_count():
            raise ValueError("times must not contain missing values")
        times = times.to_numpy()
    try:
        values = np.asarray(times, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"times must be numeric: {error}") from error
    if values.ndim != 1:
        raise ValueError(f"times must be one-dimensional, got {values.ndim} dims")
    if values.size == 0:
        raise ValueError("times must not be empty")
    if not np.isfinite(values).all():
        raise ValueError("times must not contain missing or non-finite values")
    return values


def describe_folds(
    splitter: ExpandingWindowSplit,
    times: npt.ArrayLike,
    labels: Sequence[int] | npt.ArrayLike,
) -> pl.DataFrame:
    """Summarize each fold: time ranges, row counts and positive counts.

    The labels are only counted, for reporting; they do not change the split.

    Args:
        splitter: The splitter to describe.
        times: One timestamp per row.
        labels: One binary label per row, aligned with ``times``.

    Returns:
        One row per fold with the training and test time ranges, row counts
        and positive counts.

    Raises:
        ValueError: If ``labels`` and ``times`` differ in length.
    """
    values = _as_times(times)
    target = np.asarray(labels)
    if target.shape != values.shape:
        raise ValueError("labels and times must have the same length")
    rows = [
        {
            "fold": fold,
            "train_time_min": float(values[train].min()),
            "train_time_max": float(values[train].max()),
            "test_time_min": float(values[test].min()),
            "test_time_max": float(values[test].max()),
            "train_rows": int(train.size),
            "train_positives": int(target[train].sum()),
            "test_rows": int(test.size),
            "test_positives": int(target[test].sum()),
        }
        for fold, (train, test) in enumerate(
            splitter.split(values, times=values), start=1
        )
    ]
    return pl.DataFrame(rows)
