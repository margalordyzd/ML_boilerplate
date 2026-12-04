"""Out-of-fold evaluation of fraud scorers beyond the headline metric.

Every function here works on one fold's test window at a time: the scores of
a model fitted on that fold's training rows only, the true labels, and the
columns used to weight or slice the result (``Amount``, ``Time``, ``copies``).
Nothing is fitted on test rows. The headline is average precision; the rest
are the reporting duties of ``docs/ml/training-data.md`` and the scope:

- average precision weighted ``1 / copies`` (as if exact copies were one row);
- average precision without the test rows whose input vector already occurs
  in that fold's training rows (recurring transactions);
- calibration: Brier score, mean probability against the observed fraud
  rate, and a reliability table;
- business cost under the owner's rule: decline iff ``p > fee / (Amount + fee)``,
  cost = missed fraud ``Amount`` + ``fee`` per false decline;
- slices by ``Amount`` band, by repeated rows and by elapsed hour.

The cost figures are the owner's assumptions; cost is reported next to
average precision, never used to rank models.
"""

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import polars as pl
from sklearn.metrics import average_precision_score, brier_score_loss

from ml_project.data import AMOUNT_COLUMN, TARGET_COLUMN, TIME_COLUMN
from ml_project.splitting import ExpandingWindowSplit, IndexArray
from ml_project.training_data import INPUT_COLUMNS, copy_counts

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
type MetricValue = float | int | str | None

DECLINE_FEE_EUR = 5.0
"""Owner's assumed cost of declining a legitimate purchase, in euros."""
AMOUNT_BANDS: tuple[tuple[str, float, float], ...] = (
    ("0", 0.0, 0.0),
    ("(0, 5]", 0.0, 5.0),
    ("(5, 20]", 5.0, 20.0),
    ("(20, 100]", 20.0, 100.0),
    ("(100, 500]", 100.0, 500.0),
    ("> 500", 500.0, math.inf),
)
"""``Amount`` slices: zero amounts on their own, then half-open bands."""
RELIABILITY_EDGES: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0)
"""Probability bins for the reliability table, log-spaced for a rare class."""


class FraudScorer(Protocol):
    """A model that is fitted on raw-schema rows and scores raw-schema rows."""

    name: str
    """Short identifier used in reports."""
    probabilistic: bool
    """Whether :meth:`score` returns probabilities (needed for calibration)."""

    def fit(self, frame: pl.DataFrame) -> None:
        """Fit on training rows in the raw schema (``Time`` and ``Class`` included).

        Args:
            frame: Training rows.
        """
        ...

    def score(self, frame: pl.DataFrame) -> FloatArray:
        """Return one fraud score per row, higher meaning more likely fraud.

        Args:
            frame: Rows to score, in the raw schema.

        Returns:
            One score per row.
        """
        ...


@dataclass(frozen=True)
class FoldScores:
    """Scores of one fold's model on its own training and test rows.

    Attributes:
        fold: 1-based fold number.
        train_idx: Training row positions.
        test_idx: Test row positions.
        train_scores: In-sample scores of the training rows.
        test_scores: Out-of-sample scores of the test rows.
        details: Scorer-specific facts, such as the input a heuristic chose.
        model: The scorer fitted on ``train_idx``, for robustness checks.
    """

    fold: int
    train_idx: IndexArray
    test_idx: IndexArray
    train_scores: FloatArray
    test_scores: FloatArray
    details: Mapping[str, MetricValue]
    model: FraudScorer


def iter_fold_scores(
    make_scorer: Callable[[], FraudScorer],
    frame: pl.DataFrame,
    splitter: ExpandingWindowSplit,
) -> Iterator[FoldScores]:
    """Fit a fresh scorer on each fold's training rows and score both sides.

    Args:
        make_scorer: Builds an unfitted scorer; called once per fold.
        frame: All rows in the raw schema, any order.
        splitter: Time splitter; ``Time`` is passed as its ``times``.

    Yields:
        One :class:`FoldScores` per fold.
    """
    times = frame[TIME_COLUMN].to_numpy()
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(times, times=times), start=1
    ):
        scorer = make_scorer()
        train = frame[train_idx]
        scorer.fit(train)
        details = dict(getattr(scorer, "details", {}))
        yield FoldScores(
            fold=fold,
            train_idx=train_idx,
            test_idx=test_idx,
            train_scores=_validated(scorer.score(train), train.height),
            test_scores=_validated(scorer.score(frame[test_idx]), test_idx.size),
            details=details,
            model=scorer,
        )


def _validated(scores: npt.ArrayLike, rows: int) -> FloatArray:
    """Check that a scorer returned one finite score per row.

    Args:
        scores: Scorer output.
        rows: Expected number of scores.

    Returns:
        The scores as a one-dimensional ``float64`` array.

    Raises:
        ValueError: If the shape is wrong or a score is not finite.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (rows,):
        raise ValueError(f"expected {rows} scores, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    return values


def average_precision(
    labels: npt.ArrayLike,
    scores: npt.ArrayLike,
    weights: npt.ArrayLike | None = None,
) -> float | None:
    """Average precision, or ``None`` when the rows hold no fraud.

    Args:
        labels: 1 for fraud, 0 otherwise.
        scores: Fraud scores.
        weights: Optional sample weights.

    Returns:
        Average precision, undefined (``None``) without a positive row.
    """
    target = np.asarray(labels)
    if target.size == 0 or not target.any():
        return None
    return float(average_precision_score(target, scores, sample_weight=weights))


def decline(
    probabilities: npt.ArrayLike, amounts: npt.ArrayLike, fee: float
) -> BoolArray:
    """Apply the owner's rule: decline iff ``p > fee / (Amount + fee)``.

    The threshold falls as the amount rises, and a zero amount is declined
    only if ``p > 1``, i.e. never.

    Args:
        probabilities: Calibrated fraud probabilities.
        amounts: Transaction amounts in euros, non-negative.
        fee: Cost of a false decline in euros, positive.

    Returns:
        ``True`` where the transaction is declined.

    Raises:
        ValueError: If ``fee`` is not positive or an amount is negative.
    """
    if not fee > 0:
        raise ValueError(f"fee must be positive, got {fee}")
    amount = np.asarray(amounts, dtype=np.float64)
    if (amount < 0).any():
        raise ValueError("amounts must be non-negative")
    return np.asarray(probabilities, dtype=np.float64) > fee / (amount + fee)


def business_cost(
    labels: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    amounts: npt.ArrayLike,
    fee: float = DECLINE_FEE_EUR,
) -> dict[str, float]:
    """Cost of the owner's rule on one window, with the approve-all reference.

    Args:
        labels: 1 for fraud, 0 otherwise.
        probabilities: Calibrated fraud probabilities.
        amounts: Transaction amounts in euros.
        fee: Cost of one false decline in euros.

    Returns:
        Declines, false declines, frauds caught, missed fraud amount, total
        cost, and the cost of approving everything (the fraud amount).
    """
    target = np.asarray(labels).astype(bool)
    amount = np.asarray(amounts, dtype=np.float64)
    declined = decline(probabilities, amount, fee)
    false_declines = int((declined & ~target).sum())
    missed_amount = float(amount[target & ~declined].sum())
    return {
        "declines": float(declined.sum()),
        "false_declines": float(false_declines),
        "frauds_caught": float((declined & target).sum()),
        "missed_fraud_eur": missed_amount,
        "cost_eur": missed_amount + fee * false_declines,
        "approve_all_cost_eur": float(amount[target].sum()),
    }


def reliability_table(
    labels: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    edges: Sequence[float] = RELIABILITY_EDGES,
) -> list[dict[str, MetricValue]]:
    """Observed fraud rate against mean predicted probability, per bin.

    Bins are ``[edge_i, edge_{i+1})``, the last one closed. Empty bins are
    kept with zero rows so that tables line up across folds.

    Args:
        labels: 1 for fraud, 0 otherwise.
        probabilities: Fraud probabilities in ``[0, 1]``.
        edges: Increasing bin edges from 0 to 1.

    Returns:
        One record per bin with its range, rows, frauds, mean probability and
        observed fraud rate (``None`` for an empty bin).

    Raises:
        ValueError: If the edges do not increase from 0 to 1.
    """
    bounds = np.asarray(edges, dtype=np.float64)
    if bounds[0] != 0.0 or bounds[-1] != 1.0 or (np.diff(bounds) <= 0).any():
        raise ValueError("edges must increase strictly from 0 to 1")
    target = np.asarray(labels, dtype=np.float64)
    proba = np.asarray(probabilities, dtype=np.float64)
    index = np.clip(
        np.searchsorted(bounds, proba, side="right") - 1, 0, bounds.size - 2
    )
    rows: list[dict[str, MetricValue]] = []
    for position in range(bounds.size - 1):
        member = index == position
        count = int(member.sum())
        rows.append(
            {
                "bin": f"[{bounds[position]:g}, {bounds[position + 1]:g})",
                "rows": count,
                "frauds": int(target[member].sum()),
                "mean_p": float(proba[member].mean()) if count else None,
                "fraud_rate": float(target[member].mean()) if count else None,
            }
        )
    return rows


def recurring_rows(train_inputs: pl.DataFrame, test_inputs: pl.DataFrame) -> BoolArray:
    """Mark test rows whose exact input vector occurs among the training rows.

    Args:
        train_inputs: Training rows, with at least the model input columns.
        test_inputs: Test rows, with the same input columns.

    Returns:
        ``True`` for each test row whose ``Amount`` and ``V1``..``V28`` match a
        training row exactly.
    """
    keys = list(INPUT_COLUMNS)
    seen = train_inputs.select(keys).unique().with_columns(pl.lit(True).alias("_seen"))
    marked = test_inputs.select(keys).join(
        seen, on=keys, how="left", maintain_order="left", nulls_equal=True
    )
    return marked["_seen"].fill_null(False).to_numpy().astype(bool)


def elapsed_hour(times: npt.ArrayLike) -> IntArray:
    """Hour of the elapsed day, ``floor(Time / 3600) mod 24``.

    ``Time`` has no clock origin, so this is not a wall-clock hour. It is a
    slice key only, never a model input.

    Args:
        times: Seconds since the first transaction.

    Returns:
        Integers from 0 to 23.
    """
    return (np.floor(np.asarray(times, dtype=np.float64) / 3600.0) % 24).astype(
        np.int64
    )


def amount_band(amounts: npt.ArrayLike) -> npt.NDArray[np.str_]:
    """Label each amount with its :data:`AMOUNT_BANDS` slice.

    Args:
        amounts: Non-negative amounts in euros.

    Returns:
        One band label per amount.
    """
    amount = np.asarray(amounts, dtype=np.float64)
    labels = np.empty(amount.shape, dtype=object)
    for name, low, high in AMOUNT_BANDS:
        member = amount == 0 if high == 0 else (amount > low) & (amount <= high)
        labels[member] = name
    return labels.astype(str)


def slice_rows(
    keys: npt.ArrayLike,
    labels: npt.ArrayLike,
    scores: npt.ArrayLike,
    amounts: npt.ArrayLike,
    probabilistic: bool,
    fee: float = DECLINE_FEE_EUR,
) -> list[dict[str, MetricValue]]:
    """Metrics per slice of one window: AP, and for probabilities, calibration and cost.

    Args:
        keys: One slice key per row.
        labels: 1 for fraud, 0 otherwise.
        scores: Fraud scores (probabilities when ``probabilistic``).
        amounts: Amounts in euros.
        probabilistic: Whether the scores are probabilities.
        fee: Cost of one false decline in euros.

    Returns:
        One record per distinct key, in sorted key order.
    """
    key = np.asarray(keys)
    target = np.asarray(labels)
    score = np.asarray(scores, dtype=np.float64)
    amount = np.asarray(amounts, dtype=np.float64)
    rows: list[dict[str, MetricValue]] = []
    for value in sorted(set(key.tolist())):
        member = key == value
        row: dict[str, MetricValue] = {
            "slice": str(value),
            "rows": int(member.sum()),
            "frauds": int(target[member].sum()),
            "fraud_rate": float(target[member].mean()),
            "ap": average_precision(target[member], score[member]),
        }
        if probabilistic:
            row["mean_p"] = float(score[member].mean())
            cost = business_cost(target[member], score[member], amount[member], fee)
            row["frauds_caught"] = int(cost["frauds_caught"])
            row["missed_fraud_eur"] = cost["missed_fraud_eur"]
            row["cost_eur"] = cost["cost_eur"]
        rows.append(row)
    return rows


def fold_metrics(
    scores: FoldScores,
    frame: pl.DataFrame,
    probabilistic: bool,
    fee: float = DECLINE_FEE_EUR,
) -> dict[str, MetricValue]:
    """Headline and sensitivity metrics for one fold.

    Args:
        scores: The fold's scores.
        frame: All rows in the raw schema, the frame the fold indexes.
        probabilistic: Whether the scores are probabilities.
        fee: Cost of one false decline in euros.

    Returns:
        Row and fraud counts, chance level, AP (plain, ``1 / copies``
        weighted, without recurring rows), training AP, and for probabilities
        the calibration and cost figures.
    """
    train, test = frame[scores.train_idx], frame[scores.test_idx]
    labels = test[TARGET_COLUMN].to_numpy()
    weights = 1.0 / copy_counts(test).to_numpy().astype(np.float64)
    recurring = recurring_rows(train, test)
    metrics: dict[str, MetricValue] = {
        "fold": scores.fold,
        "train_rows": train.height,
        "train_frauds": int(train[TARGET_COLUMN].sum()),
        "test_rows": test.height,
        "test_frauds": int(labels.sum()),
        "chance_ap": float(labels.mean()),
        "ap": average_precision(labels, scores.test_scores),
        "ap_copies_weighted": average_precision(labels, scores.test_scores, weights),
        "recurring_test_rows": int(recurring.sum()),
        "recurring_test_frauds": int(labels[recurring].sum()),
        "ap_without_recurring": average_precision(
            labels[~recurring], scores.test_scores[~recurring]
        ),
        "train_ap": average_precision(
            train[TARGET_COLUMN].to_numpy(), scores.train_scores
        ),
    }
    if probabilistic:
        proba = scores.test_scores
        train_rate = float(train[TARGET_COLUMN].to_numpy().mean())
        metrics.update(
            {
                "brier": float(brier_score_loss(labels, proba)),
                "brier_train_prior": float(
                    brier_score_loss(labels, np.full(labels.size, train_rate))
                ),
                "mean_p": float(proba.mean()),
                "train_fraud_rate": train_rate,
                "observed_fraud_rate": float(labels.mean()),
            }
        )
        metrics.update(
            business_cost(labels, proba, test[AMOUNT_COLUMN].to_numpy(), fee)
        )
    metrics.update(scores.details)
    return metrics


def mean_and_spread(values: Sequence[float | None]) -> dict[str, float | None]:
    """Mean, sample standard deviation, minimum and maximum over folds.

    Args:
        values: One value per fold; ``None`` marks an undefined fold value.

    Returns:
        ``mean``, ``std`` (``ddof=1``), ``min`` and ``max``, each ``None`` when
        a fold value is undefined.
    """
    if not values or any(value is None for value in values):
        return {"mean": None, "std": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
    }
