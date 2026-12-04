"""Step 5 candidate models, tuned inside each training fold only.

Each candidate keeps the baseline's source, inputs and standardization
(:func:`ml_project.pipeline.build_learner`) and changes only the model. A
:class:`TunedScorer` is fitted on one outer training fold at a time:

1. The fold's training rows are split again by
   ``ExpandingWindowSplit(n_splits=2)`` on their own ``Time`` values, so the
   inner windows never reach past the outer cut.
2. Every grid point is fitted on each inner training block and scored by
   average precision on the next inner window. The point with the best mean
   inner AP wins; ties go to the first point in grid order.
3. The winning point is refitted on the whole outer training fold.
4. Optionally (candidate 07), a Platt (sigmoid) map is fitted on the winning
   point's inner out-of-fold predictions and applied to the refitted model's
   probabilities. The map is increasing, so the ranking is unchanged.

No class weights or resampling are used anywhere: the owner's decision rule
needs probabilities at the natural fraud rate.
"""

import importlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
import skrub
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from ml_project.data import TARGET_COLUMN, TIME_COLUMN
from ml_project.evaluation import FloatArray, MetricValue, average_precision
from ml_project.pipeline import MAX_ITER, build_learner
from ml_project.splitting import ExpandingWindowSplit

type GridValue = float | int | None
type GridPoint = Mapping[str, GridValue]

SEED = 0
"""``random_state`` of every model that takes one."""
INNER_SPLITS = 2
"""Inner expanding-window refits used for tuning inside a training fold."""
MODEL_STEP = "classifier"
"""Name of the model step in candidate graphs."""
_PROBABILITY_FLOOR = 1e-12


def _logistic(point: GridPoint) -> BaseEstimator:
    """Build the logistic regression of candidate 02.

    Args:
        point: Grid point with ``C``.

    Returns:
        An unfitted ``LogisticRegression``.
    """
    return LogisticRegression(C=float(point["C"] or 1.0), max_iter=MAX_ITER)


def _hist_gradient_boosting(point: GridPoint) -> BaseEstimator:
    """Build the histogram gradient boosting model of candidate 03.

    Args:
        point: Grid point with ``learning_rate`` and ``max_leaf_nodes``.

    Returns:
        An unfitted ``HistGradientBoostingClassifier`` without early stopping
        (its validation split would be random, not time-ordered).
    """
    return HistGradientBoostingClassifier(
        learning_rate=float(point["learning_rate"] or 0.1),
        max_leaf_nodes=int(point["max_leaf_nodes"] or 31),
        max_iter=200,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=SEED,
    )


def _random_forest(point: GridPoint) -> BaseEstimator:
    """Build the random forest of candidate 04.

    Args:
        point: Grid point with ``n_estimators``, ``max_depth`` and
            ``min_samples_leaf``.

    Returns:
        An unfitted ``RandomForestClassifier``.
    """
    depth = point["max_depth"]
    return RandomForestClassifier(
        n_estimators=int(point["n_estimators"] or 100),
        max_depth=None if depth is None else int(depth),
        min_samples_leaf=int(point["min_samples_leaf"] or 1),
        max_features="sqrt",
        random_state=SEED,
        n_jobs=-1,
    )


def _adaboost(point: GridPoint) -> BaseEstimator:
    """Build the AdaBoost model of candidate 05.

    Args:
        point: Grid point with ``n_estimators`` and ``learning_rate``.

    Returns:
        An unfitted ``AdaBoostClassifier`` on depth-2 trees.
    """
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2),
        n_estimators=int(point["n_estimators"] or 50),
        learning_rate=float(point["learning_rate"] or 1.0),
        random_state=SEED,
    )


def _xgboost(point: GridPoint) -> BaseEstimator:
    """Build the XGBoost model of candidate 06, importing xgboost lazily.

    Args:
        point: Grid point with ``learning_rate`` and ``max_depth``.

    Returns:
        An unfitted ``XGBClassifier`` with 300 trees, no class weighting and
        no early stopping.
    """
    xgboost = importlib.import_module("xgboost")
    return xgboost.XGBClassifier(
        n_estimators=300,
        learning_rate=float(point["learning_rate"] or 0.1),
        max_depth=int(point["max_depth"] or 6),
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )


def _grid(**axes: Sequence[GridValue]) -> tuple[GridPoint, ...]:
    """Expand axes into grid points, the first axis varying slowest.

    Args:
        **axes: Parameter names mapped to their candidate values.

    Returns:
        Every combination, in a fixed order.
    """
    points: list[dict[str, GridValue]] = [{}]
    for name, values in axes.items():
        points = [{**point, name: value} for point in points for value in values]
    return tuple(points)


@dataclass(frozen=True)
class Candidate:
    """A model family and the grid tuned inside each training fold.

    Attributes:
        stem: Experiment stem.
        name: Short identifier used in reports.
        build: Builds the unfitted model for one grid point.
        grid: Grid points, in tie-breaking order.
        calibrate: Whether to apply a Platt map fitted on inner predictions.
    """

    stem: str
    name: str
    build: Callable[[GridPoint], BaseEstimator]
    grid: tuple[GridPoint, ...]
    calibrate: bool = False


CANDIDATES: Mapping[str, Candidate] = {
    candidate.stem: candidate
    for candidate in (
        Candidate(
            "02_logistic_tuned_c",
            "logistic_tuned_c",
            _logistic,
            _grid(C=(0.001, 0.01, 0.1, 1.0)),
        ),
        Candidate(
            "03_hist_gradient_boosting",
            "hist_gradient_boosting",
            _hist_gradient_boosting,
            _grid(learning_rate=(0.05, 0.1), max_leaf_nodes=(7, 31)),
        ),
        Candidate(
            "04_random_forest",
            "random_forest",
            _random_forest,
            _grid(n_estimators=(200, 400), max_depth=(8, 16), min_samples_leaf=(1, 10)),
        ),
        Candidate(
            "05_adaboost",
            "adaboost",
            _adaboost,
            _grid(n_estimators=(100, 300), learning_rate=(0.1, 0.5)),
        ),
        Candidate(
            "06_xgboost",
            "xgboost",
            _xgboost,
            _grid(learning_rate=(0.05, 0.1), max_depth=(3, 6)),
        ),
    )
}
"""Candidates compared with the baseline on mean average precision."""
BASELINE_CANDIDATE = Candidate(
    "01_logistic_baseline", "logistic_baseline", _logistic, ({"C": 1.0},)
)
"""The baseline as a one-point grid, so candidate 07 can calibrate it."""


def platt_candidate(base: Candidate, stem: str) -> Candidate:
    """Return ``base`` with a Platt map fitted inside each training fold.

    Args:
        base: The selected candidate.
        stem: Stem of the calibrated experiment.

    Returns:
        The same model family and grid, with calibration switched on.
    """
    return Candidate(stem, f"{base.name}_platt", base.build, base.grid, True)


class TunedScorer:
    """Tune a candidate on inner time splits, refit, optionally calibrate."""

    probabilistic = True

    def __init__(self, candidate: Candidate, inner_splits: int = INNER_SPLITS):
        """Store the candidate; nothing is fitted yet.

        Args:
            candidate: Model family and grid.
            inner_splits: Inner expanding-window refits for tuning.
        """
        self.name = candidate.name
        self._candidate = candidate
        self._inner = ExpandingWindowSplit(n_splits=inner_splits)
        self._learner: skrub.SkrubLearner | None = None
        self._platt: tuple[float, float] | None = None
        self.details: dict[str, MetricValue] = {}

    def _fit_learner(self, point: GridPoint, frame: pl.DataFrame) -> skrub.SkrubLearner:
        """Fit the pipeline with one grid point on ``frame``.

        Args:
            point: Grid point.
            frame: Training rows in the raw schema.

        Returns:
            The fitted learner.
        """
        learner = build_learner(
            estimator=self._candidate.build(point), model_step=MODEL_STEP
        )
        learner.fit({"transactions": frame})
        return learner

    @staticmethod
    def _proba(learner: skrub.SkrubLearner, frame: pl.DataFrame) -> FloatArray:
        """Return ``P(Class = 1)`` from a fitted learner.

        Args:
            learner: Fitted learner.
            frame: Rows in the raw schema.

        Returns:
            Fraud probabilities.
        """
        proba = learner.predict_proba({"transactions": frame})
        return np.asarray(proba, dtype=np.float64)[:, 1]

    def fit(self, frame: pl.DataFrame) -> None:
        """Tune on inner splits of ``frame``, then refit on all of it.

        Args:
            frame: One outer training fold in the raw schema.

        Raises:
            ValueError: If an inner test window holds no fraud, so its AP is
                undefined.
        """
        times = frame[TIME_COLUMN].to_numpy()
        labels = frame[TARGET_COLUMN].to_numpy()
        splits = list(self._inner.split(times, times=times))
        best: tuple[float, int, list[tuple[np.ndarray, FloatArray]]] | None = None
        inner_aps: list[float] = []
        for index, point in enumerate(self._candidate.grid):
            fold_aps: list[float] = []
            predictions: list[tuple[np.ndarray, FloatArray]] = []
            for train_idx, test_idx in splits:
                learner = self._fit_learner(point, frame[train_idx])
                proba = self._proba(learner, frame[test_idx])
                ap = average_precision(labels[test_idx], proba)
                if ap is None:
                    raise ValueError("an inner test window holds no fraud")
                fold_aps.append(ap)
                predictions.append((test_idx, proba))
            mean_ap = float(np.mean(fold_aps))
            inner_aps.append(mean_ap)
            if best is None or mean_ap > best[0]:
                best = (mean_ap, index, predictions)
        assert best is not None  # noqa: S101 - the grid is never empty
        point = self._candidate.grid[best[1]]
        self._learner = self._fit_learner(point, frame)
        self.details = {
            "selected_params": json.dumps(dict(point), sort_keys=True),
            "inner_ap_selected": best[0],
            "inner_ap_by_point": json.dumps([round(ap, 4) for ap in inner_aps]),
        }
        self._platt = None
        if self._candidate.calibrate:
            out_of_fold = np.concatenate([proba for _, proba in best[2]])
            target = np.concatenate([labels[idx] for idx, _ in best[2]])
            self._platt = fit_platt(out_of_fold, target)
            self.details["platt_slope"] = self._platt[0]
            self.details["platt_intercept"] = self._platt[1]

    def score(self, frame: pl.DataFrame) -> FloatArray:
        """Return fraud probabilities, Platt-mapped when calibrated.

        Args:
            frame: Rows in the raw schema.

        Returns:
            One probability per row.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self._learner is None:
            raise RuntimeError("fit must be called before score")
        proba = self._proba(self._learner, frame)
        if self._platt is None:
            return proba
        return apply_platt(proba, *self._platt)

    def coefficients(self) -> dict[str, float] | None:
        """Return logistic coefficients on standardized inputs, if any.

        Returns:
            Coefficient per input name, or ``None`` for other models.
        """
        if self._learner is None:
            return None
        model = self._learner.find_fitted_estimator(MODEL_STEP)
        if not hasattr(model, "coef_"):
            return None
        names = [str(name) for name in model.feature_names_in_]
        return dict(zip(names, map(float, model.coef_[0]), strict=True))


def _logit(probabilities: FloatArray) -> FloatArray:
    """Log-odds of probabilities clipped away from 0 and 1.

    Args:
        probabilities: Values in ``[0, 1]``.

    Returns:
        ``log(p / (1 - p))``.
    """
    clipped = np.clip(probabilities, _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_FLOOR)
    return np.log(clipped / (1.0 - clipped))


def fit_platt(probabilities: FloatArray, labels: np.ndarray) -> tuple[float, float]:
    """Fit ``P(fraud) = sigmoid(a * logit(p) + b)`` by maximum likelihood.

    Args:
        probabilities: Out-of-fold probabilities from the model.
        labels: True labels for the same rows.

    Returns:
        Slope ``a`` and intercept ``b``.

    Raises:
        ValueError: If the rows hold a single class, or the fitted slope is
            not positive (the map would reverse the ranking).
    """
    target = np.asarray(labels)
    if np.unique(target).size != 2:
        raise ValueError("Platt scaling needs both classes")
    model = LogisticRegression(C=np.inf, max_iter=MAX_ITER)
    model.fit(_logit(probabilities).reshape(-1, 1), target)
    slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
    if not slope > 0 or not math.isfinite(slope):
        raise ValueError(f"Platt slope must be positive, got {slope}")
    return slope, intercept


def apply_platt(
    probabilities: FloatArray, slope: float, intercept: float
) -> FloatArray:
    """Apply a fitted Platt map; increasing, so the ranking is unchanged.

    Args:
        probabilities: Model probabilities.
        slope: Positive slope ``a``.
        intercept: Intercept ``b``.

    Returns:
        Calibrated probabilities.
    """
    return 1.0 / (1.0 + np.exp(-(slope * _logit(probabilities) + intercept)))
