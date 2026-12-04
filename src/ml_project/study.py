"""Run and track the step 5 evaluation study of one fraud scorer.

A study fits a fresh scorer on each fold of the locked
:class:`~ml_project.splitting.ExpandingWindowSplit`, scores the next window,
and reports the headline (per-fold and mean average precision) together with
the sensitivity, calibration, cost, slice, robustness and importance views of
:mod:`ml_project.evaluation`. It repeats the per-fold AP with label-delay
gaps of 1 h and 6 h. Every result goes to one tracked run through
:class:`~ml_project.tracking.ExperimentTracker` (MLflow when enabled) and to
``scratch/results/<stem>/evaluation.json``.

Run it with ``uv run python -m ml_project.study --stem <stem> --git-commit <sha>``
and ``ML_PROJECT_MLFLOW_ENABLED=true`` to record the run in MLflow.
"""

import argparse
import importlib
import json
import logging
import platform
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import polars as pl
import skrub
from sklearn.metrics import average_precision_score

from ml_project import PROJECT_ROOT
from ml_project.candidates import (
    BASELINE_CANDIDATE,
    CANDIDATES,
    INNER_SPLITS,
    Candidate,
    TunedScorer,
    platt_candidate,
)
from ml_project.config import TrackingSettings
from ml_project.data import AMOUNT_COLUMN, TARGET_COLUMN, TIME_COLUMN
from ml_project.evaluation import (
    DECLINE_FEE_EUR,
    FloatArray,
    FoldScores,
    FraudScorer,
    MetricValue,
    amount_band,
    average_precision,
    decline,
    elapsed_hour,
    fold_metrics,
    iter_fold_scores,
    mean_and_spread,
    reliability_table,
    slice_rows,
)
from ml_project.pipeline import (
    DATASET_SHA256,
    DUPLICATE_POLICY,
    GAP_SECONDS,
    HORIZON_SECONDS,
    MAX_ITER,
    N_SPLITS,
    SNAPSHOT_ID,
    build_learner,
    load_baseline_frame,
    log_amount,
)
from ml_project.splitting import ExpandingWindowSplit
from ml_project.tracking import ExperimentTracker, tracking_run
from ml_project.training_data import INPUT_COLUMNS, copy_counts, dataset_id

logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "scratch" / "results"
SEED = 0
"""Seed of the perturbation noise and permutation importance."""
SENSITIVITY_GAPS_SECONDS: tuple[float, ...] = (3_600.0, 21_600.0)
"""Label-delay gaps from leakage review 1 (1 h and 6 h)."""
PERTURBATION_SCALES: tuple[float, ...] = (0.01, 0.1)
"""Noise standard deviation as a fraction of each input's training spread."""
PERMUTATION_REPEATS = 3
"""Shuffles per input for permutation importance."""
PACKAGES: tuple[str, ...] = ("numpy", "polars", "scikit-learn", "skrub", "mlflow")


class LearnerScorer:
    """Adapt a skrub learner that reads the ``transactions`` step."""

    probabilistic = True

    def __init__(self, name: str, build: Callable[[], skrub.SkrubLearner]) -> None:
        """Store how to build the unfitted learner.

        Args:
            name: Short identifier used in reports.
            build: Returns an unfitted ``SkrubLearner`` whose source step is
                named ``transactions``.
        """
        self.name = name
        self._learner = build()
        self.details: dict[str, MetricValue] = {}

    def fit(self, frame: pl.DataFrame) -> None:
        """Fit the learner on training rows.

        Args:
            frame: Training rows in the raw schema.
        """
        self._learner.fit({"transactions": frame})

    def score(self, frame: pl.DataFrame) -> FloatArray:
        """Return ``P(Class = 1)`` for each row.

        Args:
            frame: Rows in the raw schema.

        Returns:
            Fraud probabilities.
        """
        proba = self._learner.predict_proba({"transactions": frame})
        return np.asarray(proba, dtype=np.float64)[:, 1]

    def coefficients(self) -> dict[str, float] | None:
        """Return the logistic coefficients on standardized inputs, if any.

        Returns:
            Coefficient per input name, or ``None`` for other estimators.
        """
        find = getattr(self._learner, "find_fitted_estimator", None)
        try:
            model = find("logistic_regression") if find else None
        except (KeyError, ValueError):
            return None
        if model is None or not hasattr(model, "coef_"):
            return None
        names = [str(name) for name in model.feature_names_in_]
        return dict(zip(names, map(float, model.coef_[0]), strict=True))


class BestSingleInputScorer:
    """Heuristic: the one input that best ranks frauds in the training rows.

    On fit, each model input (``log1p_Amount`` and ``V1``..``V28``) is tried
    in both directions and the one with the highest training average
    precision is kept. Its value is the score. The choice uses training rows
    only, so it is a fair heuristic baseline. The score is not a probability.
    """

    name = "heuristic_best_single_input"
    probabilistic = False

    def __init__(self) -> None:
        """Start unfitted."""
        self.details: dict[str, MetricValue] = {}
        self._column: str | None = None
        self._sign = 1.0

    def fit(self, frame: pl.DataFrame) -> None:
        """Pick the input and direction with the best training AP.

        Args:
            frame: Training rows in the raw schema.
        """
        features = log_amount(frame.select(INPUT_COLUMNS))
        labels = frame[TARGET_COLUMN].to_numpy()
        best = (-1.0, "", 1.0)
        for column in features.columns:
            values = features[column].to_numpy()
            for sign in (1.0, -1.0):
                ap = float(average_precision_score(labels, sign * values))
                if ap > best[0]:
                    best = (ap, column, sign)
        _, self._column, self._sign = best
        self.details = {
            "selected_input": f"{'+' if self._sign > 0 else '-'}{self._column}",
        }

    def score(self, frame: pl.DataFrame) -> FloatArray:
        """Return the signed value of the chosen input.

        Args:
            frame: Rows in the raw schema.

        Returns:
            One score per row.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self._column is None:
            raise RuntimeError("fit must be called before score")
        features = log_amount(frame.select(INPUT_COLUMNS))
        return self._sign * features[self._column].to_numpy().astype(np.float64)


PLATT_STEM = "07_platt_calibrated_winner"
"""Stem of the Platt-calibrated version of the selected model."""
PLATT_BASES: Mapping[str, Candidate] = {
    BASELINE_CANDIDATE.stem: BASELINE_CANDIDATE,
    **CANDIDATES,
}
"""Models that candidate 07 may calibrate, by stem."""


def candidate_params(candidate: Candidate) -> dict[str, MetricValue]:
    """Describe a tuned candidate for the run record.

    Args:
        candidate: The candidate.

    Returns:
        Model name, grid, inner splits, seed and calibration flag.
    """
    return {
        "model": candidate.name,
        "grid": json.dumps([dict(point) for point in candidate.grid]),
        "inner_splits": INNER_SPLITS,
        "inner_selection": "best mean inner AP; ties to the first grid point",
        "class_weight": None,
        "random_state": 0,
        "platt": candidate.calibrate,
        "features": "log1p(Amount), V1..V28, standardized per fold",
    }


def _tuned(candidate: Candidate) -> Callable[[], FraudScorer]:
    """Return a factory of fresh tuned scorers for ``candidate``.

    Args:
        candidate: The candidate.

    Returns:
        A zero-argument callable building an unfitted :class:`TunedScorer`.
    """
    return lambda: TunedScorer(candidate)


SCORERS: dict[str, Callable[[], FraudScorer]] = {
    "00_heuristic_best_single_input": BestSingleInputScorer,
    "01_logistic_baseline": lambda: LearnerScorer("logistic_baseline", build_learner),
    **{stem: _tuned(candidate) for stem, candidate in CANDIDATES.items()},
}
"""Registered scorers by experiment stem (07 is built from ``--platt-base``)."""
SCORER_PARAMS: dict[str, Mapping[str, MetricValue]] = {
    "00_heuristic_best_single_input": {
        "model": "best single input chosen by training AP (sign included)",
    },
    "01_logistic_baseline": {
        "model": "LogisticRegression",
        "C": 1.0,
        "penalty": "l2",
        "class_weight": None,
        "max_iter": MAX_ITER,
        "features": "log1p(Amount), V1..V28, standardized per fold",
    },
    **{stem: candidate_params(candidate) for stem, candidate in CANDIDATES.items()},
}


def perturbed(
    frame: pl.DataFrame, scale: float, spread: Mapping[str, float], seed: int
) -> pl.DataFrame:
    """Add Gaussian noise to the model inputs of ``frame``.

    Each input gets noise with standard deviation ``scale`` times its spread
    in the training rows. ``Amount`` is clipped at 0 to stay valid.

    Args:
        frame: Rows in the raw schema.
        scale: Noise size relative to each input's training spread.
        spread: Training standard deviation per input column.
        seed: Random seed.

    Returns:
        A copy of ``frame`` with noisy inputs; ``Time`` and ``Class`` unchanged.
    """
    rng = np.random.default_rng(seed)
    noisy = {
        column: frame[column].to_numpy()
        + rng.normal(0.0, scale * spread[column], size=frame.height)
        for column in INPUT_COLUMNS
    }
    noisy[AMOUNT_COLUMN] = np.clip(noisy[AMOUNT_COLUMN], 0.0, None)
    return frame.with_columns(pl.Series(name, values) for name, values in noisy.items())


def robustness_rows(
    scores: FoldScores, frame: pl.DataFrame, probabilistic: bool
) -> list[dict[str, MetricValue]]:
    """Perturbation test: AP and decision changes under small input noise.

    Args:
        scores: The fold's scores and fitted model.
        frame: All rows in the raw schema.
        probabilistic: Whether the scores are probabilities.

    Returns:
        One record per noise scale.
    """
    train, test = frame[scores.train_idx], frame[scores.test_idx]
    spread = {
        column: float(np.std(train[column].to_numpy(), ddof=1))
        for column in INPUT_COLUMNS
    }
    labels = test[TARGET_COLUMN].to_numpy()
    rows: list[dict[str, MetricValue]] = []
    for scale in PERTURBATION_SCALES:
        noisy_scores = scores.model.score(perturbed(test, scale, spread, SEED))
        row: dict[str, MetricValue] = {
            "fold": scores.fold,
            "noise_scale": scale,
            "ap": average_precision(labels, noisy_scores),
            "ap_clean": average_precision(labels, scores.test_scores),
        }
        if probabilistic:
            amounts = test[AMOUNT_COLUMN].to_numpy()
            clean = decline(scores.test_scores, amounts, DECLINE_FEE_EUR)
            noisy = decline(noisy_scores, amounts, DECLINE_FEE_EUR)
            row["mean_abs_dp"] = float(np.abs(noisy_scores - scores.test_scores).mean())
            row["decisions_flipped"] = int((clean != noisy).sum())
        rows.append(row)
    return rows


def permutation_importance_rows(
    scores: FoldScores, frame: pl.DataFrame
) -> list[dict[str, MetricValue]]:
    """Drop in test AP when one input is shuffled within the test window.

    Reported for insight only. It is measured on the test window, so it must
    not be used to select inputs for the same comparison.

    Args:
        scores: The fold's scores and fitted model.
        frame: All rows in the raw schema.

    Returns:
        One record per input with the mean and spread of the AP drop.
    """
    test = frame[scores.test_idx]
    labels = test[TARGET_COLUMN].to_numpy()
    reference = average_precision(labels, scores.test_scores)
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, MetricValue]] = []
    for column in INPUT_COLUMNS:
        drops = []
        for _ in range(PERMUTATION_REPEATS):
            shuffled = test.with_columns(
                pl.Series(column, rng.permutation(test[column].to_numpy()))
            )
            permuted = average_precision(labels, scores.model.score(shuffled))
            drops.append((reference or 0.0) - (permuted or 0.0))
        rows.append(
            {
                "fold": scores.fold,
                "input": column,
                "ap_drop_mean": float(np.mean(drops)),
                "ap_drop_std": float(np.std(drops, ddof=1)),
            }
        )
    return rows


def _gap_ap(
    make_scorer: Callable[[], FraudScorer], frame: pl.DataFrame, gap: float
) -> list[dict[str, MetricValue]]:
    """Per-fold AP when the most recent ``gap`` seconds of training are dropped.

    Args:
        make_scorer: Builds an unfitted scorer.
        frame: All rows in the raw schema.
        gap: Label-delay gap in seconds.

    Returns:
        One record per fold with training frauds and test AP.
    """
    splitter = ExpandingWindowSplit(n_splits=N_SPLITS, gap=gap, horizon=HORIZON_SECONDS)
    rows: list[dict[str, MetricValue]] = []
    for scores in iter_fold_scores(make_scorer, frame, splitter):
        test = frame[scores.test_idx]
        rows.append(
            {
                "gap_seconds": gap,
                "fold": scores.fold,
                "train_frauds": int(frame[scores.train_idx][TARGET_COLUMN].sum()),
                "test_frauds": int(test[TARGET_COLUMN].sum()),
                "ap": average_precision(
                    test[TARGET_COLUMN].to_numpy(), scores.test_scores
                ),
            }
        )
    return rows


def run_study(
    stem: str,
    make_scorer: Callable[[], FraudScorer],
    frame: pl.DataFrame,
    *,
    gaps: Sequence[float] = SENSITIVITY_GAPS_SECONDS,
    robustness: bool = True,
) -> dict[str, object]:
    """Evaluate one scorer on the locked folds with every reporting view.

    Args:
        stem: Experiment stem.
        make_scorer: Builds an unfitted scorer; called once per fit.
        frame: All rows in the raw schema.
        gaps: Label-delay gaps (seconds) for the AP sensitivity rerun.
        robustness: Whether to run perturbation and permutation importance.

    Returns:
        A JSON-serializable study: settings, per-fold metrics, summary with
        spread, reliability, slices, robustness, importance and gap rows.
    """
    splitter = ExpandingWindowSplit(
        n_splits=N_SPLITS, gap=GAP_SECONDS, horizon=HORIZON_SECONDS
    )
    times = frame[TIME_COLUMN].to_numpy()
    folds = list(iter_fold_scores(make_scorer, frame, splitter))
    probabilistic = folds[0].model.probabilistic
    per_fold = [fold_metrics(fold, frame, probabilistic) for fold in folds]
    test_rows = pl.concat(
        [
            frame[fold.test_idx].with_columns(pl.lit(fold.fold).alias("fold"))
            for fold in folds
        ]
    )
    test_scores = np.concatenate([fold.test_scores for fold in folds])
    labels = test_rows[TARGET_COLUMN].to_numpy()
    amounts = test_rows[AMOUNT_COLUMN].to_numpy()
    slices = {
        "amount_band": _per_fold_slices(folds, frame, probabilistic, "amount_band"),
        "repeated_row": _per_fold_slices(folds, frame, probabilistic, "repeated_row"),
        "elapsed_hour_pooled": slice_rows(
            elapsed_hour(test_rows[TIME_COLUMN].to_numpy()),
            labels,
            test_scores,
            amounts,
            probabilistic,
        ),
    }
    summary_keys = ["ap", "ap_copies_weighted", "ap_without_recurring", "train_ap"]
    if probabilistic:
        summary_keys += [
            "brier",
            "brier_train_prior",
            "mean_p",
            "cost_eur",
            "missed_fraud_eur",
            "false_declines",
        ]
    summary = {
        key: mean_and_spread([_as_float(row[key]) for row in per_fold])
        for key in summary_keys
    }
    study: dict[str, object] = {
        "stem": stem,
        "scorer": getattr(folds[0].model, "name", stem),
        "probabilistic": probabilistic,
        "splitter": repr(splitter),
        "window_edges": list(splitter.window_edges(times)),
        "per_fold": per_fold,
        "summary": summary,
        "slices": slices,
        "gap_sensitivity": [
            row for gap in gaps for row in _gap_ap(make_scorer, frame, gap)
        ],
    }
    if probabilistic:
        study["reliability"] = [
            {"fold": fold.fold, **row}
            for fold in folds
            for row in reliability_table(
                frame[fold.test_idx][TARGET_COLUMN].to_numpy(), fold.test_scores
            )
        ]
    coefficients = [
        getattr(fold.model, "coefficients", lambda: None)() for fold in folds
    ]
    if all(item is not None for item in coefficients):
        study["coefficients"] = [
            {"fold": fold.fold, **(item or {})}
            for fold, item in zip(folds, coefficients, strict=True)
        ]
    if robustness:
        study["perturbation"] = [
            row for fold in folds for row in robustness_rows(fold, frame, probabilistic)
        ]
        study["permutation_importance"] = [
            row for fold in folds for row in permutation_importance_rows(fold, frame)
        ]
    return study


def _per_fold_slices(
    folds: Sequence[FoldScores],
    frame: pl.DataFrame,
    probabilistic: bool,
    kind: str,
) -> list[dict[str, MetricValue]]:
    """Slice metrics computed inside each fold's test window.

    Args:
        folds: Fold scores.
        frame: All rows in the raw schema.
        probabilistic: Whether the scores are probabilities.
        kind: ``amount_band`` or ``repeated_row`` (``copies > 1``).

    Returns:
        One record per fold and slice.
    """
    rows: list[dict[str, MetricValue]] = []
    for fold in folds:
        test = frame[fold.test_idx]
        if kind == "amount_band":
            keys = amount_band(test[AMOUNT_COLUMN].to_numpy())
        else:
            keys = np.where(
                copy_counts(test).to_numpy() > 1, "copies > 1", "copies = 1"
            )
        for row in slice_rows(
            keys,
            test[TARGET_COLUMN].to_numpy(),
            fold.test_scores,
            test[AMOUNT_COLUMN].to_numpy(),
            probabilistic,
        ):
            rows.append({"fold": fold.fold, **row})
    return rows


def _as_float(value: MetricValue) -> float | None:
    """Convert a metric to ``float``, keeping ``None``.

    Args:
        value: A metric value.

    Returns:
        The value as ``float``, or ``None``.

    Raises:
        TypeError: If the value is a string.
    """
    if value is None:
        return None
    if isinstance(value, str):
        raise TypeError(f"metric {value!r} is not numeric")
    return float(value)


def dependency_versions() -> dict[str, str]:
    """Return Python and package versions for the run record.

    Returns:
        ``python`` and one entry per package in :data:`PACKAGES` that is
        installed.
    """
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def track_study(
    tracker: ExperimentTracker,
    study: Mapping[str, object],
    git_commit: str,
    params: Mapping[str, MetricValue],
) -> None:
    """Record a study: data version, split, seeds, parameters, metrics, tables.

    Args:
        tracker: Run tracker.
        study: Output of :func:`run_study`.
        git_commit: Code commit, with ``-dirty`` when uncommitted.
        params: Scorer parameters.
    """
    edges = study["window_edges"]
    assert isinstance(edges, list)  # noqa: S101 - produced by run_study
    tracker.set_tags(
        {
            "stem": str(study["stem"]),
            "dataset_id": dataset_id(SNAPSHOT_ID, DUPLICATE_POLICY),
            "dataset_sha256": DATASET_SHA256,
            "git_commit": git_commit,
        }
    )
    tracker.log_params(
        {
            "dataset_id": dataset_id(SNAPSHOT_ID, DUPLICATE_POLICY),
            "dataset_sha256": DATASET_SHA256,
            "snapshot_id": SNAPSHOT_ID,
            "splitter": str(study["splitter"]),
            "window_edges": ",".join(f"{edge:g}" for edge in edges),
            "seed": SEED,
            "decline_fee_eur": DECLINE_FEE_EUR,
            "sensitivity_gaps_s": ",".join(
                f"{gap:g}" for gap in SENSITIVITY_GAPS_SECONDS
            ),
            "git_commit": git_commit,
            **{
                f"version_{name}": value
                for name, value in dependency_versions().items()
            },
            **{f"param_{name}": value for name, value in params.items()},
        }
    )
    per_fold = study["per_fold"]
    assert isinstance(per_fold, list)  # noqa: S101 - produced by run_study
    for row in per_fold:
        tracker.log_params(
            {
                f"fold{row['fold']}_{key}": value
                for key, value in row.items()
                if isinstance(value, str)
            }
        )
        tracker.log_metrics(
            {
                f"fold{row['fold']}_{key}": float(value)
                for key, value in row.items()
                if isinstance(value, int | float) and key != "fold"
            }
        )
    summary = study["summary"]
    assert isinstance(summary, dict)  # noqa: S101 - produced by run_study
    tracker.log_metrics(
        {
            f"{stat}_{key}": float(value)
            for key, stats in summary.items()
            for stat, value in stats.items()
            if value is not None
        }
    )
    gap_rows = study["gap_sensitivity"]
    assert isinstance(gap_rows, list)  # noqa: S101 - produced by run_study
    tracker.log_metrics(
        {
            f"gap{int(row['gap_seconds'])}_fold{row['fold']}_ap": float(row["ap"])
            for row in gap_rows
            if row["ap"] is not None
        }
    )
    tracker.log_dict(dict(study), "evaluation.json")


def main(argv: list[str] | None = None) -> None:
    """Run, save and track the study of one registered scorer.

    Args:
        argv: Arguments; ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=run_study.__doc__)
    parser.add_argument("--stem", required=True, choices=sorted([*SCORERS, PLATT_STEM]))
    parser.add_argument("--git-commit", required=True, help="code commit SHA")
    parser.add_argument("--no-robustness", action="store_true")
    parser.add_argument(
        "--platt-base",
        choices=sorted(PLATT_BASES),
        help=f"selected model to calibrate; required for {PLATT_STEM}",
    )
    arguments = parser.parse_args(argv)
    if (arguments.stem == PLATT_STEM) != (arguments.platt_base is not None):
        parser.error(f"--platt-base is required with {PLATT_STEM} and only with it")
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    stem: str = arguments.stem
    make_scorer, params = _resolve(stem, arguments.platt_base)
    frame = load_baseline_frame(str(DATA_DIR), SNAPSHOT_ID)
    settings = TrackingSettings()
    with tracking_run(settings, run_name=stem, tags={"stem": stem}) as tracker:
        study = run_study(
            stem, make_scorer, frame, robustness=not arguments.no_robustness
        )
        study["tracking"] = _run_locator(settings)
        track_study(tracker, study, arguments.git_commit, params)
    output = RESULTS_DIR / stem / "evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(study, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    logger.info("Study %s written to %s; tracking %s", stem, output, study["tracking"])


def _resolve(
    stem: str, platt_base: str | None
) -> tuple[Callable[[], FraudScorer], Mapping[str, MetricValue]]:
    """Return the scorer factory and run parameters for a stem.

    Args:
        stem: Experiment stem.
        platt_base: Stem of the model to calibrate, for :data:`PLATT_STEM`.

    Returns:
        The scorer factory and the parameters to log.

    Raises:
        ValueError: If ``stem`` is the calibrated stem without a base.
    """
    if stem != PLATT_STEM:
        return SCORERS[stem], SCORER_PARAMS[stem]
    if platt_base is None:
        raise ValueError(f"{PLATT_STEM} needs a base model")
    candidate = platt_candidate(PLATT_BASES[platt_base], PLATT_STEM)
    return _tuned(candidate), {**candidate_params(candidate), "platt_base": platt_base}


def _run_locator(settings: TrackingSettings) -> dict[str, str] | None:
    """Return the active MLflow run's tracking URI, experiment and run ids.

    Args:
        settings: Tracking configuration.

    Returns:
        The locator, or ``None`` when tracking is disabled.
    """
    if not settings.enabled:
        return None
    mlflow = importlib.import_module("mlflow")
    run = mlflow.active_run()
    if run is None:
        raise RuntimeError("tracking is enabled but no MLflow run is active")
    return {
        "tracking_uri": str(mlflow.get_tracking_uri()),
        "experiment_id": str(run.info.experiment_id),
        "run_id": str(run.info.run_id),
    }


def _json_default(value: object) -> object:
    """Serialize numpy scalars for :func:`json.dumps`.

    Args:
        value: A value ``json`` cannot encode natively.

    Returns:
        A plain Python value.

    Raises:
        TypeError: If the value has no plain equivalent.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


if __name__ == "__main__":
    main()
