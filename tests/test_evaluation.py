import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ml_project.data import AMOUNT_COLUMN, PCA_COLUMNS, RAW_COLUMNS, TIME_COLUMN
from ml_project.evaluation import (
    FoldScores,
    amount_band,
    average_precision,
    business_cost,
    decline,
    elapsed_hour,
    fold_metrics,
    iter_fold_scores,
    mean_and_spread,
    recurring_rows,
    reliability_table,
)
from ml_project.pipeline import build_learner
from ml_project.splitting import ExpandingWindowSplit
from ml_project.study import (
    BestSingleInputScorer,
    LearnerScorer,
    perturbed,
    run_study,
    track_study,
)


def make_frame(n: int = 400, seed: int = 0) -> pl.DataFrame:
    """Synthetic transactions; frauds have a high V3, one fraud every 10 rows."""
    rng = np.random.default_rng(seed)
    labels = np.array([int(index % 10 == 0) for index in range(n)])
    columns: dict[str, object] = {
        name: rng.normal(size=n).tolist() for name in PCA_COLUMNS
    }
    columns["V3"] = (rng.normal(size=n) + 3.0 * labels).tolist()
    columns[TIME_COLUMN] = [float(index) for index in range(n)]
    columns[AMOUNT_COLUMN] = rng.exponential(50.0, size=n).round(2).tolist()
    frame = pl.DataFrame(columns).with_columns(pl.Series("Class", labels, pl.Int64))
    return frame.select(RAW_COLUMNS)


def test_decline_rule_threshold_falls_with_amount() -> None:
    declined = decline([0.5, 0.5, 0.04, 0.99], [5.0, 4.0, 200.0, 0.0], 5.0)
    # 0.5 > 5/10 is false; 0.5 > 5/9; 0.04 > 5/205; zero amounts never.
    assert declined.tolist() == [False, False, True, False]


@pytest.mark.parametrize(("amounts", "fee"), [([-1.0], 5.0), ([1.0], 0.0)])
def test_decline_rejects_invalid_inputs(amounts: list[float], fee: float) -> None:
    with pytest.raises(ValueError):
        decline([0.5], amounts, fee)


def test_business_cost_counts_missed_amount_and_false_declines() -> None:
    cost = business_cost(
        labels=[1, 1, 0, 0],
        probabilities=[0.9, 0.0, 0.9, 0.0],
        amounts=[100.0, 30.0, 50.0, 10.0],
        fee=5.0,
    )
    assert cost["frauds_caught"] == 1
    assert cost["false_declines"] == 1
    assert cost["missed_fraud_eur"] == 30.0
    assert cost["cost_eur"] == 35.0
    assert cost["approve_all_cost_eur"] == 130.0


def test_average_precision_is_undefined_without_fraud() -> None:
    assert average_precision([0, 0], [0.1, 0.2]) is None
    assert average_precision([], []) is None
    assert average_precision([0, 1], [0.1, 0.2]) == 1.0


def test_copy_weights_score_as_if_copies_were_collapsed() -> None:
    labels, scores = [1, 0, 0, 0], [0.2, 0.9, 0.9, 0.1]
    weighted = average_precision(labels, scores, [1.0, 0.5, 0.5, 1.0])
    collapsed = average_precision([1, 0, 0], [0.2, 0.9, 0.1])
    assert weighted == pytest.approx(collapsed)


def test_reliability_table_bins_every_row_once() -> None:
    rows = reliability_table([0, 1, 0, 1], [0.0, 0.05, 0.6, 1.0], (0.0, 0.1, 0.5, 1.0))
    assert [row["rows"] for row in rows] == [2, 0, 2]
    assert rows[0]["fraud_rate"] == 0.5
    assert rows[1]["mean_p"] is None
    assert rows[2]["frauds"] == 1


@pytest.mark.parametrize("edges", [(0.1, 1.0), (0.0, 0.5), (0.0, 0.5, 0.5, 1.0)])
def test_reliability_table_rejects_bad_edges(edges: Sequence[float]) -> None:
    with pytest.raises(ValueError, match="edges"):
        reliability_table([0], [0.2], edges)


def test_recurring_rows_match_exact_input_vectors_only() -> None:
    frame = make_frame(20)
    train, test = frame.slice(0, 10), frame.slice(10, 10)
    test = pl.concat([test, train.slice(3, 1).with_columns(pl.lit(99.0).alias("Time"))])
    marked = recurring_rows(train, test)
    assert marked.tolist() == [False] * 10 + [True]


def test_amount_bands_and_elapsed_hour() -> None:
    assert amount_band([0.0, 0.01, 5.0, 5.01, 500.0, 500.01]).tolist() == [
        "0",
        "(0, 5]",
        "(0, 5]",
        "(5, 20]",
        "(100, 500]",
        "> 500",
    ]
    assert elapsed_hour([0.0, 3_599.0, 3_600.0, 86_400.0 + 7_200.0]).tolist() == [
        0,
        0,
        1,
        2,
    ]


def test_mean_and_spread_propagates_undefined_folds() -> None:
    assert mean_and_spread([0.2, 0.4]) == pytest.approx(
        {"mean": 0.3, "std": math.sqrt(0.02), "min": 0.2, "max": 0.4}
    )
    assert mean_and_spread([0.2, None])["mean"] is None


def test_heuristic_picks_the_planted_input_from_training_rows() -> None:
    scorer = BestSingleInputScorer()
    scorer.fit(make_frame())
    assert scorer.details["selected_input"] == "+V3"
    with pytest.raises(RuntimeError, match="fit"):
        BestSingleInputScorer().score(make_frame())


class _BrokenScorer:
    name = "broken"
    probabilistic = True
    details: Mapping[str, object] = {}

    def fit(self, frame: pl.DataFrame) -> None:
        return None

    def score(self, frame: pl.DataFrame) -> np.ndarray:
        return np.full(frame.height + 1, 0.5)


def test_fold_scores_reject_a_scorer_with_the_wrong_row_count() -> None:
    frame = make_frame()
    with pytest.raises(ValueError, match="expected"):
        next(iter_fold_scores(_BrokenScorer, frame, ExpandingWindowSplit(n_splits=3)))


def test_fold_scores_fit_each_fold_on_earlier_rows_only() -> None:
    frame = make_frame()
    folds = list(
        iter_fold_scores(BestSingleInputScorer, frame, ExpandingWindowSplit(n_splits=3))
    )
    times = frame[TIME_COLUMN].to_numpy()
    for fold in folds:
        assert times[fold.train_idx].max() < times[fold.test_idx].min()
        assert fold.train_scores.size == fold.train_idx.size


def test_fold_metrics_report_chance_and_probability_views() -> None:
    frame = make_frame()
    fold: FoldScores = next(
        iter_fold_scores(
            lambda: LearnerScorer("logistic", build_learner),
            frame,
            ExpandingWindowSplit(n_splits=3),
        )
    )
    metrics = fold_metrics(fold, frame, probabilistic=True)
    assert metrics["test_frauds"] == 10
    assert metrics["chance_ap"] == pytest.approx(0.1)
    assert metrics["recurring_test_rows"] == 0
    assert metrics["ap"] == metrics["ap_without_recurring"]
    for key in ("brier", "mean_p", "cost_eur", "train_ap"):
        assert isinstance(metrics[key], float)


def test_perturbed_keeps_labels_time_and_valid_amounts() -> None:
    frame = make_frame()
    spread = {name: 1.0 for name in frame.columns}
    spread[AMOUNT_COLUMN] = 1_000.0
    noisy = perturbed(frame, 1.0, spread, seed=0)
    assert noisy["Class"].equals(frame["Class"])
    assert noisy[TIME_COLUMN].equals(frame[TIME_COLUMN])
    assert (noisy[AMOUNT_COLUMN].to_numpy() >= 0).all()
    assert not noisy["V1"].equals(frame["V1"])


class _RecordingTracker:
    def __init__(self) -> None:
        self.params: dict[str, object] = {}
        self.metrics: dict[str, float] = {}
        self.tags: dict[str, str] = {}
        self.dicts: list[str] = []

    def log_params(self, params: Mapping[str, object]) -> None:
        self.params.update(params)

    def log_metrics(
        self, metrics: Mapping[str, float], step: int | None = None
    ) -> None:
        self.metrics.update(metrics)

    def set_tags(self, tags: Mapping[str, str]) -> None:
        self.tags.update(tags)

    def log_dict(self, data: Mapping[str, object], artifact_file: str) -> None:
        self.dicts.append(artifact_file)

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        return None

    def log_text(self, text: str, artifact_file: str) -> None:
        return None

    def log_table(
        self, data: Mapping[str, Sequence[object]], artifact_file: str
    ) -> None:
        return None

    def log_model(self, model: object, **kwargs: object) -> str | None:
        return None


def test_study_records_data_version_split_and_fold_metrics() -> None:
    frame = make_frame()
    study = run_study(
        "01_logistic_baseline",
        lambda: LearnerScorer("logistic", build_learner),
        frame,
        gaps=(),
        robustness=True,
    )
    assert study["window_edges"] == [0.0, 99.75, 199.5, 299.25, 399.0]
    tracker = _RecordingTracker()
    track_study(tracker, study, "abc123", {"C": 1.0})
    assert tracker.params["window_edges"] == "0,99.75,199.5,299.25,399"
    assert tracker.params["dataset_sha256"] == (
        "c08941980a5940ff127d174f07067063756c586dc2496e631ce9d3e40e8b94af"
    )
    assert tracker.params["seed"] == 0
    assert "version_scikit-learn" in tracker.params
    for fold in (1, 2, 3):
        assert f"fold{fold}_ap" in tracker.metrics
    assert "mean_ap" in tracker.metrics
    assert tracker.dicts == ["evaluation.json"]
    assert {row["noise_scale"] for row in study["perturbation"]} == {0.01, 0.1}  # ty: ignore[not-iterable]
