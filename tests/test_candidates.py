import json

import numpy as np
import polars as pl
import pytest

from ml_project.candidates import (
    BASELINE_CANDIDATE,
    CANDIDATES,
    DROPPED_CANDIDATES,
    Candidate,
    TunedScorer,
    _grid,
    _logistic,
    apply_platt,
    fit_platt,
    platt_candidate,
)
from ml_project.data import AMOUNT_COLUMN, PCA_COLUMNS, RAW_COLUMNS, TIME_COLUMN
from ml_project.study import PLATT_BASES, PLATT_STEM, SCORERS, _resolve, main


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


def test_grid_expands_every_combination_in_fixed_order() -> None:
    assert _grid(a=(1, 2), b=(3, 4)) == (
        {"a": 1, "b": 3},
        {"a": 1, "b": 4},
        {"a": 2, "b": 3},
        {"a": 2, "b": 4},
    )


def test_registered_grids_match_the_approved_design_notes() -> None:
    sizes = {stem: len(candidate.grid) for stem, candidate in CANDIDATES.items()}
    assert sizes == {
        "02_logistic_tuned_c": 4,
        "03_hist_gradient_boosting": 4,
        "04_random_forest": 8,
        "06_xgboost": 4,
    }
    assert not any(candidate.calibrate for candidate in CANDIDATES.values())


def test_dropped_candidates_cannot_be_run_or_calibrated() -> None:
    assert DROPPED_CANDIDATES == {"05_adaboost"}
    for stem in DROPPED_CANDIDATES:
        assert stem not in CANDIDATES
        assert stem not in SCORERS
        assert stem not in PLATT_BASES
        with pytest.raises(SystemExit):
            main(["--stem", stem, "--git-commit", "x"])


def test_tuned_scorer_selects_a_grid_point_from_inner_windows() -> None:
    scorer = TunedScorer(CANDIDATES["02_logistic_tuned_c"])
    scorer.fit(make_frame())
    selected = json.loads(str(scorer.details["selected_params"]))
    assert selected in [dict(point) for point in CANDIDATES["02_logistic_tuned_c"].grid]
    assert len(json.loads(str(scorer.details["inner_ap_by_point"]))) == 4
    proba = scorer.score(make_frame(50, seed=1))
    assert proba.shape == (50,)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert scorer.coefficients() is not None


def test_ties_go_to_the_first_grid_point() -> None:
    same = Candidate("x", "x", _logistic, ({"C": 1.0}, {"C": 1.0}))
    scorer = TunedScorer(same)
    scorer.fit(make_frame())
    aps = json.loads(str(scorer.details["inner_ap_by_point"]))
    assert aps[0] == aps[1]
    assert scorer.details["selected_params"] == '{"C": 1.0}'


def test_tuned_scorer_rejects_an_inner_window_without_fraud() -> None:
    frame = make_frame().with_columns(
        pl.when(pl.col(TIME_COLUMN) >= 133)
        .then(0)
        .otherwise(pl.col("Class"))
        .alias("Class")
    )
    with pytest.raises(ValueError, match="no fraud"):
        TunedScorer(BASELINE_CANDIDATE).fit(frame)


def test_score_before_fit_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        TunedScorer(BASELINE_CANDIDATE).score(make_frame())


def test_platt_map_is_increasing_and_keeps_the_ranking() -> None:
    rng = np.random.default_rng(0)
    proba = rng.uniform(0.0, 1.0, size=500)
    labels = (rng.uniform(size=500) < proba**2).astype(int)
    slope, intercept = fit_platt(proba, labels)
    mapped = apply_platt(proba, slope, intercept)
    assert slope > 0
    assert np.array_equal(np.argsort(proba), np.argsort(mapped))


@pytest.mark.parametrize(
    ("proba", "labels", "message"),
    [
        (np.array([0.2, 0.3]), np.array([0, 0]), "both classes"),
        (np.array([0.9, 0.8, 0.1, 0.2]), np.array([0, 0, 1, 1]), "positive"),
    ],
)
def test_fit_platt_rejects_degenerate_inputs(
    proba: np.ndarray, labels: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        fit_platt(proba, labels)


def test_platt_candidate_calibrates_inside_the_training_fold() -> None:
    candidate = platt_candidate(BASELINE_CANDIDATE, PLATT_STEM)
    scorer = TunedScorer(candidate)
    scorer.fit(make_frame())
    assert float(scorer.details["platt_slope"]) > 0  # ty: ignore[invalid-argument-type]
    raw = TunedScorer(BASELINE_CANDIDATE)
    raw.fit(make_frame())
    test = make_frame(60, seed=2)
    assert np.array_equal(
        np.argsort(raw.score(test), kind="stable"),
        np.argsort(scorer.score(test), kind="stable"),
    )


def test_platt_stem_needs_a_base_model() -> None:
    with pytest.raises(ValueError, match="base model"):
        _resolve(PLATT_STEM, None)
    _, params = _resolve(PLATT_STEM, "01_logistic_baseline")
    assert params["platt"] is True
    assert params["platt_base"] == "01_logistic_baseline"


def test_cli_rejects_a_platt_base_without_the_platt_stem() -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--stem",
                "02_logistic_tuned_c",
                "--git-commit",
                "x",
                "--platt-base",
                "01_logistic_baseline",
            ]
        )
