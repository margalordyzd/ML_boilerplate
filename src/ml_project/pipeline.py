"""Baseline fraud-scoring pipeline, declared as a skrub DataOps graph.

The graph has three layers:

1. **Source.** The versioned training dataset (every row kept) is loaded and
   checked against its lineage digest, then separated into inputs, labels,
   the ``Time`` sort key and the copy count by
   :func:`ml_project.training_data.to_training_data`. Nothing is fitted
   here: every step is row-wise or an exact-row identity.
2. **Inputs and target.** ``Amount`` and ``V1``..``V28`` are marked as ``X``
   and ``Class`` as ``y`` before any fitted step. The locked
   :class:`~ml_project.splitting.ExpandingWindowSplit` is attached to ``X``
   with ``Time`` passed only as the ``times`` split argument. ``Time`` and
   ``copies`` never enter ``X``.
3. **Features and model, after the marker.** ``Amount`` goes on a log scale
   with a fixed per-row formula; standardization and logistic regression
   are fitted on the training rows of each fold only.

Leakage guards: nothing is fitted on the full frame, no input is derived
from ``Time``, and the copy count is never an input. The functions here only
declare the graph; they do not fit it.
"""

from pathlib import Path

import polars as pl
import skrub
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml_project.data import AMOUNT_COLUMN, DataValidationError, file_sha256
from ml_project.splitting import ExpandingWindowSplit
from ml_project.training_data import (
    INPUT_COLUMNS,
    DuplicatePolicy,
    dataset_relative_path,
    load_training_dataset,
    to_training_data,
)

SNAPSHOT_ID = "20261204T141009Z"
"""Raw snapshot the baseline dataset ``transactions-keep@<id>`` is built from."""
DUPLICATE_POLICY = DuplicatePolicy.KEEP
"""Duplicate policy of the baseline dataset (every row kept)."""
DATASET_SHA256 = "c08941980a5940ff127d174f07067063756c586dc2496e631ce9d3e40e8b94af"
"""Pinned Parquet digest of ``transactions-keep@20261204T141009Z``.

The lineage file can be rewritten by a rebuild; this constant cannot, so a
rebuild that changes the rows fails loudly instead of silently changing every
reported number.
"""
LOG_AMOUNT_COLUMN = "log1p_Amount"
"""Name of the input that replaces ``Amount``: ``log(1 + Amount)``."""
N_SPLITS = 3
"""Locked number of expanding-window refits."""
GAP_SECONDS = 0.0
"""Locked delay from the last training row to prediction time."""
HORIZON_SECONDS = 0.0
"""Locked lead from prediction time to the labelled event."""
MAX_ITER = 1_000
"""Solver iteration limit, raised from the default only so lbfgs converges."""
BASELINE_MODEL_STEP = "logistic_regression"
"""Name of the model step in the graph (the baseline's name is kept)."""
SCORING = "average_precision"
"""Locked comparison metric (area under the precision-recall curve)."""


def load_baseline_frame(data_dir: str, snapshot_id: str) -> pl.DataFrame:
    """Load the versioned baseline dataset after checking its pinned digest.

    The Parquet file must match :data:`DATASET_SHA256` before it is read, and
    then its lineage entry and schema (:func:`load_training_dataset`).

    Args:
        data_dir: Root of the local ``data/`` folder.
        snapshot_id: Raw snapshot the dataset was built from; only
            :data:`SNAPSHOT_ID` has a pinned digest.

    Returns:
        The validated transactions in raw file order, every row kept.

    Raises:
        DataValidationError: If ``snapshot_id`` has no pinned digest, or the
            dataset file differs from :data:`DATASET_SHA256`, its lineage or
            the schema.
    """
    if snapshot_id != SNAPSHOT_ID:
        raise DataValidationError(
            f"No pinned digest for snapshot {snapshot_id!r}; only {SNAPSHOT_ID!r} "
            "is pinned in ml_project.pipeline.DATASET_SHA256"
        )
    root = Path(data_dir)
    path = root / dataset_relative_path(snapshot_id, DUPLICATE_POLICY)
    if path.is_file() and file_sha256(path) != DATASET_SHA256:
        raise DataValidationError(
            f"{path} does not match the pinned digest {DATASET_SHA256}"
        )
    return load_training_dataset(snapshot_id, DUPLICATE_POLICY, root)


def log_amount(inputs: pl.DataFrame) -> pl.DataFrame:
    """Replace ``Amount`` with ``log(1 + Amount)``, keeping column order.

    The formula is fixed and applied row by row, so the output does not
    depend on which rows are in a training fold and is the same in training
    and at authorization. Zero amounts map to 0.

    Args:
        inputs: Model inputs: exactly ``Amount`` and ``V1``..``V28``.

    Returns:
        The inputs with ``Amount`` replaced by ``log1p_Amount``.

    Raises:
        ValueError: If the columns differ from the locked inputs, or
            ``Amount`` holds a missing, non-finite or negative value.
    """
    if tuple(inputs.columns) != INPUT_COLUMNS:
        raise ValueError(
            f"Expected input columns {list(INPUT_COLUMNS)}, got {inputs.columns}"
        )
    amount = inputs[AMOUNT_COLUMN]
    if amount.null_count():
        raise ValueError(f"{AMOUNT_COLUMN} must not contain missing values")
    values = amount.cast(pl.Float64)
    if not values.is_finite().all() or bool((values < 0).any()):
        raise ValueError(f"{AMOUNT_COLUMN} must be finite and non-negative")
    return inputs.with_columns(values.log1p().alias(AMOUNT_COLUMN)).rename(
        {AMOUNT_COLUMN: LOG_AMOUNT_COLUMN}
    )


def build_learner(
    data_dir_preview: str | Path | None = None,
    snapshot_id: str = SNAPSHOT_ID,
    estimator: BaseEstimator | None = None,
    model_step: str = BASELINE_MODEL_STEP,
) -> skrub.SkrubLearner:
    """Declare the unfitted pipeline: the logistic baseline by default.

    Args:
        data_dir_preview: Optional ``data/`` folder used only to preview the
            graph while it is declared. Leave ``None`` to declare it without
            data; the folder is then supplied as ``data_dir`` at fit time.
        snapshot_id: Raw snapshot of the versioned dataset to load.
        estimator: Unfitted classifier with ``predict_proba`` that replaces
            the baseline's ``LogisticRegression(max_iter=MAX_ITER)``. The
            source, inputs and standardization stay the same, so a candidate
            changes only the model.
        model_step: Name of the model step, used by ``find_fitted_estimator``.

    Returns:
        An unfitted learner. It takes ``{"data_dir": <path>}``, carries the
        locked time splitter and the average-precision scorer, and predicts
        fraud probabilities with ``predict_proba``.
    """
    data_dir = (
        skrub.var("data_dir", value=str(data_dir_preview))
        if data_dir_preview is not None
        else skrub.var("data_dir")
    )

    # Layer 1: the versioned dataset, split by column into inputs, labels,
    # the time sort key and the copy count. Row-wise only; nothing is fitted.
    frame = data_dir.skb.apply_func(load_baseline_frame, snapshot_id).skb.set_name(
        "transactions"
    )
    parts = frame.skb.apply_func(to_training_data).skb.set_name("training_data")

    # Layer 2: X is exactly Amount and V1..V28, marked before any fitted step.
    # Time reaches only the splitter; copies is never selected.
    X = parts.inputs.skb.mark_as_X(
        cv=ExpandingWindowSplit(
            n_splits=N_SPLITS, gap=GAP_SECONDS, horizon=HORIZON_SECONDS
        ),
        split_kwargs={"times": parts.times},
    )
    y = parts.labels.skb.mark_as_y()

    # Layer 3: features after the marker. The log transform is stateless;
    # the scaler and the model are fitted on each fold's training rows only.
    features = X.skb.apply_func(log_amount).skb.set_name("log_amount")
    scaled = features.skb.apply(StandardScaler()).skb.set_name("standardize")
    model = LogisticRegression(max_iter=MAX_ITER) if estimator is None else estimator
    predictions = scaled.skb.apply(model, y=y)
    predictions = predictions.skb.set_name(model_step).skb.with_scoring(
        SCORING, name=SCORING
    )
    return predictions.skb.make_learner()
