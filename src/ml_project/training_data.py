"""Build the versioned training dataset and its model inputs.

Steps, in order, all before any split:

1. Load the raw snapshot pinned by a manifest (:mod:`ml_project.data`).
2. Apply the duplicate policy (:func:`deduplicate`). The project default is
   :attr:`DuplicatePolicy.KEEP`; see ``docs/ml/training-data.md``.
3. Write the result as Parquet under ``data/processed/`` with a lineage entry
   (:func:`build_training_dataset`).

:func:`to_training_data` then separates model inputs, labels and the time
sort key. No statistic is fitted here: everything is row-wise or an exact-row
identity, so nothing depends on which rows end up in a training fold.
"""

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from ml_project.data import (
    AMOUNT_COLUMN,
    DATA_DIR,
    PCA_COLUMNS,
    RAW_COLUMNS,
    SOURCE_ID,
    TARGET_COLUMN,
    TIME_COLUMN,
    DataValidationError,
    Sha256,
    file_sha256,
    load_manifest,
    load_transactions,
    validate_transactions,
)

logger = logging.getLogger(__name__)

INPUT_COLUMNS: tuple[str, ...] = (AMOUNT_COLUMN, *PCA_COLUMNS)
"""Columns known at authorization (locked): ``Amount`` and ``V1``..``V28``."""
COPY_KEY_COLUMNS: tuple[str, ...] = (TIME_COLUMN, *INPUT_COLUMNS)
"""Columns that define a copy for :func:`copy_counts`; ``Class`` is excluded."""
COPIES_COLUMN = "copies"
DATASET_NAME = "transactions"
DATASET_FILE = "transactions.parquet"
ENTRY_POINT = "ml_project.training_data:build_training_dataset"
LINEAGE_SCHEMA_VERSION = 1


class DuplicatePolicy(StrEnum):
    """How exact copies of a row (all 31 columns equal) are handled.

    Copies always share one ``Time``, so a time cut never separates them.
    """

    KEEP = "keep"
    """Keep every row: copies are treated as separate authorizations."""
    DROP = "drop"
    """Keep the first row of each set of copies, in file order.

    Rows are dropped only when all 31 columns, ``Class`` included, are equal,
    so rows with the same inputs but different labels are both kept.
    """


@dataclass(frozen=True)
class TrainingData:
    """Model inputs, labels and the time sort key, aligned by row.

    Attributes:
        inputs: ``Amount`` and ``V1``..``V28``; never ``Time`` or ``Class``.
        labels: ``Class``, 1 for fraud and 0 otherwise.
        times: ``Time`` in seconds; a sort and split key, not a feature.
        copies: Number of rows with the same ``Time``, ``Amount`` and
            ``V1``..``V28`` as this one, itself included; ``Class`` plays no
            part. An evaluation weight (``1 / copies`` scores as if copies
            were collapsed) and slice key only, never a model input.
    """

    inputs: pl.DataFrame
    labels: pl.Series
    times: pl.Series
    copies: pl.Series


def copy_counts(frame: pl.DataFrame) -> pl.Series:
    """Count, for each row, the rows with the same time and inputs.

    The key is ``Time``, ``Amount`` and ``V1``..``V28``. ``Class`` is left out
    so the count never depends on the label. Because ``Time`` is in the key,
    every row counted lies in the same second, so the count is the same
    whichever fold the row falls in. Use it only as an evaluation weight or
    slice key, never as a model input: it is not known at authorization.

    Args:
        frame: Validated transactions.

    Returns:
        A ``UInt32`` series named ``copies``, at least 1 for every row.
    """
    validate_transactions(frame)
    return frame.select(
        pl.len().over(COPY_KEY_COLUMNS).alias(COPIES_COLUMN)
    ).to_series()


def deduplicate(frame: pl.DataFrame, policy: DuplicatePolicy) -> pl.DataFrame:
    """Apply the duplicate policy to the full frame, before any split.

    Args:
        frame: Validated transactions in file order.
        policy: What to do with exact copies.

    Returns:
        The frame unchanged for ``KEEP``; for ``DROP``, the first row of each
        set of copies in the original order.
    """
    validate_transactions(frame)
    if policy is DuplicatePolicy.KEEP:
        return frame
    deduplicated = frame.unique(maintain_order=True, keep="first")
    logger.info("Dropped %d exact copies", frame.height - deduplicated.height)
    return deduplicated


def build_labels(frame: pl.DataFrame) -> pl.Series:
    """Return the label: ``Class`` exactly as supplied (1 = fraud).

    The source and delay of ``Class`` are unknown, so no relabelling, delay
    or censoring is applied.

    Args:
        frame: Validated transactions.

    Returns:
        The ``Class`` series as ``Int64``.
    """
    validate_transactions(frame)
    return frame[TARGET_COLUMN]


def to_training_data(frame: pl.DataFrame) -> TrainingData:
    """Separate model inputs, labels, time key and copy counts.

    Args:
        frame: Validated transactions, after :func:`deduplicate`.

    Returns:
        The aligned parts, in the frame's row order.
    """
    return TrainingData(
        inputs=frame.select(INPUT_COLUMNS),
        labels=build_labels(frame),
        times=frame[TIME_COLUMN],
        copies=copy_counts(frame),
    )


class UpstreamInput(BaseModel):
    """One raw input a derived dataset was built from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    sha256: Sha256


class LineageEntry(BaseModel):
    """Provenance of one derived dataset file under ``data/processed/``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str
    relative_path: str
    sha256: Sha256
    rows: Annotated[int, Field(ge=1)]
    positives: Annotated[int, Field(ge=0)]
    snapshot_id: str
    upstream: tuple[UpstreamInput, ...]
    entry_point: str
    git_commit: Annotated[str, Field(min_length=1)]
    config: dict[str, str]
    config_sha256: Sha256
    grain: str
    units: dict[str, str]
    rules: tuple[str, ...]
    built_at_utc: str


class Lineage(BaseModel):
    """Content of ``data/processed/lineage.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = LINEAGE_SCHEMA_VERSION
    datasets: list[LineageEntry] = []


def dataset_id(snapshot_id: str, policy: DuplicatePolicy) -> str:
    """Name a training dataset version.

    Args:
        snapshot_id: Manifest the dataset is built from.
        policy: Duplicate policy applied.

    Returns:
        An identifier such as ``transactions-keep@20261204T141009Z``.
    """
    return f"{DATASET_NAME}-{policy.value}@{snapshot_id}"


def dataset_relative_path(snapshot_id: str, policy: DuplicatePolicy) -> str:
    """Return the dataset file path relative to ``data/``.

    Args:
        snapshot_id: Manifest the dataset is built from.
        policy: Duplicate policy applied.

    Returns:
        ``processed/transactions-<policy>/<snapshot_id>/transactions.parquet``.
    """
    return f"processed/{DATASET_NAME}-{policy.value}/{snapshot_id}/{DATASET_FILE}"


def read_lineage(data_dir: Path = DATA_DIR) -> Lineage:
    """Read ``processed/lineage.json``, or return an empty lineage.

    Args:
        data_dir: Root of the local ``data/`` folder.

    Returns:
        The validated lineage.

    Raises:
        DataValidationError: If the file exists but does not match the schema.
    """
    path = data_dir / "processed" / "lineage.json"
    if not path.is_file():
        return Lineage()
    try:
        return Lineage.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise DataValidationError(f"Invalid lineage {path}: {error}") from error


def _write_lineage(lineage: Lineage, data_dir: Path) -> None:
    """Write ``processed/lineage.json``.

    Args:
        lineage: Lineage to store.
        data_dir: Root of the local ``data/`` folder.
    """
    path = data_dir / "processed" / "lineage.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lineage.model_dump_json(indent=2) + "\n", encoding="utf-8")


def build_training_dataset(
    snapshot_id: str,
    policy: DuplicatePolicy,
    git_commit: str,
    data_dir: Path = DATA_DIR,
) -> LineageEntry:
    """Build the training dataset from a manifest and record its lineage.

    The raw digest is verified, the duplicate policy applied, and the frame
    written to Parquet in raw file order. An existing lineage entry for the
    same file is replaced.

    Args:
        snapshot_id: Manifest to build from.
        policy: Duplicate policy to apply.
        git_commit: Commit of the code that builds the dataset; add a
            ``-dirty`` suffix when the working tree has uncommitted changes.
        data_dir: Root of the local ``data/`` folder.

    Returns:
        The lineage entry written.

    Raises:
        DataValidationError: If the manifest, raw file or schema is invalid.
        ValueError: If ``git_commit`` is blank.
    """
    if not git_commit.strip():
        raise ValueError("git_commit must not be blank")
    manifest = load_manifest(snapshot_id, data_dir)
    frame = deduplicate(load_transactions(snapshot_id, data_dir), policy)
    relative_path = dataset_relative_path(snapshot_id, policy)
    path = data_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    config = {
        "snapshot_id": snapshot_id,
        "duplicate_policy": policy.value,
        "columns": ",".join(RAW_COLUMNS),
    }
    entry = LineageEntry(
        dataset_id=dataset_id(snapshot_id, policy),
        relative_path=relative_path,
        sha256=file_sha256(path),
        rows=frame.height,
        positives=int(frame[TARGET_COLUMN].sum()),
        snapshot_id=snapshot_id,
        upstream=tuple(
            UpstreamInput(source_id=item.source_id, sha256=item.sha256)
            for item in manifest.inputs
            if item.source_id == SOURCE_ID
        ),
        entry_point=ENTRY_POINT,
        git_commit=git_commit.strip(),
        config=config,
        config_sha256=hashlib.sha256(
            json.dumps(config, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        grain="one card transaction (authorization); row order = raw file order",
        units={
            TIME_COLUMN: "seconds since the first transaction in the file",
            AMOUNT_COLUMN: "euros",
            "V1..V28": "unitless principal components",
            TARGET_COLUMN: "1 = fraud, 0 = otherwise",
        },
        rules=(
            "schema validated: 31 columns, no nulls, finite, Time and Amount >= 0",
            f"duplicate policy {policy.value}: exact copies (all columns equal) "
            + ("kept" if policy is DuplicatePolicy.KEEP else "reduced to first"),
            "zero amounts kept",
            "no filter, imputation, outlier removal, resampling or feature",
        ),
        built_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    lineage = read_lineage(data_dir)
    lineage.datasets = [
        item for item in lineage.datasets if item.relative_path != relative_path
    ] + [entry]
    _write_lineage(lineage, data_dir)
    logger.info("Built %s with %d rows", entry.dataset_id, entry.rows)
    return entry


def load_training_dataset(
    snapshot_id: str, policy: DuplicatePolicy, data_dir: Path = DATA_DIR
) -> pl.DataFrame:
    """Load a built training dataset after checking it against its lineage.

    Args:
        snapshot_id: Manifest the dataset was built from.
        policy: Duplicate policy it was built with.
        data_dir: Root of the local ``data/`` folder.

    Returns:
        The validated frame, in raw file order.

    Raises:
        DataValidationError: If the dataset is not built, its digest differs
            from the lineage, or it fails the schema.
    """
    relative_path = dataset_relative_path(snapshot_id, policy)
    entry = next(
        (
            item
            for item in read_lineage(data_dir).datasets
            if item.relative_path == relative_path
        ),
        None,
    )
    command = (
        "uv run python -m ml_project.training_data "
        f'--snapshot {snapshot_id} --policy {policy.value} --git-commit "<sha>"'
    )
    path = data_dir / relative_path
    if entry is None or not path.is_file():
        raise DataValidationError(
            f"Dataset {relative_path} is not built; run {command}"
        )
    if file_sha256(path) != entry.sha256:
        raise DataValidationError(f"SHA-256 mismatch for {relative_path}; rebuild it")
    frame = validate_transactions(pl.read_parquet(path))
    if frame.height != entry.rows:
        raise DataValidationError(f"Row count differs from lineage for {relative_path}")
    return frame


def main(argv: list[str] | None = None) -> None:
    """Build one training dataset from the command line.

    Args:
        argv: Arguments; ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=build_training_dataset.__doc__)
    parser.add_argument("--snapshot", required=True, help="manifest snapshot id")
    parser.add_argument(
        "--policy", required=True, choices=[item.value for item in DuplicatePolicy]
    )
    parser.add_argument("--git-commit", required=True, help="code commit SHA")
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    entry = build_training_dataset(
        arguments.snapshot, DuplicatePolicy(arguments.policy), arguments.git_commit
    )
    logger.info("Dataset %s sha256 %s", entry.dataset_id, entry.sha256)


if __name__ == "__main__":
    main()
