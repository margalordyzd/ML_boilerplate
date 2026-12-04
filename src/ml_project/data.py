"""Load and validate the registered credit card transactions.

The loaders here only read a registered raw snapshot and check it against the
input schema. They hold no task logic: no horizon, lag, label shift, split,
imputation or feature derivation.
"""

import hashlib
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ml_project import PROJECT_ROOT

logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data"
SOURCE_ID = "creditcard-transactions"
TARGET_COLUMN = "Class"
TIME_COLUMN = "Time"
AMOUNT_COLUMN = "Amount"
PCA_COLUMNS: tuple[str, ...] = tuple(f"V{index}" for index in range(1, 29))
RAW_COLUMNS: tuple[str, ...] = (
    TIME_COLUMN,
    *PCA_COLUMNS,
    AMOUNT_COLUMN,
    TARGET_COLUMN,
)
RAW_SCHEMA: Mapping[str, pl.DataType | type[pl.DataType]] = {
    **{name: pl.Float64 for name in RAW_COLUMNS if name != TARGET_COLUMN},
    TARGET_COLUMN: pl.Int64,
}
_FLOAT_COLUMNS = tuple(name for name in RAW_COLUMNS if name != TARGET_COLUMN)
_CHUNK_BYTES = 1 << 20

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
SourceId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]*$")]


class DataValidationError(ValueError):
    """Raised when a data file, manifest or frame breaks the input schema."""


class ManifestInput(BaseModel):
    """One raw source pinned by a snapshot manifest."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    source_id: SourceId
    sha256: Sha256
    relative_path: Annotated[str, Field(min_length=1)]


class SnapshotManifest(BaseModel):
    """The raw inputs used by one build, as written by ``register-ml-data``."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    snapshot_id: Annotated[str, Field(min_length=1)]
    created_at_utc: str
    status: str
    inputs: Annotated[tuple[ManifestInput, ...], Field(min_length=1)]


def load_manifest(snapshot_id: str, data_dir: Path = DATA_DIR) -> SnapshotManifest:
    """Read and validate one snapshot manifest.

    Args:
        snapshot_id: Manifest identifier, the file stem under ``manifests/``.
        data_dir: Root of the local ``data/`` folder.

    Returns:
        The validated manifest.

    Raises:
        DataValidationError: If the file is absent or does not match the schema.
    """
    path = data_dir / "manifests" / f"{snapshot_id}.json"
    if not path.is_file():
        raise DataValidationError(f"Manifest not found: {path}")
    try:
        return SnapshotManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise DataValidationError(f"Invalid manifest {path}: {error}") from error


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks.

    Args:
        path: File to hash.

    Returns:
        The lowercase hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_snapshot_path(
    manifest: SnapshotManifest, source_id: str = SOURCE_ID, data_dir: Path = DATA_DIR
) -> Path:
    """Locate a source file named by a manifest and verify its digest.

    Args:
        manifest: Validated manifest listing the pinned inputs.
        source_id: Source to resolve.
        data_dir: Root of the local ``data/`` folder.

    Returns:
        Path of the verified raw file.

    Raises:
        DataValidationError: If the source is not listed, the path leaves
            ``data_dir``, the file is missing, or its digest differs.
    """
    entry = next(
        (item for item in manifest.inputs if item.source_id == source_id), None
    )
    if entry is None:
        raise DataValidationError(
            f"Source {source_id!r} is not in manifest {manifest.snapshot_id}"
        )
    root = data_dir.resolve()
    path = (root / entry.relative_path).resolve()
    if not path.is_relative_to(root):
        raise DataValidationError(f"Manifest path leaves the data folder: {path}")
    if not path.is_file():
        raise DataValidationError(f"Raw snapshot file not found: {path}")
    if file_sha256(path) != entry.sha256:
        raise DataValidationError(f"SHA-256 mismatch for {source_id!r} at {path}")
    return path


def validate_transactions(frame: pl.DataFrame) -> pl.DataFrame:
    """Check a transactions frame against the input schema.

    Checks the exact column set, dtypes, row count, nulls, non-finite values,
    ``Time`` and ``Amount`` signs, and the ``Class`` labels. The frame is
    returned unchanged; nothing is cleaned or dropped.

    Args:
        frame: Candidate transactions with the raw columns.

    Returns:
        The same frame, once every check has passed.

    Raises:
        DataValidationError: On the first group of violations found.
    """
    missing = [name for name in RAW_COLUMNS if name not in frame.columns]
    extra = [name for name in frame.columns if name not in RAW_COLUMNS]
    if missing or extra:
        raise DataValidationError(f"Columns differ: missing={missing}, extra={extra}")
    wrong = {
        name: str(frame.schema[name])
        for name, expected in RAW_SCHEMA.items()
        if frame.schema[name] != expected
    }
    if wrong:
        raise DataValidationError(f"Unexpected dtypes (name: found): {wrong}")
    if frame.height == 0:
        raise DataValidationError("The transactions frame has no rows")
    null_counts = frame.null_count().row(0, named=True)
    nulls = {name: count for name, count in null_counts.items() if count}
    if nulls:
        raise DataValidationError(f"Null values (name: count): {nulls}")
    non_finite = {
        name: int(count)
        for name in _FLOAT_COLUMNS
        if (count := (~frame[name].is_finite()).sum())
    }
    if non_finite:
        raise DataValidationError(f"Non-finite values (name: count): {non_finite}")
    if (frame[TIME_COLUMN] < 0).any():
        raise DataValidationError(f"{TIME_COLUMN} must be non-negative")
    if (frame[AMOUNT_COLUMN] < 0).any():
        raise DataValidationError(f"{AMOUNT_COLUMN} must be non-negative")
    if not frame[TARGET_COLUMN].is_in([0, 1]).all():
        raise DataValidationError(f"{TARGET_COLUMN} must contain only 0 and 1")
    return frame


def read_transactions(path: Path) -> pl.DataFrame:
    """Read a raw transactions CSV and validate it.

    Args:
        path: CSV file with a header row of the raw columns.

    Returns:
        The validated frame, in file order.

    Raises:
        DataValidationError: If a value cannot be parsed or the schema fails.
    """
    try:
        frame = pl.read_csv(path, schema_overrides=RAW_SCHEMA)
    except pl.exceptions.PolarsError as error:
        raise DataValidationError(f"Cannot parse {path}: {error}") from error
    validate_transactions(frame)
    logger.info("Read %d validated transactions from %s", frame.height, path.name)
    return frame


def load_transactions(snapshot_id: str, data_dir: Path = DATA_DIR) -> pl.DataFrame:
    """Load the registered transactions pinned by a snapshot manifest.

    Args:
        snapshot_id: Manifest identifier, for example ``20261204T141009Z``.
        data_dir: Root of the local ``data/`` folder.

    Returns:
        The validated raw frame, in file order.
    """
    manifest = load_manifest(snapshot_id, data_dir)
    path = resolve_snapshot_path(manifest, SOURCE_ID, data_dir)
    return read_transactions(path)
