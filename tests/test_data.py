import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from ml_project.data import (
    PCA_COLUMNS,
    RAW_COLUMNS,
    DataValidationError,
    load_manifest,
    load_transactions,
    read_transactions,
    resolve_snapshot_path,
    validate_transactions,
)

SNAPSHOT_ID = "20990101T000000Z"
SOURCE = "creditcard-transactions"


def make_frame() -> pl.DataFrame:
    """Build a small synthetic frame that satisfies the schema."""
    rows = {name: [0.1, -0.2, 0.3] for name in PCA_COLUMNS}
    rows["Time"] = [0.0, 1.0, 2.0]
    rows["Amount"] = [0.0, 12.5, 100.0]
    rows["Class"] = [0, 0, 1]
    return pl.DataFrame(rows).select(RAW_COLUMNS).cast({"Class": pl.Int64})


def write_snapshot(data_dir: Path, frame: pl.DataFrame) -> Path:
    """Write a synthetic snapshot plus manifest under ``data_dir``."""
    raw = data_dir / "raw" / SOURCE / "x"
    raw.mkdir(parents=True)
    csv = raw / "creditcard.csv"
    frame.write_csv(csv)
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    manifests = data_dir / "manifests"
    manifests.mkdir()
    manifest = {
        "snapshot_id": SNAPSHOT_ID,
        "created_at_utc": "2099-01-01T00:00:00Z",
        "status": "active",
        "inputs": [
            {
                "source_id": SOURCE,
                "sha256": digest,
                "relative_path": f"raw/{SOURCE}/x/creditcard.csv",
            }
        ],
    }
    (manifests / f"{SNAPSHOT_ID}.json").write_text(json.dumps(manifest))
    return csv


def test_valid_frame_is_returned_unchanged() -> None:
    frame = make_frame()
    assert validate_transactions(frame).equals(frame)


Mutation = Callable[[pl.DataFrame], pl.DataFrame]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.drop("V7"), "missing=\\['V7'\\]"),
        (lambda f: f.with_columns(pl.lit(1).alias("card_id")), "extra=\\['card_id'\\]"),
        (lambda f: f.cast({"Class": pl.Float64}), "Unexpected dtypes"),
        (lambda f: f.cast({"Amount": pl.Float32}), "Unexpected dtypes"),
        (lambda f: f.clear(), "no rows"),
        (
            lambda f: f.with_columns(pl.Series("V1", [0.1, None, 0.3])),
            "Null values",
        ),
        (
            lambda f: f.with_columns(pl.Series("V2", [0.1, float("nan"), 0.3])),
            "Non-finite",
        ),
        (
            lambda f: f.with_columns(pl.Series("V3", [0.1, float("inf"), 0.3])),
            "Non-finite",
        ),
        (
            lambda f: f.with_columns(pl.Series("Time", [-1.0, 1.0, 2.0])),
            "Time must be non-negative",
        ),
        (
            lambda f: f.with_columns(pl.Series("Amount", [0.0, -5.0, 1.0])),
            "Amount must be non-negative",
        ),
        (
            lambda f: f.with_columns(pl.Series("Class", [0, 2, 1])),
            "only 0 and 1",
        ),
    ],
)
def test_invalid_frames_are_rejected(mutate: Mutation, message: str) -> None:
    with pytest.raises(DataValidationError, match=message):
        validate_transactions(mutate(make_frame()))


def test_snapshot_round_trip(tmp_path: Path) -> None:
    frame = make_frame()
    write_snapshot(tmp_path, frame)
    loaded = load_transactions(SNAPSHOT_ID, tmp_path)
    assert loaded.equals(frame)


def test_unparseable_value_is_rejected(tmp_path: Path) -> None:
    csv = tmp_path / "bad.csv"
    frame = make_frame().with_columns(pl.col("Amount").cast(pl.String))
    frame = frame.with_columns(pl.Series("Amount", ["1.0", "oops", "3.0"]))
    frame.write_csv(csv)
    with pytest.raises(DataValidationError, match="Cannot parse"):
        read_transactions(csv)


def test_missing_manifest_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="Manifest not found"):
        load_manifest("absent", tmp_path)


@pytest.mark.parametrize(
    "patch",
    [
        {"sha256": "abc"},
        {"source_id": "Bad Source"},
        {"relative_path": ""},
    ],
)
def test_malformed_manifest_input_is_rejected(
    tmp_path: Path, patch: dict[str, str]
) -> None:
    write_snapshot(tmp_path, make_frame())
    path = tmp_path / "manifests" / f"{SNAPSHOT_ID}.json"
    document = json.loads(path.read_text())
    document["inputs"][0].update(patch)
    path.write_text(json.dumps(document))
    with pytest.raises(DataValidationError, match="Invalid manifest"):
        load_manifest(SNAPSHOT_ID, tmp_path)


def test_manifest_without_inputs_is_rejected(tmp_path: Path) -> None:
    write_snapshot(tmp_path, make_frame())
    path = tmp_path / "manifests" / f"{SNAPSHOT_ID}.json"
    document = json.loads(path.read_text())
    document["inputs"] = []
    path.write_text(json.dumps(document))
    with pytest.raises(DataValidationError, match="Invalid manifest"):
        load_manifest(SNAPSHOT_ID, tmp_path)


def test_unlisted_source_is_rejected(tmp_path: Path) -> None:
    write_snapshot(tmp_path, make_frame())
    manifest = load_manifest(SNAPSHOT_ID, tmp_path)
    with pytest.raises(DataValidationError, match="not in manifest"):
        resolve_snapshot_path(manifest, "other-source", tmp_path)


def test_digest_mismatch_is_rejected(tmp_path: Path) -> None:
    csv = write_snapshot(tmp_path, make_frame())
    csv.write_text(csv.read_text() + "\n")
    manifest = load_manifest(SNAPSHOT_ID, tmp_path)
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        resolve_snapshot_path(manifest, SOURCE, tmp_path)


def test_missing_snapshot_file_is_rejected(tmp_path: Path) -> None:
    csv = write_snapshot(tmp_path, make_frame())
    csv.unlink()
    manifest = load_manifest(SNAPSHOT_ID, tmp_path)
    with pytest.raises(DataValidationError, match="not found"):
        resolve_snapshot_path(manifest, SOURCE, tmp_path)


def test_path_outside_data_folder_is_rejected(tmp_path: Path) -> None:
    write_snapshot(tmp_path, make_frame())
    path = tmp_path / "manifests" / f"{SNAPSHOT_ID}.json"
    document = json.loads(path.read_text())
    document["inputs"][0]["relative_path"] = "../outside.csv"
    path.write_text(json.dumps(document))
    manifest = load_manifest(SNAPSHOT_ID, tmp_path)
    with pytest.raises(DataValidationError, match="leaves the data folder"):
        resolve_snapshot_path(manifest, SOURCE, tmp_path)
