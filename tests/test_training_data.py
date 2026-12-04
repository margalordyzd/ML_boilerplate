import hashlib
import json
from pathlib import Path

import polars as pl
import pytest

from ml_project.data import PCA_COLUMNS, RAW_COLUMNS, DataValidationError
from ml_project.training_data import (
    INPUT_COLUMNS,
    DuplicatePolicy,
    build_labels,
    build_training_dataset,
    copy_counts,
    dataset_id,
    deduplicate,
    load_training_dataset,
    main,
    read_lineage,
    to_training_data,
)

SNAPSHOT_ID = "20990101T000000Z"
SOURCE = "creditcard-transactions"


def make_frame() -> pl.DataFrame:
    """Five synthetic rows; rows 1 and 2 are exact copies (a repeated fraud)."""
    values = [0.1, 0.5, 0.5, -0.2, 0.3]
    rows: dict[str, list[float]] = {name: values for name in PCA_COLUMNS}
    rows["Time"] = [0.0, 1.0, 1.0, 1.0, 2.0]
    rows["Amount"] = [0.0, 9.0, 9.0, 9.0, 100.0]
    frame = pl.DataFrame(rows).with_columns(
        pl.Series("Class", [0, 1, 1, 0, 0], dtype=pl.Int64)
    )
    return frame.select(RAW_COLUMNS)


def write_snapshot(data_dir: Path, frame: pl.DataFrame) -> None:
    raw = data_dir / "raw" / SOURCE / "x"
    raw.mkdir(parents=True)
    csv = raw / "creditcard.csv"
    frame.write_csv(csv)
    manifest = {
        "snapshot_id": SNAPSHOT_ID,
        "created_at_utc": "2099-01-01T00:00:00Z",
        "status": "active",
        "inputs": [
            {
                "source_id": SOURCE,
                "sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
                "relative_path": f"raw/{SOURCE}/x/creditcard.csv",
            }
        ],
    }
    (data_dir / "manifests").mkdir()
    (data_dir / "manifests" / f"{SNAPSHOT_ID}.json").write_text(json.dumps(manifest))


def test_copy_counts_mark_exact_copies_only() -> None:
    assert copy_counts(make_frame()).to_list() == [1, 2, 2, 1, 1]


def conflicting_frame() -> pl.DataFrame:
    """Rows 1 and 2 share Time and inputs but carry different labels."""
    return make_frame().with_columns(pl.Series("Class", [0, 1, 0, 0, 0]))


def test_copy_counts_ignore_the_label() -> None:
    assert copy_counts(conflicting_frame()).to_list() == [1, 2, 2, 1, 1]


def test_copy_counts_unchanged_when_labels_are_flipped() -> None:
    frame = make_frame()
    flipped = frame.with_columns((1 - pl.col("Class")).alias("Class"))
    assert copy_counts(flipped).equals(copy_counts(frame))


def test_copy_counts_split_rows_that_differ_only_in_time() -> None:
    frame = make_frame().with_columns(pl.Series("Time", [0.0, 1.0, 1.5, 1.5, 2.0]))
    assert copy_counts(frame).to_list() == [1, 1, 1, 1, 1]


def test_drop_policy_keeps_rows_whose_labels_differ() -> None:
    frame = conflicting_frame()
    result = deduplicate(frame, DuplicatePolicy.DROP)
    assert result.equals(frame)


def test_keep_policy_returns_frame_unchanged() -> None:
    frame = make_frame()
    assert deduplicate(frame, DuplicatePolicy.KEEP).equals(frame)


def test_drop_policy_keeps_first_copy_in_file_order() -> None:
    result = deduplicate(make_frame(), DuplicatePolicy.DROP)
    assert result.height == 4
    assert result["Time"].to_list() == [0.0, 1.0, 1.0, 2.0]
    assert result["Class"].to_list() == [0, 1, 0, 0]
    assert copy_counts(result).max() == 1


def test_zero_amounts_are_kept() -> None:
    result = deduplicate(make_frame(), DuplicatePolicy.DROP)
    assert (result["Amount"] == 0).sum() == 1


@pytest.mark.parametrize("policy", list(DuplicatePolicy))
def test_invalid_frame_is_rejected_before_dedup(policy: DuplicatePolicy) -> None:
    frame = make_frame().with_columns(pl.Series("V1", [0.1, None, 0.5, 0.0, 0.3]))
    with pytest.raises(DataValidationError, match="Null values"):
        deduplicate(frame, policy)


def test_labels_are_class_as_supplied() -> None:
    assert build_labels(make_frame()).to_list() == [0, 1, 1, 0, 0]


def test_labels_reject_values_outside_zero_and_one() -> None:
    frame = make_frame().with_columns(pl.Series("Class", [0, 1, 1, 0, 2]))
    with pytest.raises(DataValidationError, match="only 0 and 1"):
        build_labels(frame)


def test_training_data_excludes_time_and_label_from_inputs() -> None:
    data = to_training_data(make_frame())
    assert data.inputs.columns == list(INPUT_COLUMNS)
    assert "Time" not in data.inputs.columns
    assert "Class" not in data.inputs.columns
    assert data.times.to_list() == [0.0, 1.0, 1.0, 1.0, 2.0]
    assert data.copies.to_list() == [1, 2, 2, 1, 1]
    assert data.inputs.height == data.labels.len() == data.times.len()


@pytest.mark.parametrize(
    ("policy", "rows", "positives"),
    [(DuplicatePolicy.KEEP, 5, 2), (DuplicatePolicy.DROP, 4, 1)],
)
def test_build_and_load_round_trip(
    tmp_path: Path, policy: DuplicatePolicy, rows: int, positives: int
) -> None:
    write_snapshot(tmp_path, make_frame())
    entry = build_training_dataset(SNAPSHOT_ID, policy, "abc123", tmp_path)
    assert entry.dataset_id == dataset_id(SNAPSHOT_ID, policy)
    assert (entry.rows, entry.positives) == (rows, positives)
    assert entry.upstream[0].source_id == SOURCE
    loaded = load_training_dataset(SNAPSHOT_ID, policy, tmp_path)
    assert loaded.equals(deduplicate(make_frame(), policy))


def test_rebuild_replaces_lineage_entry(tmp_path: Path) -> None:
    write_snapshot(tmp_path, make_frame())
    build_training_dataset(SNAPSHOT_ID, DuplicatePolicy.KEEP, "a", tmp_path)
    build_training_dataset(SNAPSHOT_ID, DuplicatePolicy.KEEP, "b", tmp_path)
    build_training_dataset(SNAPSHOT_ID, DuplicatePolicy.DROP, "b", tmp_path)
    datasets = read_lineage(tmp_path).datasets
    assert [item.git_commit for item in datasets] == ["b", "b"]


def test_blank_git_commit_is_rejected(tmp_path: Path) -> None:
    write_snapshot(tmp_path, make_frame())
    with pytest.raises(ValueError, match="git_commit"):
        build_training_dataset(SNAPSHOT_ID, DuplicatePolicy.KEEP, " ", tmp_path)


def test_unbuilt_dataset_names_the_build_command(tmp_path: Path) -> None:
    command = r"python -m ml_project\.training_data"
    with pytest.raises(DataValidationError, match=command):
        load_training_dataset(SNAPSHOT_ID, DuplicatePolicy.KEEP, tmp_path)


def test_tampered_dataset_is_rejected(tmp_path: Path) -> None:
    write_snapshot(tmp_path, make_frame())
    entry = build_training_dataset(SNAPSHOT_ID, DuplicatePolicy.KEEP, "a", tmp_path)
    make_frame().head(3).write_parquet(tmp_path / entry.relative_path)
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        load_training_dataset(SNAPSHOT_ID, DuplicatePolicy.KEEP, tmp_path)


def test_invalid_lineage_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "lineage.json").write_text('{"datasets": [{}]}')
    with pytest.raises(DataValidationError, match="Invalid lineage"):
        read_lineage(tmp_path)


def test_command_line_rejects_unknown_policy() -> None:
    with pytest.raises(SystemExit):
        main(["--snapshot", SNAPSHOT_ID, "--policy", "group", "--git-commit", "a"])
