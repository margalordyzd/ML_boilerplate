# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "deepchecks==0.19.1",
#     "numpy<2",
#     "pandas<2.2",
#     "scikit-learn<1.6",
#     "setuptools<81",
#     "pyarrow<18",
# ]
# ///
"""Run Deepchecks train-test validation plus group-overlap checks on real splits.

Run in an isolated environment so the project's dependencies are untouched:

    uv run --no-project --python 3.12 \
        .claude/skills/leakage-checklist/scripts/train_test_checks.py \
        --train train.parquet --test test.parquet --label target \
        [--date-col ts] [--index-col id] [--group-col user_id ...] \
        [--cat-features a,b] [--out-dir reports/reviews/<stem>]

Exit code 1 when any CRITICAL or HIGH finding is reported, 2 on usage errors.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

LEAKAGE_CHECKS = {
    "Train Test Samples Mix": "CRITICAL",
    "Index Train Test Leakage": "CRITICAL",
    "Date Train Test Leakage Overlap": "CRITICAL",
    "Date Train Test Leakage Duplicates": "CRITICAL",
    "Feature Label Correlation Change": "HIGH",
    "New Label Train Test": "MEDIUM",
    "New Category Train Test": "MEDIUM",
}
PPS_LEAKAGE_THRESHOLD = 0.9


def read_frame(path: Path) -> pd.DataFrame:
    """Read a CSV or Parquet split."""
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise SystemExit(f"Unsupported file type: {path} (use .csv or .parquet)")


def group_overlap(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str]
) -> list[dict[str, object]]:
    """Report entities (e.g. users, patients) present in both splits."""
    findings = []
    for column in columns:
        if column not in train or column not in test:
            findings.append(
                {
                    "check": f"Group overlap: {column}",
                    "severity": "HIGH",
                    "passed": False,
                    "detail": f"Column '{column}' is missing from a split.",
                }
            )
            continue
        test_groups = set(test[column].dropna().unique())
        shared = set(train[column].dropna().unique()) & test_groups
        ratio = len(shared) / len(test_groups) if test_groups else 0.0
        findings.append(
            {
                "check": f"Group overlap: {column}",
                "severity": "CRITICAL",
                "passed": not shared,
                "detail": (
                    f"{len(shared)} of {len(test_groups)} test groups "
                    f"({ratio:.1%}) also appear in train"
                    + (f"; examples: {sorted(map(str, shared))[:5]}" if shared else "")
                ),
            }
        )
    return findings


def deepchecks_findings(
    train: pd.DataFrame, test: pd.DataFrame, args: argparse.Namespace, out_dir: Path
) -> list[dict[str, object]]:
    """Run the Deepchecks suite and the train-set feature/label PPS check."""
    from deepchecks.tabular import Dataset
    from deepchecks.tabular.checks import FeatureLabelCorrelation
    from deepchecks.tabular.suites import train_test_validation

    drop = [c for c in args.group_col if c not in {args.index_col, args.date_col}]
    kwargs: dict[str, object] = {"label": args.label}
    if args.cat_features is not None:
        kwargs["cat_features"] = args.cat_features
    if args.date_col:
        kwargs["datetime_name"] = args.date_col
    if args.index_col:
        kwargs["index_name"] = args.index_col
    train_ds = Dataset(train.drop(columns=drop), **kwargs)
    test_ds = Dataset(test.drop(columns=drop), **kwargs)

    suite_result = train_test_validation().run(train_ds, test_ds)
    try:
        suite_result.save_as_html(
            str(out_dir / "train_test_validation.html"), as_widget=False
        )
    except Exception as exc:  # noqa: BLE001 - the report is optional
        print(f"Could not write the HTML report: {exc}", file=sys.stderr)

    findings = []
    for result in suite_result.results:
        header = getattr(result, "header", None) or type(result).__name__
        name = getattr(getattr(result, "check", None), "name", lambda: header)()
        if not hasattr(result, "conditions_results"):
            findings.append(
                {
                    "check": name,
                    "severity": "MEDIUM",
                    "passed": None,
                    "detail": f"Check could not run: {getattr(result, 'exception', '')}",
                }
            )
            continue
        failed = [c for c in result.conditions_results if not c.is_pass()]
        findings.append(
            {
                "check": name,
                "severity": LEAKAGE_CHECKS.get(name, "MEDIUM"),
                "passed": not failed,
                "detail": "; ".join(f"{c.name}: {c.details}" for c in failed)
                or "All conditions passed",
            }
        )

    pps = FeatureLabelCorrelation().run(train_ds).value
    suspicious = {k: round(float(v), 3) for k, v in pps.items()}
    suspicious = {k: v for k, v in suspicious.items() if v >= PPS_LEAKAGE_THRESHOLD}
    findings.append(
        {
            "check": "Feature Label Correlation (train PPS)",
            "severity": "HIGH",
            "passed": not suspicious,
            "detail": (
                f"Features predicting the label with PPS >= {PPS_LEAKAGE_THRESHOLD}: "
                f"{suspicious}; confirm each is available at prediction time"
                if suspicious
                else "No feature has a suspiciously high PPS with the label"
            ),
        }
    )
    return findings


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--date-col")
    parser.add_argument("--index-col")
    parser.add_argument("--group-col", action="append", default=[])
    parser.add_argument(
        "--cat-features",
        type=lambda s: [c for c in s.split(",") if c],
        help="Comma-separated categorical columns (default: inferred)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/reviews"))
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Run all checks, write findings, and return the exit code."""
    warnings.filterwarnings("ignore")
    args = parse_args(argv)
    train, test = read_frame(args.train), read_frame(args.test)
    for name, frame in (("train", train), ("test", test)):
        if args.label not in frame:
            print(f"Label '{args.label}' missing from {name} split", file=sys.stderr)
            return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)

    findings = group_overlap(train, test, args.group_col)
    findings += deepchecks_findings(train, test, args, args.out_dir)
    (args.out_dir / "findings.json").write_text(json.dumps(findings, indent=2))

    order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2}
    blocking = False
    for f in sorted(findings, key=lambda f: order[str(f["severity"])]):
        status = {True: "PASS", False: "FAIL", None: "ERROR"}[f["passed"]]
        print(f"[{status}] {f['severity']:<8} {f['check']}: {f['detail']}")
        blocking |= f["passed"] is False and f["severity"] in {"CRITICAL", "HIGH"}
    print(f"\nWrote {args.out_dir / 'findings.json'} and train_test_validation.html")
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
