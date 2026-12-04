"""Exploratory data analysis of the registered card transactions."""

# %% [markdown]
# # Exploratory data analysis: credit card transactions
#
# Overview of the 284,807 card transactions (two days, September 2013) before
# choosing a splitter and a learner. The target is `Class` (1 = fraud).
# TableReport owns dtypes, missingness, univariate distributions, cardinality
# and top pairwise associations, so those are not re-plotted here.

# %%
import numpy as np
import polars as pl
import seaborn as sns
import skrub
from scipy import stats

from ml_project import PROJECT_ROOT
from ml_project.data import PCA_COLUMNS, load_transactions

OUT = PROJECT_ROOT / "docs" / "ml" / "data-analysis"
OUT.mkdir(parents=True, exist_ok=True)

SNAPSHOT_ID = "20261204T141009Z"
TARGET = "Class"
DAY_SECONDS = 86_400
HOUR_SECONDS = 3_600

RAW = load_transactions(SNAPSHOT_ID)
FRAME = RAW.to_pandas()
RAW

# %% [markdown]
# ## Table overview
#
# Column types, missingness, cardinality and pairwise associations. The report
# keeps a one-row preview so that little raw data is embedded in the page.

# %%
report = skrub.TableReport(RAW, title="transactions", verbose=0, n_rows=1)
report.write_html(OUT / "data_analysis_transactions.html")
report

# %% [markdown]
# ## Duplicate rows
#
# Exact duplicates inflate counts and can leak across a random split.
# Cleaning belongs in the pipeline, not by dropping rows here.

# %%
n_dup = int(FRAME.duplicated().sum())
duplicate_summary = pl.DataFrame(
    {
        "n_rows": [RAW.height],
        "n_duplicate_rows": [n_dup],
        "duplicate_rate": [n_dup / RAW.height],
    }
)
duplicate_summary

# %% [markdown]
# Repeated rows by class: a row counts as repeated when an identical earlier
# row exists. Identical rows share the same `Time`, so they fall in one second.

# %%
repeat_mask = FRAME.duplicated()
duplicates_by_class = (
    FRAME.assign(is_repeated=repeat_mask)
    .groupby(TARGET)["is_repeated"]
    .agg(n_rows="size", n_repeated_rows="sum")
    .reset_index()
)
duplicates_by_class["repeated_rate"] = (
    duplicates_by_class["n_repeated_rows"] / duplicates_by_class["n_rows"]
)
duplicates_by_class

# %% [markdown]
# ## Target distribution
#
# Class counts and rates.

# %%
target_summary = (
    RAW.group_by(TARGET)
    .agg(count=pl.len())
    .with_columns(rate=pl.col("count") / RAW.height)
    .sort(TARGET)
)
target_summary

# %%
g = sns.catplot(data=target_summary.to_pandas(), x=TARGET, y="count", kind="bar")
g.set(yscale="log")
g.savefig(OUT / "target_distribution.png", bbox_inches="tight")
g

# %% [markdown]
# ## Time column
#
# `Time` is the number of seconds since the first transaction in the file.
# There is no absolute timestamp, so the checks use elapsed time.

# %%
time_values = RAW["Time"]
steps = time_values.diff().drop_nulls()
time_summary = pl.DataFrame(
    {
        "min_seconds": [time_values.min()],
        "max_seconds": [time_values.max()],
        "sorted_ascending": [time_values.is_sorted()],
        "whole_seconds": [bool((time_values == time_values.round(0)).all())],
        "n_rows": [RAW.height],
        "n_distinct_seconds": [time_values.n_unique()],
        "max_gap_seconds": [steps.max()],
        "n_gaps_over_60_seconds": [int((steps > 60).sum())],
    }
)
time_summary

# %% [markdown]
# ## Class balance over elapsed time
#
# Transactions and frauds per elapsed hour (hours 0-23 are day 1, 24-47 are
# day 2).

# %%
by_hour = (
    RAW.with_columns(hour=(pl.col("Time") // HOUR_SECONDS).cast(pl.Int32))
    .group_by("hour")
    .agg(
        n_transactions=pl.len(),
        n_fraud=pl.col(TARGET).sum(),
        fraud_rate=pl.col(TARGET).mean(),
        fraud_amount=pl.col("Amount").filter(pl.col(TARGET) == 1).sum(),
    )
    .sort("hour")
)
by_hour

# %%
hour_long = by_hour.select("hour", "n_transactions", "n_fraud").unpivot(
    index="hour", variable_name="measure", value_name="count"
)
g = sns.relplot(
    data=hour_long.to_pandas(),
    x="hour",
    y="count",
    row="measure",
    kind="line",
    height=2.2,
    aspect=3.5,
    facet_kws={"sharey": False},
)
g.savefig(OUT / "fraud_by_hour.png", bbox_inches="tight")
g

# %% [markdown]
# The same counts by 6-hour window and by day. Window 0-3 is day 1, 4-7 is
# day 2.

# %%
by_window = (
    RAW.with_columns(window=(pl.col("Time") // (6 * HOUR_SECONDS)).cast(pl.Int32))
    .group_by("window")
    .agg(
        n_transactions=pl.len(),
        n_fraud=pl.col(TARGET).sum(),
        fraud_rate=pl.col(TARGET).mean(),
    )
    .sort("window")
)
by_window

# %%
by_day = (
    RAW.with_columns(day=(pl.col("Time") // DAY_SECONDS + 1).cast(pl.Int32))
    .group_by("day")
    .agg(
        n_transactions=pl.len(),
        n_fraud=pl.col(TARGET).sum(),
        fraud_rate=pl.col(TARGET).mean(),
    )
    .sort("day")
)
by_day

# %% [markdown]
# Hour of the elapsed-time clock folded onto 24 hours: it shows the daily
# rhythm of volume and fraud rate across both days.

# %%
by_hour_of_day = (
    by_hour.with_columns(hour_of_day=pl.col("hour") % 24)
    .group_by("hour_of_day")
    .agg(
        n_transactions=pl.col("n_transactions").sum(),
        n_fraud=pl.col("n_fraud").sum(),
    )
    .with_columns(fraud_rate=pl.col("n_fraud") / pl.col("n_transactions"))
    .sort("hour_of_day")
)
by_hour_of_day

# %% [markdown]
# ## Amount distribution
#
# `Amount` is in euros. The cost model uses it as the cost of a missed fraud
# and uses 5 euros as the cost of a false decline.

# %%
amount = pl.col("Amount")
amount_by_class = (
    RAW.group_by(TARGET)
    .agg(
        n_rows=pl.len(),
        n_zero=(amount == 0).sum(),
        n_under_5=(amount < 5).sum(),
        p25=amount.quantile(0.25),
        median=amount.median(),
        p75=amount.quantile(0.75),
        p95=amount.quantile(0.95),
        p99=amount.quantile(0.99),
        max=amount.max(),
        total=amount.sum(),
    )
    .sort(TARGET)
)
amount_by_class

# %%
fraud_amounts = RAW.filter(pl.col(TARGET) == 1)["Amount"].sort(descending=True)
n_fraud_rows = fraud_amounts.len()
fraud_concentration = pl.DataFrame(
    {
        "top_share_of_frauds": ["top 10 frauds", "top 10 %", "top 25 %"],
        "n_frauds": [10, round(0.10 * n_fraud_rows), round(0.25 * n_fraud_rows)],
    }
).with_columns(
    share_of_fraud_amount=pl.col("n_frauds").map_elements(
        lambda k: float(fraud_amounts[:k].sum() / fraud_amounts.sum()),
        return_dtype=pl.Float64,
    )
)
fraud_concentration

# %%
decision_threshold = (
    pl.DataFrame({"fraud_amount_quantile": [0.10, 0.25, 0.50, 0.75, 0.90, 1.00]})
    .with_columns(
        amount=pl.col("fraud_amount_quantile").map_elements(
            lambda q: float(fraud_amounts.quantile(q)), return_dtype=pl.Float64
        )
    )
    .with_columns(threshold_p=5 / (pl.col("amount") + 5))
)
decision_threshold

# %% [markdown]
# A transaction whose predicted probability equals the overall fraud rate is
# declined once its amount exceeds the break-even amount below. The table
# counts rows at or above 1,000 euros and above that break-even amount.

# %%
BREAK_EVEN_AMOUNT = 5 / float(RAW[TARGET].mean()) - 5
high_amount = (
    RAW.group_by(TARGET)
    .agg(
        n_at_least_1000=(amount >= 1000).sum(),
        n_above_break_even=(amount > BREAK_EVEN_AMOUNT).sum(),
    )
    .with_columns(break_even_amount=pl.lit(BREAK_EVEN_AMOUNT))
    .sort(TARGET)
)
high_amount

# %%
amount_plot = FRAME.assign(
    log10_amount_plus_1=np.log10(FRAME["Amount"] + 1),
    fraud=FRAME[TARGET].map({0: "legitimate", 1: "fraud"}),
)
g = sns.displot(
    data=amount_plot,
    x="log10_amount_plus_1",
    hue="fraud",
    stat="density",
    common_norm=False,
    element="step",
    bins=50,
)
g.savefig(OUT / "amount_by_class.png", bbox_inches="tight")
g

# %% [markdown]
# ## Principal-component structure and day-to-day shift
#
# Principal components fitted on a table are uncorrelated on that same table.
# If `V1`..`V28` are uncorrelated over all rows but not within each day, the
# transform was fitted on both days together.

# %%
DAY_1 = RAW.filter(pl.col("Time") < DAY_SECONDS)
DAY_2 = RAW.filter(pl.col("Time") >= DAY_SECONDS)


def max_offdiagonal_corr(frame: pl.DataFrame) -> float:
    """Return the largest absolute correlation between distinct V columns."""
    corr = np.corrcoef(frame.select(PCA_COLUMNS).to_numpy(), rowvar=False)
    np.fill_diagonal(corr, 0.0)
    return float(np.abs(corr).max())


pca_structure = pl.DataFrame(
    {
        "rows": ["all rows", "day 1 only", "day 2 only"],
        "max_abs_corr_between_V": [
            max_offdiagonal_corr(frame) for frame in (RAW, DAY_1, DAY_2)
        ],
    }
)
pca_structure

# %%
amount_vs_v = pl.DataFrame(
    {
        "column": list(PCA_COLUMNS),
        "abs_corr_with_amount": [
            abs(float(np.corrcoef(RAW[name], RAW["Amount"])[0, 1]))
            for name in PCA_COLUMNS
        ],
    }
).sort("abs_corr_with_amount", descending=True)
amount_vs_v.head(5)

# %% [markdown]
# Distribution shift between day 1 and day 2, as the two-sample
# Kolmogorov-Smirnov statistic per input column (largest first).

# %%
day_shift = (
    pl.DataFrame(
        {
            "column": [*PCA_COLUMNS, "Amount"],
            "ks_statistic": [
                float(stats.ks_2samp(DAY_1[name], DAY_2[name]).statistic)
                for name in (*PCA_COLUMNS, "Amount")
            ],
        }
    )
    .sort("ks_statistic", descending=True)
    .head(8)
)
day_shift

# %% [markdown]
# ## Feature vs target
#
# The 12 inputs with the largest absolute correlation with `Class`, not every
# pairwise plot.

# %%
BIVARIATE_CAP = 12
corr_with_target = (
    FRAME.drop(columns=[TARGET])
    .corrwith(FRAME[TARGET])
    .abs()
    .sort_values(ascending=False)
)
bivariate_cols = list(corr_with_target.index[:BIVARIATE_CAP])
bivariate_summary = pl.DataFrame(
    {
        "bivariate_column": bivariate_cols,
        "abs_pearson_with_class": corr_with_target.iloc[:BIVARIATE_CAP].to_list(),
    }
)
bivariate_summary

# %%
long = FRAME.melt(
    id_vars=[TARGET],
    value_vars=bivariate_cols,
    var_name="feature",
    value_name="value",
)
g = sns.catplot(
    data=long,
    x=TARGET,
    y="value",
    col="feature",
    col_wrap=4,
    kind="box",
    sharey=False,
    fliersize=1,
)
g.savefig(OUT / "bivariate_grid.png", bbox_inches="tight")
g

# %% [markdown]
# ## Leakage candidates
#
# Flags only, not a train/test split. An input that tracks the label almost
# perfectly, or whose missingness depends on the label, may not exist when a
# transaction is scored.

# %%
y = FRAME[TARGET]
leakage_flags: list[str] = []
corr = FRAME.drop(columns=[TARGET]).corrwith(y).abs().sort_values(ascending=False)
for col, value in corr.items():
    if value >= 0.99:
        leakage_flags.append(f"{col} abs(Pearson) vs {TARGET} = {value:.3f}")
for col in FRAME.columns:
    if col == TARGET:
        continue
    rates = FRAME.groupby(y, dropna=False)[col].apply(lambda s: s.isna().mean())
    if rates.max() - rates.min() >= 0.5:
        leakage_flags.append(f"{col} null rate differs by class: {rates.to_dict()}")
leakage_summary = pl.DataFrame({"flag": leakage_flags or ["none"]})
leakage_summary
