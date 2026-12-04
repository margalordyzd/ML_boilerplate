# Data sources

Status: step 2 (data engineering). One source is registered. Every number in
this page comes from `data/sources.json`, the manifest `20261204T141009Z`, or
a named section of the exploratory analysis in
`data_analysis/data_analysis.py` (run once; results in
`docs/ml/data-analysis/index.md`). Anything not observed is `unknown` and is
listed under [Open questions](#open-questions).

| Source id | Origin | Snapshot | Rows × columns | Mode |
| --- | --- | --- | --- | --- |
| `creditcard-transactions` | Supplied file (third party, publisher unknown) | manifest `20261204T141009Z`, SHA-256 `76274b69…98551a89` | 284,807 × 31 | Batch |

## `creditcard-transactions`

### Provenance and access

| Item | Value |
| --- | --- |
| Origin | Third-party file placed in the workspace by the project owner as `data/creditcard.csv` (file time 2026-12-04T14:06:55Z). Card transactions by European cardholders, September 2013, over two days. |
| Publisher | `unknown` |
| Data owner | `unknown`. The project owner supplied the file and holds the goal and cost assumptions in [Scope](scope.md); who owns the data itself is not recorded. |
| Landing page, download URL, licence | `unknown` (`data/sources.json`) |
| Retrieval time | `unknown` (registered 2026-12-04T14:10:09Z) |
| Access method | Local file, read through `ml_project.data.load_transactions("20261204T141009Z")`. The loader resolves the manifest, verifies the SHA-256 of the stored bytes, parses the CSV and validates the schema. |
| Access controls | Operating-system file permissions on the workstation only. The stored snapshot is read-only (`-r--r--r--`). No credentials are involved. |
| Refresh cadence | None. The file is one fixed historical extract, not a feed. A corrected file would be a new snapshot, never an overwrite. |
| Version identifier | SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`; snapshot id `20261204T141009Z` (`data/manifests/20261204T141009Z.json`). |
| Stored at | `data/raw/creditcard-transactions/76274b69…98551a89/creditcard.csv` (150,828,752 bytes), identical to `data/creditcard.csv` (checked with `cmp`). |

### Format and storage

- **Format:** CSV, comma-separated, quoted header row, 31 columns, one row per
  transaction, text encoding.
- **Row or column:** row-oriented text, as supplied. The raw snapshot stays in
  this form so that its digest keeps identifying the original bytes.
- **Why:** an immutable original is the audit anchor. At 150 MB the CSV loads, digest check included,
  in under a second with Polars (0.19 s measured on the registering
  workstation), so no conversion is needed for exploration.
- **Derived data:** step 3 builds Parquet copies under `data/processed/`
  from `raw/` plus code, recorded in `data/processed/lineage.json`. See
  [Training data](training-data.md#dataset-versions).

### Processing mode and latency

- **This source:** batch only. It is a static file with no event stream.
- **Where the project needs more:** the scope assumes each transaction is
  scored at authorization and declined in real time. That is an online,
  per-transaction path, and no registered source feeds it. The latency budget
  per decision is not stated (open question 5). Training and evaluation can run
  in batch on this file.
- **Serving inputs:** the model can only use `Amount` and `V1`..`V28` at
  scoring time (scope). `Time` is relative to this file and has no production
  equivalent (see the schema notes).

### Schema

Types are the dtypes the loader enforces (`ml_project.data.RAW_SCHEMA`).
There is no entity key and no absolute timestamp.

| Column | Type | Unit and meaning | Observed range | Notes |
| --- | --- | --- | --- | --- |
| `Time` | Float64 | Seconds since the first transaction in the file | 0 to 172,792 | Whole seconds, sorted ascending in file order, 124,592 distinct values for 284,807 rows, largest step between rows 32 s, none above 60 s. Only time column. |
| `V1`..`V28` | Float64 | Unitless principal components of withheld original features | `V1` −56.41 to 2.45; `V28` −15.43 to 33.85 | Means about 0 (largest absolute mean 4.9e-15); standard deviations fall from 1.96 (`V1`) to 0.33 (`V28`). Meaning withheld for confidentiality. |
| `Amount` | Float64 | Transaction amount, euros (owner) | 0.00 to 25,691.16 | Mean 88.35, median 22.00, 99th percentile of legitimate rows 1,017.00; 1,825 rows equal 0. |
| `Class` | Int64 | Label: 1 = fraud, 0 = otherwise | 0 or 1 | 492 positives (0.172 %), 284,315 negatives. Label source and delay `unknown`. |

- **Keys:** none. A row is identified only by its position. No cardholder,
  card or merchant identifier exists, so grouped or per-card splits and
  per-card features are impossible.
- **Timestamps:** `Time` only. Day 1 is `Time` < 86,400 (144,786 rows, 281
  frauds); day 2 is the rest (140,021 rows, 211 frauds). There is no calendar
  date or clock time, so hour of day exists only as elapsed hours folded onto
  24.
- **Missing values:** none in any column (`data/sources.json` validation, and
  the table overview in the analysis).

### Known quality issues

| Issue | Evidence (analysis section) |
| --- | --- |
| Exact duplicate rows | 1,081 rows repeat an earlier row (0.38 %): 1,062 legitimate, 19 fraud (3.9 % of frauds). Identical rows share one `Time`. (Duplicate rows) |
| Zero amounts | 1,825 rows with `Amount` = 0, of which 27 are fraud. Under the decision rule from the scope these are never declined. (Amount distribution) |
| Principal components fitted on all rows | The largest absolute correlation between distinct `V` columns is 2.3e-14 over all rows but 0.24 within day 1 and 0.16 within day 2, so the transform was fitted on both days together. Any split inherits that. (Principal-component structure) |
| Distribution shift between days | Largest two-sample Kolmogorov-Smirnov statistics, day 1 vs day 2: `V3` 0.52, `V1` 0.42, `V28` 0.36. (Day-to-day shift) |
| Extreme imbalance | 492 positives in 284,807 rows. (Target distribution) |
| Two days only | Seasonality and long-term drift cannot be measured. |
| `Amount` correlates with some components | Largest absolute correlation with a component is 0.53 (`V2`), so `Amount` is not simply a separate dimension of the transform. |

### Personal and confidential data

- **Content:** card transactions by cardholders are financial personal data in
  origin. The file has no names, card numbers, merchant fields, dates or
  other direct identifiers, and 28 of the inputs are PCA components.
- **Anonymisation status:** `unknown`. Whether the file is anonymous under the
  GDPR depends on whether a cardholder could be singled out or linked back
  with other data. That is a legal assessment for the data owner, not a fact
  this project can establish.
- **Legal basis or consent:** `unknown`. The project has only the owner's
  statement that the data is theirs to use. No licence, contract or consent
  record is registered.
- **Retention:** `unknown`. Until the owner states a period, treat the local
  copy as short-lived working data and do not copy it to shared or cloud
  storage.
- **Keeping data out of Git:** `data/` is ignored by `data/.gitignore` (a
  single `*` rule), which covers the CSV, `sources.json`, manifests and any
  derived files. Test fixtures are synthetic and generated in `tmp_path`.
- **Keeping data out of logs:** the loader logs only the row count and the
  file name. It never logs row values, and validation errors name columns and
  counts, never values. Source documentation, notebooks and reports must stay
  aggregate.
- **Exploration artifacts:** the exploration report
  `docs/ml/data-analysis/data_analysis_transactions.html` embeds one preview row of the
  raw data plus aggregate statistics. It is not ignored by Git. Decide
  whether it may be committed before the first commit (open question 4).

## Open questions

1. **Publisher, owner and licence.** Who published the file, who owns it, and
   under what terms may it be used and shared? The analysis page cannot be
   published safely until this is known.
2. **GDPR basis.** Is the file anonymous, and what legal basis or consent
   covers training a model on it?
3. **Retention.** For how long may the local copy and any derived datasets be
   kept?
4. **Committing the exploration report.** It embeds one raw preview row.
   Commit it, or ignore `docs/ml/data-analysis/data_analysis_*.html` until question 1
   is answered?
5. **Latency budget.** What is the maximum scoring time per transaction at
   authorization, and does production score online only?
6. **Production feed.** Can production reproduce `V1`..`V28` from raw card
   data (the transform and its parameters are withheld)? Without that, a model
   trained on this file cannot be deployed as is.
7. **Label provenance.** How is `Class` assigned (chargeback, analyst review),
   and how long after a transaction is it known? This decides label delay and
   whether late frauds are mislabelled as legitimate.
8. **Meaning of the 1,081 repeated rows and 1,825 zero amounts.** Are they
   genuine repeated authorizations, test charges or extraction artifacts?
