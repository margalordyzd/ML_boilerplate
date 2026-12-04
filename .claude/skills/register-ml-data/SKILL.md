---
name: register-ml-data
description: "Use when adding, refreshing, or tracing project data files: where raw and derived data go under data/, how to keep each raw input as an immutable SHA-256 snapshot, how to write the source register, snapshot manifests, and derived-dataset lineage, and how to trace a reported value back to its source rows."
argument-hint: "<source id, data file, or derived dataset>"
---

# Register ML data

This skill covers only where data files go and how their provenance is
recorded. Source documentation belongs in `docs/ml/data-sources.md`
(`ml-data-engineer`), exploration in `explore-ml-data`, splits and dataset
versions in `docs/ml/training-data.md`, and run tracking in the
`ExperimentTracker`.

Everything under `data/` is local and ignored by Git. Never commit payloads or
registry files, and never add Git exceptions for them. Record how to obtain
each source in `docs/ml/data-sources.md` so another clone can rebuild `data/`.
In an existing project with its own data layout, keep that layout and apply
the rules below to it.

## Layout

```text
data/
  sources.json                                 # source register
  raw/<source_id>/<sha256>/<original-filename> # immutable snapshots
  manifests/<snapshot_id>.json                 # inputs used by one build
  interim/                                     # rebuildable intermediates
  processed/<dataset>/                         # derived datasets
  processed/lineage.json                       # derived-dataset lineage
```

- `source_id` is a stable lowercase slug for one logical source, such as
  `crm-customers` or `eurostat-gdp`. `sha256` is the digest of the exact
  stored bytes.
- Editable assumptions, mappings, and thresholds live in versioned code or
  configuration under `src/<pkg>/`, never inside `data/`.
- Derived files are always rebuildable from `raw/` plus code. Delete and
  rebuild them instead of editing them by hand.

## Add or refresh a raw source

1. Validate the incoming file (format, schema, non-empty) before storing it.
2. Compute its SHA-256 digest. If `raw/<source_id>/<sha256>/` already exists,
   reuse it. Otherwise, copy the file there unchanged and make it read-only.
   Never overwrite or edit a file under `raw/`, including when a provider
   publishes a correction at the same URL. A correction is a new snapshot.
3. Add or update the source entry in `data/sources.json`: `source_id`,
   publisher, title, type (original file, web capture, query extract, or
   citation without a stored file), landing page, download URL or
   supplied-file reference, retrieval time in UTC, relative path, size, digest,
   coverage, and known limitations. Write `unknown` for any field you could
   not observe. Do not record credentials, tokens in URLs, or personal data.
4. Write a new `manifests/<snapshot_id>.json` listing every `source_id` and
   digest that a build uses. Use a UTC timestamp or the manifest digest as
   `snapshot_id`. Keep old manifests, and switch the active snapshot only
   after the new files pass validation.

## Build derived datasets

- A build reads one manifest, verifies each listed digest against the bytes in
  `raw/`, and fails with the command that produces any missing input.
- For each output, add an entry to `processed/lineage.json`: relative path and
  digest, `snapshot_id`, upstream dataset digests, transformation entry point
  and Git commit, configuration digest, grain and units, and the material
  filters, joins, mappings, formulas, and missing-value rules.
- Check grain and duplicates before joins, coverage before comparing periods,
  and units and denominators before computing rates. Record coverage gaps and
  proxies in the lineage entry.
- Log `snapshot_id` and the output digests through the `ExperimentTracker`
  (`log_params` or `set_tags`) so that every run names its exact inputs.

## Trace a value

- Give each reported value a stable key built from its dimensions (for example
  period, segment, and metric), and keep the `snapshot_id` with it.
- Keep enough source coordinates to recompute a value: row key or physical
  row number, worksheet and cell, PDF page and table, or the query over a
  pinned extract. For OCR or manual transcription, keep the original value
  and the source location of every correction.
- To verify a change, recompute one representative value from the pinned raw
  rows and show its inputs (numerator, denominator, or weights where
  relevant).

## Retention

Apply the retention, legal basis, and GDPR notes in `docs/ml/data-sources.md`
before storing a source. Treat supplied data as local unless sharing is
authorized, and keep test fixtures synthetic.

Adapted from the data registration and lineage guidance in
[cast42/ds-skill](https://github.com/cast42/ds-skill) (commit `9820c07`).
