# Journal

## Data understanding

| Status | Summary | Report |
| --- | --- | --- |
| done | 284,807 transactions × 31 columns, no missing values, one source (`creditcard-transactions`, snapshot `20261204T141009Z`). Target `Class`: 492 frauds (0.173 %), skew 24.0. `Time` is sorted, whole seconds, no gap over 32 s, no entity key. Findings that shape modelling: 1,081 exact duplicate rows (fraud repeats at about ten times the legitimate rate); `V1`..`V28` were fitted on both days together (cross-correlation 2.3e-14 overall, 0.24 and 0.16 within a day); day 1 and day 2 differ (largest KS 0.52, `V3`); fraud amounts are small (median 9.25, 45 % under 5 euros) but cost is concentrated (top 10 % of frauds hold 61 % of fraud amount). | [docs/ml/data-analysis/index.md](../docs/ml/data-analysis/index.md) |
