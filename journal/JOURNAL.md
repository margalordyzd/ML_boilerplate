# Journal

## Data understanding

| Status | Summary | Report |
| --- | --- | --- |
| done | 284,807 transactions × 31 columns, no missing values, one source (`creditcard-transactions`, snapshot `20261204T141009Z`). Target `Class`: 492 frauds (0.173 %), skew 24.0. `Time` is sorted, whole seconds, no gap over 32 s, no entity key. Findings that shape modelling: 1,081 exact duplicate rows (fraud repeats at about ten times the legitimate rate); `V1`..`V28` were fitted on both days together (cross-correlation 2.3e-14 overall, 0.24 and 0.16 within a day); day 1 and day 2 differ (largest KS 0.52, `V3`); fraud amounts are small (median 9.25, 45 % under 5 euros) but cost is concentrated (top 10 % of frauds hold 61 % of fraud amount). | [docs/ml/data-analysis/index.md](../docs/ml/data-analysis/index.md) |

## Modeling decisions

| Variable | Value |
|---|---|
| Status | locked |
| Revised on | n/a |
| Prediction goal | probabilities |
| Deployment | time |
| Horizon | 0 second |
| Gap | 0 second |
| Generalize to | n/a |
| Known at predict | Amount, V1..V28 |
| Time role | sort_key |
| Metric role | imposed |
| Metric | average precision |
| Baseline | logistic |
| Baseline note | logistic regression on Amount and V1..V28 |
| Folds | 3 |

## History

| Stem | Intent | Status | Headline result | Report | Design note |
| --- | --- | --- | --- | --- | --- |
| 01_logistic_baseline | Locked baseline: logistic regression on `log1p(Amount)` and `V1`..`V28` | running | mean AP 0.586 (0.359 / 0.705 / 0.695) | mlflow · tracking: sqlite:///mlflow.db · experiment: 1 · run: 452e4e1d7b0f4f8a88c8d22a9d9c199d | [01_logistic_baseline](01_logistic_baseline.md) |
| 02_logistic_tuned_c | L2 strength C tuned per fold (4 points) | planned | n/a | n/a | [02_logistic_tuned_c](02_logistic_tuned_c.md) |
| 03_hist_gradient_boosting | Histogram gradient boosting, tuned per fold (4 points) | planned | n/a | n/a | [03_hist_gradient_boosting](03_hist_gradient_boosting.md) |
| 04_random_forest | Random forest, tuned per fold (8 points) | planned | n/a | n/a | [04_random_forest](04_random_forest.md) |
| 05_adaboost | AdaBoost on depth-2 trees, tuned per fold (4 points) | planned | n/a | n/a | [05_adaboost](05_adaboost.md) |
| 06_xgboost | XGBoost, 300 trees, tuned per fold (4 points) | planned | n/a | n/a | [06_xgboost](06_xgboost.md) |
| 07_platt_calibrated_winner | Platt calibration of the selected model (not an AP comparison) | planned | n/a | n/a | [07_platt_calibrated_winner](07_platt_calibrated_winner.md) |
