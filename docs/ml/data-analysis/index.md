# Exploratory data analysis — credit card transactions

## Dataset at a glance

<iframe src="data_analysis_transactions.html" width="100%" height="640"></iframe>

## Modelling implications

These are candidate choices for the later steps, not decisions. Row counts and
rates come from the analysis notebook `data_analysis.py`; the section named in
brackets holds the table behind each number.

### Target and class balance

`Class` has 492 frauds and 284,315 legitimate rows, so 0.173 % of rows are
positive and the skew of the label is 24.0 [Target distribution]. No label is
missing. Plain accuracy would reach 99.83 % by flagging nothing, so the
comparison metric has to be rank-based (average precision, as in the scope)
and every report needs the positive count beside it. The bar chart uses a log
axis because the fraud bar would otherwise be invisible.

![Class counts on a log axis](target_distribution.png)

### Time order, gaps and the split

`Time` is sorted ascending in file order, runs 0 to 172,792 s, and has no gap
longer than 32 s (none above 60 s) [Time column]. It is whole seconds only:
284,807 rows share 124,592 distinct values, about 2.3 rows per second. A
time-ordered split should therefore cut on a `Time` value, not on a row index,
or it will cut through a second. There is no entity key, so there is no
grouping column to split on.

Fraud is spread over the whole span but is not uniform. Day 1 holds 281 frauds
in 144,786 rows (0.194 %) and day 2 holds 211 in 140,021 (0.151 %) [Class
balance over elapsed time]. In 6-hour windows the fraud count runs from 27 to
91 and the rate from 0.075 % (window 5) to 0.595 % (window 4), because the
quiet night windows carry few transactions but many frauds. A day-based
temporal split would leave 211 positives for testing; any later or narrower
test period holds fewer, which makes average precision and especially the
euro cost noisy.

Signs that bear on temporal versus random splitting:

- **Shift between days.** The two-sample Kolmogorov-Smirnov statistic between
  day 1 and day 2 is 0.52 for `V3`, 0.42 for `V1` and 0.36 for `V28`
  [Principal-component structure and day-to-day shift]. A random split mixes
  the days and hides this shift; a temporal split exposes it.
- **Duplicates across the cut.** Identical rows share one `Time`, so a time
  cut keeps copies together, while a random split puts copies on both sides
  (see below).
- **Transform fitted on both days.** The largest absolute correlation between
  distinct `V` columns is 2.3e-14 over all rows but 0.24 within day 1 and 0.16
  within day 2, which is what a transform fitted on all rows produces. Every
  split, temporal or random, shares that fit, so some test information already
  sits in the inputs. It cannot be removed and belongs in the limitations.
- **Fraud arrives in bursts.** The hourly series peaks at 43 frauds in
  elapsed hour 11 and 36 in hour 26, against at most 23 in any other
  hour [Class balance over elapsed time]. A test window that contains a burst will
  score very differently from one that does not.

![Transactions and frauds per elapsed hour](fraud_by_hour.png)

### Hour of day

Volume repeats a daily rhythm: the quietest elapsed hours are hour 4 (1,082
transactions) and hour 28 (1,127), and busy hours carry 7,500 to 9,900. Folded
onto 24 hours, hour 2 has 57 frauds in 3,328 rows (1.71 %) and hour 4 has 23
in 2,209 (1.04 %), against an overall 0.173 % [Class balance over elapsed
time]. The slice is real in this file but rests on two observations per hour,
and the hour 2 count comes from bursts on both days (21 in hour 2 of day 1, 36
in hour 26). An hour-of-day or low-traffic-hours feature is a candidate; it is
not worth more than its two-day evidence, and `Time` has no clock origin, so
the folded hour is an elapsed-time hour, not a wall-clock hour.

### Amount and the cost model

`Amount` is right-skewed: mean 88.35, median 22.00, standard deviation 250.12,
maximum 25,691.16. Fraud amounts are smaller: median 9.25, 75th percentile
105.89, maximum 2,125.87, against a legitimate median of 22.00 and maximum of
25,691.16 [Amount distribution]. 221 of the 492 frauds (45 %) are under 5
euros, against 24 % of legitimate rows, and 27 frauds have `Amount` = 0.

![Amount on a log10(Amount + 1) axis by class, normalised within class](amount_by_class.png)

What this means for the cost the scope defines:

- **Low-value frauds cost little.** The sum of all fraud amounts is 60,127.97
  euros. Flagging every legitimate row would cost 1,421,575 euros at 5 euros
  each [Amount distribution], so the false-decline side is the large cost
  term unless the model ranks well.
- **Cost is concentrated.** The 10 largest frauds hold 23.7 % of fraud amount,
  the top 10 % (49 frauds) hold 61.4 % and the top 25 % hold 87.1 %. The single
  largest fraud is 3.5 % of the total, so the euro cost measured on a test
  period with roughly 200 frauds will vary a lot with which large frauds fall
  in it.
- **The threshold range is wide.** The rule `p > 5 / (Amount + 5)` gives
  0.35 at 9.29 euros (the fraud median), 0.045 at 105.89 and 0.0023 at 2,125.87.
  Frauds up to 1 euro (a quarter of them) need `p` above 0.83 to be declined,
  and zero-amount frauds can never be declined by the rule.
- **Large legitimate amounts.** The break-even amount at which a transaction
  with `p` equal to the base rate is declined is about 2,889 euros. 317
  legitimate rows are above it and no fraud is (largest fraud 2,125.87), so
  calibration of `p` at the high end decides how many large legitimate
  purchases are declined for a flat 5 euros.

### Duplicates

1,081 rows (0.38 %) repeat an earlier row exactly [Duplicate rows]. Among
frauds 19 of 492 repeat (3.9 %) against 1,062 of 284,315 legitimate rows
(0.37 %), about ten times the rate. Whether these are genuine repeated
authorizations or extraction artifacts is unknown. A random split would place
copies of a repeated fraud on both sides and inflate average precision; the
handling (keep, drop or group) is a step 3 decision and the leakage reviewer
should check it.

### Inputs, leakage and prediction-time availability

The leakage scan found no input with absolute Pearson correlation of 0.99 or
more with `Class`, and no missing value to correlate with the label [Leakage
candidates]. The strongest linear associations are modest: `V17` 0.33, `V14`
0.30, `V12` 0.26, `V10` 0.22 [Feature vs target]. The class-conditional boxes
below show shifted centres and heavy tails on both sides, so the signal is
spread over many components and no one column gives the label away.

![Twelve inputs with the strongest correlation with Class, by class](bivariate_grid.png)

| Input | At prediction time | Basis |
| --- | --- | --- |
| `Amount` | Assumed available | Scope assumption |
| `V1`..`V28` | Unknown whether production can reproduce the transform | Scope assumption; transform withheld |
| `Time` | Not reproducible as is: seconds since the first row of this file | Scope; usable for ordering and splitting only |
| `Class` | Target | Label source and delay unknown |

`Amount` correlates with several components (largest 0.53 with `V2`), so the
components carry some amount information; this is expected from a transform
of the original features and is not a leakage flag on its own.

## Open questions

- **Meaning of the duplicates and zeros.** Are the 1,081 repeated rows and the
  1,825 zero-amount rows (27 of them fraud) real events or artifacts? The
  answer changes dedup and the cost of `Amount` = 0.
- **Transform reproducibility.** Can production compute `V1`..`V28` for a new
  transaction? Without it the model cannot be scored at authorization, and the
  evidence above shows the transform was fitted on both days together.
- **Label provenance and delay.** How and when is `Class` assigned? If frauds
  are confirmed late, rows near the end of the file may be labelled legitimate
  too often.
- **Test window size.** Is a day-sized test period (211 positives) acceptable
  for the acceptance criterion, given the burst structure and the share of
  cost in a few frauds?
- **Wall-clock origin of `Time`.** Without it the hour-of-day slice is an
  elapsed-time slice only.
- **Whether the exploration report may be committed.** The glance report
  embeds one preview row of raw data; see `docs/ml/data-sources.md`.
