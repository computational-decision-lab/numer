# Jupiter v7 SEC Fundamental and Event Replay

## Status

This is a local, point-in-time diagnostic. It did not upload a Signals
submission, change a Numerai account, or estimate live NMMC/NMR. The cohort was
already used for exploration, so these results are not a fresh confirmation
window and do not support a ranking or alpha claim.

## Data and provenance

- Cohort: 101 US Signals tickers and 98 CIKs, selected from the current live
  universe by `feature_market_cap_factor`. It is a current-survivor screening
  cohort, not a point-in-time universe sample.
- Feature table: 38,918 rows, 409 dates, 101 tickers, and 37,644 labeled rows
  for `target_jupiter_60`.
- SEC layer: 98 CompanyFacts snapshots and 2,777 unique 8-K Item 2.02
  accessions. The event documents and provenance sidecars are retained under
  `raw/sec-event-cohort/documents/`.
- Compact replay input:
  `raw/sec-event-cohort/sec-features-us101-validation-compact.parquet`
- Replay artifacts: `raw/sec-event-cohort/diagnostic-replay-us101-compact/`
- Raw-data manifest:
  `raw/sec-event-cohort.manifest.json`

The feature table records CIK, accession, conservative availability time,
source URI, document hash, CompanyFacts snapshot hash, and peer-rank lineage.
The strict rule is `available_at < prediction_date`; same-timestamp values are
excluded.

## PIT audit

All 33 populated SEC feature families passed the replay audit. This includes
current values, YoY/QoQ numerator and denominator observations, peer-rank
constituents, and 8-K event features. Missing source times, non-strict source
times, and missing lineage were all zero. The audit is recorded in
`diagnostic-replay-us101-compact/audit.json`.

The SEC User-Agent was configured for a single rate-limited collector process.
No temporary-mailbox or IP rotation was used to evade SEC limits.

## Fixed replay

The split is calendar-fixed: 2019-2022 development and 2023-2026 holdout. The
holdout contains 187 scored dates and requires at least 10 assets per date.
Values below are per-date means. BMC is the offline
`correlation_contribution` proxy against `lgbm_jupiter_60`, not live NMMC.
Intervals are a 2,000-iteration circular moving-block bootstrap with four-era
blocks. They omit asset-sampling and model-selection uncertainty.

| Signal | Holdout Numerai CORR | CORR 95% interval | Holdout BMC proxy | BMC 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Public LGBM benchmark | 0.0318 | [0.0010, 0.0636] | n/a | n/a |
| SEC revenue YoY | 0.0530 | [0.0240, 0.0807] | 0.0506 | [0.0180, 0.0822] |
| SEC gross-profit YoY | 0.0483 | [0.0119, 0.0856] | 0.0618 | [0.0225, 0.1022] |
| SEC growth composite | 0.0209 | [-0.0055, 0.0461] | 0.0280 | [-0.0011, 0.0561] |
| SEC event guidance | 0.0214 | [-0.0111, 0.0511] | 0.0163 | [-0.0164, 0.0470] |
| SEC event sentiment | -0.0189 | [-0.0464, 0.0085] | -0.0261 | [-0.0581, 0.0055] |
| SEC peer-relative composite | -0.0876 | [-0.1252, -0.0484] | -0.0836 | [-0.1256, -0.0399] |

Revenue and gross-profit trajectories are useful candidates for a pre-registered
next experiment. Event guidance is inconclusive, event sentiment is weakly
negative, and the peer-relative composite is rejected for this implementation.
These are screening results only; the selected candidate features were not
frozen before this cohort was inspected.

The benchmark and example-prediction files have identical selected prediction
values, so they are one baseline rather than two independent comparisons.

## Churn screen

The replay also writes `churn.csv` and `churn_eras.csv`. These values are raw
rank churn proxies (`1 - Spearman` on adjacent dates and common assets); they
are not Numerai's post-neutralization Neutral Churn. Holdout means were 0.0509
for the anonymous benchmark, 0.0271 for the growth composite, 0.0165 for
revenue YoY, 0.0134 for gross-profit YoY, 0.0189 for event guidance, and 0.0193
for the peer composite. The lower churn of the peer composite does not rescue
its strongly negative BMC. Use these numbers to identify unstable candidates,
then recompute churn after the exact submission neutralization and normalization
pipeline.

## Deployment gate

Do not upload this signal or claim a top-percentile ranking from this replay.
Before deployment, require a new untouched validation window, a pre-registered
blend with the anonymous baseline, a neutral-churn calculation on the exact
submitted signal, and an independent incremental-contribution test. Keep the
SEC line separate from Jupiter Classic until those checks pass.
