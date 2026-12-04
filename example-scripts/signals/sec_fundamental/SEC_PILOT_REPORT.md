# Jupiter v7 SEC Fundamental Pilot

## Status

The five issuer pilot completed a local, reproducible point-in-time replay. It
did not produce or upload a Numerai Signals submission. The result is a data
engineering and feature screening diagnostic, not evidence of tournament alpha.

## Inputs and provenance

- SEC collection: 695 primary filing documents for AAPL, AMZN, JPM, MSFT, and NVDA.
- Signals validation slice: 2,045 rows, 409 dates from 2019-01-04 through 2026-10-30.
- Labeled rows: 1,980. The reviewed mapping covers five tickers.
- Current Signals live universe: 7,129 tickers on 2026-11-02; the pilot covers only five.
- Feature artifact: `raw/sec-pilot-expanded/sec-features-five-validation-v3.parquet`.
- Feature manifest: `raw/sec-pilot-expanded/sec-features-five-validation-v3.manifest.json`.
- Replay artifact: `raw/sec-pilot-expanded/diagnostic-replay-v3/`.

The feature manifest reports `network_access: false` and the strict rule
`available_at < prediction_date`. The replay audit checks each populated value,
YoY/QoQ numerator and denominator, peer-rank constituent, and event feature. All
33 audited numeric features have zero missing source timestamps, zero source
timestamps at or after the prediction date, and zero missing lineage records.

CompanyFacts snapshot URI/hash and filing-document URI/hash are stored in
separate fields. YoY/QoQ fields retain the prior fact's accession, availability
time, and source identifiers. Annual observations do not receive a synthetic
QoQ value.

## Fixed replay

The replay uses the official Numerai scoring functions and a fixed chronological
split: 2019-2022 development, 2023-2026 holdout. It requires at least three
assets per date and uses point estimates only. The holdout contains 185 scored
dates after the joins.

| Signal | Holdout Numerai CORR | Holdout BMC proxy |
| --- | ---: | ---: |
| Public LGBM benchmark | 0.0953 | n/a |
| SEC event sentiment | 0.1701 | 0.0992 |
| SEC revenue YoY | 0.0514 | 0.0894 |
| SEC fundamental growth composite | 0.0079 | 0.0635 |
| SEC peer-relative composite | -0.1928 | -0.1461 |

These values are descriptive only. The cross-section has five issuers, feature
selection was not held out, and the replay does not estimate uncertainty. The
event-sentiment result therefore does not justify a submission or an alpha claim.

## Next gate

Expand the independently reviewed historical ticker-to-CIK mapping and collect a
representative universe before model fitting. Re-run the same PIT audit and
chronological holdout on that larger universe, then compare against the public
benchmark with a pre-registered feature list. Keep the SEC model separate from
Jupiter Classic until a fresh, unused validation window supports a stable
incremental contribution.
