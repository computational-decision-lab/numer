# Data Governance

## Immutable inputs

Raw Numerai and SEC files stay in their original locations. Every snapshot records file size, SHA-256, schema, date range and source version. Derived Parquet files include a sidecar manifest with the transformation version and point-in-time rule.

## Keys and timestamps

Unity research uses `(numerai_ticker, date)`. SEC records preserve CIK, accession, source URI, document hash, acceptance/first-seen/conservative availability timestamps and mapping status. A filing is visible only when `available_at < prediction_date`; same-timestamp rows are excluded.

## Target maturity and holdouts

The 60-business-day target is filtered by actual non-null maturity. The previously examined windows are listed in [`experiments/consumed_periods.yaml`](../../experiments/consumed_periods.yaml). A new data-version label does not make an already inspected historical date independent.

## External access

SEC collection is serialized and rate-limited with a descriptive, monitored User-Agent. The project does not create temporary mailboxes or rotate IPs to evade service limits. Hosted Numerai inference must not depend on network access to SEC; external features belong to the separately validated hybrid path.
