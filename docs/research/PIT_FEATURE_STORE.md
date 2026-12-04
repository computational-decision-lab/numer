# Point-in-Time Feature Store

`competition/pit_feature_store.py` is the shared storage boundary for features
that may be used by Unity, SEC or future verified external sources.  It keeps
the wide prediction panel separate from a long-form feature lineage table and
refuses to write a snapshot unless the two contracts agree.

## Required row contract

The feature panel must contain:

- `numerai_ticker` and `date` as a unique key;
- `available_at` for the information timestamp;
- one or more declared feature columns.

If `prediction_timestamp` is present it is used directly.  Otherwise the UTC
midnight of `date` is used.  Every feature row must satisfy
`available_at < prediction_timestamp_or_date_midnight`; equal timestamps are
rejected.  Missing feature values are preserved as missing and are never
forward-filled by this storage layer.

## Required lineage contract

Each declared feature needs a unique `feature_id` and `feature_name`, a family,
source, feature version, 64-character source hash, calculation version and
knowledge cutoff.  Missing or duplicate lineage records fail before the file is
written.

## Snapshot and governance

`write_feature_store` writes an immutable Parquet snapshot, a lineage Parquet
sidecar and a JSON manifest containing row/date/ticker counts, feature names,
source snapshot hash, point-in-time rule and file hashes.  Existing snapshots
are protected by default; replacement requires explicit `overwrite=True`.
Snapshots default to `governance_status=research_only` and
`selection_eligible=false`.

`read_feature_store` rechecks both file hashes, manifest counts, declared
features, lineage count and the strict availability rule before returning a
snapshot.  It also rejects a lineage knowledge cutoff that is not earlier than
the prediction timestamps.

This contract is now implemented and tested with synthetic data.  It does not
claim that the available SEC data covers the full Classic universe.  The SEC
Classic-wide mapping, delisting handling and complete availability matrix remain
separate data-contract gates in `docs/audits/SEC_PIPELINE_AUDIT.md`.
