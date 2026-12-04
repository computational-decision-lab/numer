# SEC Fundamental Feature Store

This directory contains the SEC Public Filings research pipeline for Jupiter v7.
Feature generation and audits are local-only; the companion collector fetches
EDGAR data and never creates temporary mailboxes.

## Setup

```bash
cd example-scripts/signals/sec_fundamental
python3 -m pip install -r requirements.txt
```

For SEC requests, configure a descriptive User-Agent with a long-term monitored
contact email. The collector rejects a missing email and does not create a
temporary mailbox. Mail.tm is only suitable for a short connectivity test; its
inbox retains messages for seven days and is not a durable SEC contact channel.

```bash
export SEC_USER_AGENT='Jupiter SEC Research contact@your-controlled-domain.example'
```

The collector should include these canonical metadata fields (the CLI also
accepts SEC's camelCase names):

| Field | Meaning |
| --- | --- |
| `cik` | SEC company identifier, normalized to ten digits |
| `accession_number` | Filing accession, including hyphens |
| `form` | `8-K`, `10-Q`, `10-K`, `20-F`, or `6-K` |
| `filing_date` | SEC filing date |
| `acceptance_datetime` | SEC acceptance timestamp |
| `first_seen_at` | Timestamp when the collector first observed the filing |
| `conservative_available_at` | Historical availability timestamp chosen by the collector |
| `source_uri` | Original SEC URL |
| `document_path` | Optional path to a downloaded local document |

If `conservative_available_at` is absent, the pipeline uses `first_seen_at`, or
acceptance plus a 24-hour cushion. This is an explicit fallback, not a claim
that SEC acceptance is instant market availability.

DEI mapping evidence follows the same availability order. If no timestamp is
available, it uses filing date plus 48 hours and retains the original acceptance
timestamp separately as evidence.

## Commands

Collect submissions for a small, explicit CIK cohort. The client caches raw
responses, retries transient failures, and limits requests to 8 per second:

```bash
python3 collect.py collect-submissions \
  --cik 320193 --cik 789019 --start 2015-01-01 --output-dir raw/sec
python3 collect.py collect-companyfacts \
  --cik 320193 --cik 789019 --output-dir raw/sec
python3 collect.py collect-documents \
  --metadata raw/sec/submissions/CIK0000320193/filings.jsonl \
  --output-dir raw/sec
```

`collect-documents` defaults to 8-K Item 2.02 exhibits. Add
`--all-target-forms` to download primary documents for every target form. Use
one collector process per egress IP so concurrent jobs do not exceed SEC's
per-IP aggregate request limit.

Document downloads can be resumed in date-bounded batches. `--start` and
`--end` filter inclusive `filingDate` ranges, and `--limit` caps newly fetched
documents in that run. The collector merges each batch into the same manifest,
skips files whose body and provenance hashes still verify, and refetches files
that are missing or changed. Run batches serially with the same output
directory, for example:

```bash
python3 collect.py collect-documents --metadata raw/sec/submissions/CIK0000320193/filings.jsonl \
  --start 2020-01-01 --end 2020-12-31 --limit 100 --output-dir raw/sec
python3 collect.py collect-documents --metadata raw/sec/submissions/CIK0000320193/filings.jsonl \
  --start 2021-01-01 --end 2021-12-31 --limit 100 --output-dir raw/sec
```

Hash a raw directory before feature generation:

```bash
python3 pipeline.py manifest --raw-dir raw/sec --output raw/sec.manifest.json
```

Audit the independently built historical ticker mapping:

```bash
python3 pipeline.py map-audit --mapping mappings/ticker_cik.parquet \
  --output mappings/ticker_cik.audit.json
```

Extract exact historical ticker evidence from locally collected filing documents. The command reads dei:TradingSymbol and records exchange, security-title, accession, URI, and document-hash evidence. It matches exact symbols to the prefix of a Signals numerai_ticker; multiple exact matches remain ambiguous, and fuzzy company-name matches are not attempted. Missing or undated documents are skipped for manual review.

```bash
python3 pipeline.py extract-mappings \
  --metadata raw/sec/filing_documents.jsonl \
  --signals data/signals.parquet \
  --documents-dir raw/sec/documents \
  --output mappings/dei_evidence.parquet \
  --manifest-output mappings/dei_evidence.manifest.json
```

This extracts evidence; it does not approve ticker-to-CIK mappings automatically. Review the evidence and feed only resolved intervals into map-audit and build-features. The command is local-only and performs no network requests.

For broad issuer-to-ticker evidence, download primary documents for every target form with `collect-documents --all-target-forms --primary-documents`. Its default only collects 8-K Item 2.02 earnings exhibits. The command writes `filing_documents.jsonl`, which adds document paths and hashes to the collected metadata.

Build filing-level features without reading Signals data:

```bash
python3 pipeline.py build-features \
  --metadata raw/sec/filing_documents.jsonl \
  --documents-dir raw/sec/documents \
  --output features/sec_filings.parquet
```

Join the latest strictly visible filing to each Signals row:

```bash
python3 pipeline.py build-features \
  --metadata raw/sec/filing_documents.jsonl \
  --signals data/signals.parquet \
  --mapping mappings/ticker_cik.parquet \
  --output features/sec_signals.parquet \
  --manifest-output features/sec_signals.manifest.json
```

To include XBRL CompanyFacts, first place already-collected files in a local
directory (for example `raw/sec/companyfacts/CIK0000320193.json`) and add:

```bash
python3 pipeline.py build-features \
  --metadata raw/sec/filing_documents.jsonl \
  --documents-dir raw/sec/documents \
  --companyfacts-dir raw/sec/companyfacts \
  --signals data/signals.parquet \
  --mapping mappings/ticker_cik.parquet \
  --output features/sec_signals.parquet
```

This adds selected XBRL trajectory features (current value, year-over-year,
quarter-over-quarter and peer rank) plus transparent 8-K Item 2.02 lexicon
counts. It reads local JSON only and does not invoke an NLP model.

The join rule is `available_at < prediction_date`. A filing with exactly the
same timestamp as a prediction date is excluded. Tickers with more than one CIK
valid for the same prediction row are treated as ambiguous and receive missing
SEC features rather than a guessed identity.

## Output and provenance

The feature store emits metadata, local-document descriptors, and (when
CompanyFacts are supplied) fields such as `sec_event_8k_item_202`,
`sec_event_guidance_per_1k`, `sec_event_sentiment`, `sec_revenue_value`, and
`sec_revenue_yoy`. Every filing row retains
`cik`, `accession_number`, `available_at`, `source_uri`, and availability source.
When a local document is supplied, its SHA-256 is retained as `document_sha256`.

CompanyFacts-derived fields keep the matched accession and conservative
availability time. `sec_<metric>_source_uri` points to the filing document when
it was collected; `sec_<metric>_source_document_sha256` is only the hash of that
filing document. The CompanyFacts API URI and downloaded snapshot hash are stored
separately in `sec_<metric>_source_companyfacts_uri` and
`sec_<metric>_source_companyfacts_snapshot_sha256`. YoY/QoQ columns also record
the prior observation's accession, availability time, source URI, and hashes.
Peer-rank columns carry a JSON lineage list for every issuer used in that
date's rank. Quarterly duration features leave QoQ missing when the selected
observation is annual rather than relabeling an annual comparison as QoQ.

Each build writes a JSON manifest beside the Parquet output. It contains:

- input file sizes and SHA-256 hashes;
- output file and canonical dataframe hashes;
- code/schema version and the declared license record;
- row/column counts and the strict PIT rule;
- a `network_access: false` provenance assertion.

The manifest is intended to be checked into an experiment artifact, while large
raw files remain in the data volume. The pipeline does not perform model fitting,
Numerai uploads, or live Signals submissions.

## Fixed replay

Run the local, chronological diagnostic after building the SEC feature table:

```bash
python3 diagnostic_replay.py \
  --features raw/sec-event-cohort/sec-features-us101-validation-compact.parquet \
  --benchmark raw/sec-expanded-us100/benchmark-us101-validation.parquet \
  --example-preds raw/sec-expanded-us100/example-preds-us101-validation.parquet \
  --output-dir raw/sec-event-cohort/diagnostic-replay-us101-compact \
  --cutoff-year 2023 --min-assets 10
```

The command writes per-era CORR/BMC proxy metrics, a strict PIT source audit,
and `churn.csv`/`churn_eras.csv`. Churn is a raw adjacent-date rank proxy; it
is not the official post-neutralization Signals churn. The replay uses the
selected research cohort and must not be treated as a fresh confirmation window
or a deployment decision.
