# Quarterly revenue YoY v2: opt-in research contract

`quarterly_revenue_v2.build_quarterly_revenue_v2(observations, facts)` appends one
revenue growth value, an availability indicator, missingness reasons and both
accessions' lineage. It preserves every input security/date row and its original
columns/index. It makes no network request and reads no labels.

The historical `pit_features.py` remains unchanged for reproducibility. Its
generic YoY calculation accepts a prior endpoint more than 300 days earlier and
can fall back to a mismatched duration. Do not use that older field for the new
quarterly experiment. The v2 helper is deliberately separate and is not invoked
by existing feature builds, training, submissions or production.

## Restricted definition

- Latest visible revenue reporting endpoint; no fallback to an older successful
  quarter if the newest endpoint has no acceptable quarterly value or prior.
- `us-gaap`, one exact revenue concept, USD, consolidated entity scope. A fixed
  concept priority resolves same-period alternatives; no concept/currency mixing.
- Both facts must be verified standalone quarters of 77–105 inclusive days.
- Current and prior start dates, and separately end dates, must differ by
  350–378 days; duration difference must be at most seven days.
- Both belong to the same independently verified `fiscal_calendar_id`.
  Calendar changes and ambiguous competing periods fail closed.
- Annual/YTD-derived quarters, including derived Q4, are excluded. Ordinary leap
  years and common 52/53-week calendars fit the stated tolerances; the policy
  does not claim to resolve all fiscal calendars.
- SEC CompanyFacts `fy` and `fp` describe the filing's reporting context and can
  mislabel comparative observations. They are not used as prior-quarter proof.
- Zero/missing/nonfinite denominator means NaN, coverage 0 and a reason. Zero
  numerator with a finite nonzero denominator is legitimate -100% growth.

## Input and provenance gates

Observation columns: `id`, `numerai_ticker`, `date`, `cik`, `mapping_status`.
Only `mapping_status="verified_historical"` permits a value. An external mapping
gate must establish historical security identity; the helper does not certify a
mapping merely from this status. Other statuses retain the row as uncovered.
IDs and ticker/date keys must be unique, and `date` must be a UTC-midnight daily
key. An explicit `prediction_timestamp` must remain on that same UTC day;
otherwise the prediction cutoff is UTC midnight. This is enforced even when the
helper is called independently of `competition.sec_mapping_contract`.

Required fact columns are listed in `FACT_COLUMNS`. In addition to the fact
value/context, they include `acceptance_datetime`, `available_at`, accession,
local raw payload path and SHA256, source URI, `version_verified`, standalone
period basis, entity scope and fiscal calendar ID. Numeric epoch timestamps must
be normalized explicitly by the upstream collector; no implicit nanosecond or
date-only filing fallback is used.

Effective availability is the later of the supplied `available_at` and the
accession's own acceptance plus 24 hours, strictly before the prediction. The
filing must be accepted after the inclusive observation period has completed.
An amendment uses its own acceptance and therefore cannot revise earlier
predictions. Once visible, its verified version may legitimately update later
predictions. The caller must include actual ingestion availability for a
prospective replay; a historical replay must prove the historical payload.

The helper reads each selected local payload and verifies its SHA256. It rejects
missing, changed or unverified payloads and conflicting facts from one accession.
It does **not** parse SEC HTML/XBRL again or independently prove the extraction's
financial meaning. `version_verified=True`, `period_basis`, `entity_scope` and
`fiscal_calendar_id` must be supported by a separate extraction/version audit.
Setting these fields manually is not evidence. A current CompanyFacts response,
historical `filed` date and response hash do not satisfy this contract alone.

## Usage after the gates pass

```python
from quarterly_revenue_v2 import build_quarterly_revenue_v2

features = build_quarterly_revenue_v2(verified_observation_mapping, accession_facts)
```

The numeric feature is `sec_revenue_q_yoy_v2`. Its companion
`sec_revenue_q_yoy_v2_coverage` is 1 only for valid computed growth. Missingness
reasons and numerator/denominator accession, dates, values, context, payload
hashes and paths remain in output columns. These lineage columns are audit data,
not automatic model features. Version: `sec-quarterly-revenue-yoy-v2.0`.

The next experiment must compare identical support and model settings:
`Unity + coverage flag` versus `Unity + coverage flag + quarterly YoY`.
The primary value-minus-coverage contrast separates the revenue signal from the
predictiveness of SEC/US coverage. Do not drop uncovered global rows or fill
missing growth with a numeric zero. No model or Alpha conclusion is implied by
passing the unit tests.
