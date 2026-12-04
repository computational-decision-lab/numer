"""Regression tests for period matching, accession versions, and support loss."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from quarterly_revenue_v2 import (  # noqa: E402
    FACT_COLUMNS, FEATURE, OUTPUT_COLUMNS, VERSION, build_quarterly_revenue_v2,
)


@pytest.fixture
def fact(tmp_path):
    def make(accession, start, end, value, accepted, **overrides):
        # These are synthetic payloads, not verified real SEC filings.
        payload = tmp_path / f"{accession}.txt"
        content = f"synthetic accession {accession}: {start}/{end} revenue={value}".encode()
        if not payload.exists():
            payload.write_bytes(content)
        row = {
            "cik": "1", "namespace": "us-gaap", "concept": "Revenues", "unit": "USD",
            "value": value, "start": start, "end": end, "accession_number": accession,
            "acceptance_datetime": accepted, "available_at": accepted,
            "source_uri": f"https://www.sec.gov/Archives/synthetic/{accession}",
            "document_path": str(payload),
            "document_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
            "version_verified": True, "period_basis": "standalone_quarter",
            "fiscal_calendar_id": "verified-calendar-1", "entity_scope": "consolidated",
        }
        row.update(overrides)
        return row
    return make


@pytest.fixture
def pair(fact):
    return [
        fact("prior", "2022-01-01", "2022-03-31", 100, "2022-05-01T12:00:00Z"),
        fact("current", "2023-01-01", "2023-03-31", 120, "2023-05-01T12:00:00Z"),
    ]


def observations(dates=("2023-05-03",), **overrides):
    frame = pd.DataFrame({
        "id": [f"id{i}" for i in range(len(dates))], "numerai_ticker": ["AAA US"] * len(dates),
        "date": list(dates), "cik": ["1"] * len(dates),
        "mapping_status": ["verified_historical"] * len(dates),
    })
    for key, value in overrides.items():
        frame[key] = value
    return frame


def compute(pair, obs=None):
    return build_quarterly_revenue_v2(observations() if obs is None else obs, pd.DataFrame(pair))


def status(frame, index=0):
    return frame.iloc[index][f"{FEATURE}_status"]


def test_exact_quarter_retains_both_sources_and_coverage(pair):
    result = compute(pair)
    assert result.loc[0, FEATURE] == pytest.approx(0.2)
    assert result.loc[0, f"{FEATURE}_coverage"] == 1
    assert result.loc[0, f"{FEATURE}_definition_version"] == VERSION
    assert result.loc[0, f"{FEATURE}_current_accession_number"] == "current"
    assert result.loc[0, f"{FEATURE}_prior_accession_number"] == "prior"
    assert result.loc[0, f"{FEATURE}_available_at"] == pd.Timestamp("2023-05-02T12:00:00Z")
    assert result.loc[0, f"{FEATURE}_prior_document_sha256"] == pair[0]["document_sha256"]


@pytest.mark.parametrize("start,end", [
    ("2021-01-01", "2021-03-31"),  # Previously accepted: older than one year.
    ("2022-04-01", "2022-06-30"),  # A different fiscal quarter.
    ("2022-01-01", "2022-12-31"),  # Annual.
    ("2022-01-01", "2022-06-30"),  # Year-to-date.
    ("2022-02-01", "2022-03-31"),  # Same end, different duration.
])
def test_missing_comparable_period_never_uses_older_or_wrong_duration(pair, start, end):
    pair[0].update(start=start, end=end, acceptance_datetime="2023-01-15", available_at="2023-01-15")
    result = compute(pair)
    assert np.isnan(result.loc[0, FEATURE])
    assert result.loc[0, f"{FEATURE}_coverage"] == 0
    assert status(result) == "no_comparable_prior_quarter"


@pytest.mark.parametrize("start1,end1,start2,end2", [
    ("2019-01-01", "2019-03-31", "2020-01-01", "2020-03-31"),  # Leap year.
    ("2022-01-02", "2022-04-02", "2023-01-01", "2023-04-08"),  # 13 vs14weeks.
    ("2022-01-02", "2022-04-09", "2023-01-08", "2023-04-08"),  # Reverse 53week shift.
])
def test_declared_calendar_tolerates_leap_year_and_52_53_weeks(fact, start1, end1, start2, end2):
    rows = [fact("old", start1, end1, 100, end1[:4]+"-05-01"),
            fact("new", start2, end2, 120, end2[:4]+"-05-01")]
    result = compute(rows, observations((end2[:4]+"-05-04",)))
    assert result.loc[0, FEATURE] == pytest.approx(0.2)


@pytest.mark.parametrize("field,value", [
    ("concept", "SalesRevenueNet"), ("namespace", "ifrs-full"), ("unit", "EUR"),
    ("entity_scope", "segment"), ("fiscal_calendar_id", "changed-fiscal-calendar"),
    ("period_basis", "year_to_date"),
])
def test_exact_semantic_context_is_required(pair, field, value):
    pair[0][field] = value
    result = compute(pair)
    assert np.isnan(result.loc[0, FEATURE])
    assert status(result) == "no_comparable_prior_quarter"


def test_more_than_seven_days_duration_difference_is_rejected(pair):
    pair[1].update(start="2022-12-24")  # 98 vs90days, otherwise endpointeligible.
    assert status(compute(pair)) == "no_comparable_prior_quarter"


def test_missing_latest_quarter_does_not_backtrack_to_successful_earlier_pair(pair, fact):
    pair.append(fact("newer", "2023-04-01", "2023-06-30", 140, "2023-08-01"))
    result = compute(pair, observations(("2023-08-03",)))
    assert status(result) == "no_comparable_prior_quarter"
    assert result.loc[0, f"{FEATURE}_current_accession_number"] == "newer"


def test_annual_latest_period_does_not_fall_back_to_last_available_quarter(pair, fact):
    pair.append(fact("annual", "2023-01-01", "2023-12-31", 500, "2024-02-01", period_basis="annual"))
    assert status(compute(pair, observations(("2024-02-03",)))) == "no_standalone_quarter_at_latest_period"


def test_annual_and_quarter_same_end_selects_verified_standalone_quarter(pair, fact):
    pair.append(fact("ytd", "2022-07-01", "2023-03-31", 400, "2023-05-01", period_basis="year_to_date"))
    assert compute(pair).loc[0, FEATURE] == pytest.approx(0.2)


@pytest.mark.parametrize("value,expected", [(0,"zero_prior_value"),(np.nan,"prior_nonfinite_value"),(np.inf,"prior_nonfinite_value")])
def test_invalid_prior_is_missing_not_zero_signal(pair, value, expected):
    pair[0]["value"] = value
    result = compute(pair)
    assert status(result) == expected
    assert np.isnan(result.loc[0, FEATURE]) and result.loc[0, f"{FEATURE}_coverage"] == 0


def test_pit_strict_boundary_plus_delay(pair):
    before = compute(pair, observations(("2023-05-02",), prediction_timestamp="2023-05-02T12:00:00Z"))
    after = compute(pair, observations(("2023-05-02",), prediction_timestamp="2023-05-02T12:00:01Z"))
    assert np.isnan(before.loc[0, FEATURE])
    assert after.loc[0, FEATURE] == pytest.approx(0.2)


def test_explicit_later_ingestion_timestamp_and_prediction_timestamp_are_honored(pair):
    pair[1]["available_at"] = "2023-05-04T10:00:00Z"
    before = compute(pair, observations(("2023-05-04",), prediction_timestamp="2023-05-04T10:00:00Z"))
    after = compute(pair, observations(("2023-05-04",), prediction_timestamp="2023-05-04T10:00:01Z"))
    assert np.isnan(before.loc[0, FEATURE])
    assert after.loc[0, FEATURE] == pytest.approx(0.2)


def test_future_prior_amendment_and_current_revision_never_backfill(pair, fact):
    baseline = compute(pair)
    rows = [*pair, fact("prior-amendment", "2022-01-01", "2022-03-31", 80, "2023-05-10T12:00:00Z"),
            fact("current-amendment", "2023-01-01", "2023-03-31", 160, "2023-05-12T12:00:00Z")]
    augmented = compute(rows)
    pd.testing.assert_frame_equal(baseline, augmented)
    result = pd.concat([
        compute(rows, observations((timestamp[:10],), prediction_timestamp=timestamp))
        for timestamp in ("2023-05-11T12:00:00Z","2023-05-11T12:00:01Z","2023-05-13T12:00:01Z")
    ], ignore_index=True)
    assert result[FEATURE].tolist() == pytest.approx([.2,.5,1.0])
    assert result.loc[1, f"{FEATURE}_prior_accession_number"] == "prior-amendment"


@pytest.mark.parametrize("field,value,reason", [
    ("document_path", "/definitely/missing/filing", "missing_payload"),
    ("document_sha256", "a"*64, "payload_hash_mismatch"),
    ("document_sha256", "bad", "invalid_payload_hash"),
    ("version_verified", False, "unverified_accession_version"),
    ("version_verified", "true", "unverified_accession_version"),
    ("fiscal_calendar_id", None, "missing_fiscal_calendar_id"),
    ("source_uri", None, "missing_source_uri"),
])
def test_payload_or_version_evidence_is_required(pair, field, value, reason):
    pair[1][field] = value
    result = compute(pair)
    assert status(result) == "current_" + reason
    assert np.isnan(result.loc[0, FEATURE])


def test_payload_mutation_invalidates_hash(pair):
    Path(pair[0]["document_path"]).write_text("tampered")
    assert status(compute(pair)) == "prior_payload_hash_mismatch"


def test_conflicting_same_accession_values_fail_closed(pair):
    rows = [*pair, {**pair[0], "value": 70}]
    assert status(compute(rows)) == "conflicting_accession_fact"


def test_two_matching_but_distinct_prior_periods_are_ambiguous(pair, fact):
    rows = [*pair, fact("other-period", "2022-01-02", "2022-04-01", 100, "2022-05-02")]
    assert status(compute(rows)) == "ambiguous_prior_period"


def test_input_order_and_duplicate_identical_extracts_do_not_change_result(pair):
    expected = compute(pair)
    actual = compute([pair[1], pair[0], pair[0].copy()])
    pd.testing.assert_frame_equal(actual, expected)


def test_all_global_keys_and_unverified_missing_rows_preserved(pair):
    obs = observations(("2023-05-03",)*4,
        numerai_ticker=["AAA US","UNKNOWN US","BBB JP","CCC US"],
        mapping_status=["verified_historical","unmapped",pd.NA,"resolved"],
        cik=["1",None,"2","1"])
    obs.index = pd.Index([8, 5, 3, 9], name="original")
    result = compute(pair, obs)
    pd.testing.assert_frame_equal(result[obs.columns], obs)
    assert result[f"{FEATURE}_coverage"].tolist() == [1,0,0,0]
    assert result[FEATURE].isna().tolist() == [False,True,True,True]


@pytest.mark.parametrize("field,value", [("acceptance_datetime",None),("available_at",None),("start",None),("end","2030-01-01")])
def test_invalid_time_contract_is_rejected(pair, field, value):
    pair[1][field] = value
    with pytest.raises(ValueError):
        compute(pair)


def test_numeric_epoch_timestamp_requires_explicit_units_normalization(pair):
    pair[1]["acceptance_datetime"] = 1682942400000
    with pytest.raises(ValueError,match="numeric timestamps"):
        compute(pair)


def test_companyfacts_columns_without_accession_version_contract_are_rejected(pair):
    frame = pd.DataFrame(pair).drop(columns=["document_path","version_verified"])
    with pytest.raises(ValueError,match="accession-backed"):
        build_quarterly_revenue_v2(observations(),frame)


def test_duplicate_or_overwritten_output_keys_rejected(pair):
    obs = observations(("2023-05-03","2023-05-03"))
    with pytest.raises(ValueError,match="duplicate ticker/date"):
        compute(pair,obs)
    with pytest.raises(ValueError,match="overwrite"):
        compute(pair,observations(**{FEATURE:1}))


def test_no_facts_preserves_observations_with_explicit_missingness():
    result = build_quarterly_revenue_v2(observations(),pd.DataFrame(columns=sorted(FACT_COLUMNS)))
    assert status(result) == "no_visible_revenue"
    assert result.loc[0,f"{FEATURE}_coverage"] == 0


def test_companyfacts_reporting_fy_fp_do_not_redefine_comparative_period(pair):
    pair[0].update(fy=2023,fp="Q1")
    pair[1].update(fy=2023,fp="Q1")
    assert compute(pair).loc[0,FEATURE] == pytest.approx(.2)


def test_filing_on_inclusive_period_end_day_is_not_a_completed_period(pair):
    pair[1]["acceptance_datetime"] = "2023-03-31T12:00:00Z"
    with pytest.raises(ValueError,match="completed period"):
        compute(pair)


def test_empty_observation_batch_retains_output_schema(pair):
    obs = observations().iloc[:0]
    result = compute(pair,obs)
    assert result.empty
    assert list(result.columns) == [*obs.columns,*OUTPUT_COLUMNS]


def test_zero_numerator_is_valid_negative_growth(pair):
    pair[1]["value"] = 0
    result = compute(pair)
    assert result.loc[0,FEATURE] == -1
    assert result.loc[0,f"{FEATURE}_coverage"] == 1


def test_standalone_api_rejects_intraday_observation_date(pair):
    with pytest.raises(ValueError,match="midnight daily key"):
        compute(pair,observations(("2023-05-03T01:00:00Z",)))


def test_standalone_api_rejects_prediction_timestamp_on_other_day(pair):
    with pytest.raises(ValueError,match="date differs"):
        compute(pair,observations(("2023-05-03",),prediction_timestamp="2023-05-04T00:00:00Z"))
