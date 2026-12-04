"""Synthetic tests for the SEC PIT feature helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pit_features import (  # noqa: E402
    add_availability_columns,
    apply_ticker_mapping,
    build_features,
    build_historical_mapping,
    event_features,
    extract_xbrl_facts,
    filter_pit_filings,
)
from diagnostic_replay import _audit_pit_sources  # noqa: E402


def test_historical_mapping_excludes_same_era_conflicts() -> None:
    mapping = build_historical_mapping(
        [
            {"numerai_ticker": "AAA US", "cik": "1", "valid_from": "2020-01-01"},
            {"numerai_ticker": "BBB US", "cik": "2", "valid_from": "2020-01-01"},
            {"numerai_ticker": "BBB US", "cik": "3", "valid_from": "2020-01-01"},
            {"numerai_ticker": "CCC US", "cik": "4", "valid_from": "2020-01-01", "valid_to": "2021-12-31"},
            {"numerai_ticker": "CCC US", "cik": "5", "valid_from": "2022-01-01"},
        ]
    )
    assert set(mapping.loc[mapping.numerai_ticker == "BBB US", "mapping_status"]) == {"ambiguous"}
    assert set(mapping.loc[mapping.numerai_ticker == "CCC US", "mapping_status"]) == {"valid"}
    signals = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US", "BBB US", "CCC US", "CCC US"],
            "date": ["2023-01-01"] * 4,
        }
    )
    joined = apply_ticker_mapping(signals, mapping)
    assert joined.loc[0, "cik"] == "0000000001"
    assert pd.isna(joined.loc[1, "cik"]) and joined.loc[1, "mapping_status"] == "ambiguous"
    assert joined.loc[2, "cik"] == "0000000005"


def test_availability_uses_24_hour_delay_and_strict_boundary() -> None:
    filings = pd.DataFrame(
        {
            "acceptance_datetime": ["2024-01-01T12:00:00Z"],
            "first_seen_at": ["2024-01-01T12:03:00Z"],
            "accession_number": ["0001-24-000001"],
        }
    )
    prepared = add_availability_columns(filings)
    assert prepared.loc[0, "first_seen_at"].isoformat() == "2024-01-01T12:03:00+00:00"
    assert prepared.loc[0, "available_at"].isoformat() == "2024-01-02T12:00:00+00:00"
    assert len(filter_pit_filings(filings, "2024-01-02T12:00:00Z")) == 0
    assert len(filter_pit_filings(filings, "2024-01-02T12:00:01Z")) == 1
    date_only = add_availability_columns(pd.DataFrame({"filing_date": ["2024-01-01"]}))
    assert date_only.loc[0, "available_at"].isoformat() == "2024-01-03T00:00:00+00:00"


def test_availability_parses_collector_epoch_milliseconds() -> None:
    filings = pd.DataFrame(
        {
            "acceptance_datetime": [1572559956000],
            "conservative_available_at": [1572559956000 + 24 * 60 * 60 * 1000],
        }
    )
    prepared = add_availability_columns(filings)
    assert prepared.loc[0, "available_at"] == pd.Timestamp("2019-11-01T22:12:36Z")


def test_companyfacts_normalization_and_event_lexicon() -> None:
    facts = {
        "cik": "1",
        "source_uri": "https://data.sec.gov/api/xbrl/companyfacts/CIK0000000001.json",
        "document_sha256": "facts-hash",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "val": 25,
                                "scale": 6,
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-01-01",
                                "form": "10-K",
                                "accn": "0001-24-000001",
                            }
                        ]
                    }
                }
            }
        },
    }
    normalized = extract_xbrl_facts(facts)
    assert normalized.iloc[0]["metric"] == "revenue"
    assert normalized.iloc[0]["value"] == 25_000_000
    assert normalized.iloc[0]["companyfacts_snapshot_sha256"] == "facts-hash"
    assert normalized.iloc[0]["companyfacts_source_uri"] == facts["source_uri"]
    filings = pd.DataFrame(
        {
            "cik": ["1"],
            "form": ["8-K"],
            "items": ["2.02"],
            "acceptance_datetime": ["2024-01-01T12:00:00Z"],
            "text": ["Revenue beat expectations; management raised guidance after strong growth."],
            "accession_number": ["0001-24-000001"],
            "source_uri": ["https://sec.test/0001-24-000001"],
            "document_sha256": ["abc"],
        }
    )
    event = event_features(filings)
    assert event.loc[0, "sec_event_8k_item_202"] == 1
    assert event.loc[0, "sec_event_positive_per_1k"] > 0
    assert event.loc[0, "source_uri"] == "https://sec.test/0001-24-000001"


def test_build_features_is_pit_safe_and_has_trajectory_fields() -> None:
    signals = pd.DataFrame({"numerai_ticker": ["AAA US"], "date": ["2024-01-03"]})
    mapping = [{"numerai_ticker": "AAA US", "cik": "1", "valid_from": "2020-01-01"}]
    filings = pd.DataFrame(
        {
            "cik": ["1"],
            "form": ["10-K"],
            "items": [""],
            "acceptance_datetime": ["2024-01-01T12:00:00Z"],
            "accession_number": ["0001-24-000001"],
            "source_uri": ["https://sec.test/1"],
            "document_sha256": ["hash"],
        }
    )
    facts = {
        "1": {
            "source_uri": "https://data.sec.gov/api/xbrl/companyfacts/CIK0000000001.json",
            "document_sha256": "snapshot-hash",
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {"val": 100, "start": "2022-01-01", "end": "2022-12-31", "filed": "2023-01-01", "accn": "old"},
                                {"val": 120, "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-01-01", "accn": "0001-24-000001"},
                            ]
                        }
                    }
                }
            }
        }
    }
    features = build_features(signals, filings, facts, mapping)
    assert features.loc[0, "sec_revenue_value"] == 120
    assert np.isclose(features.loc[0, "sec_revenue_yoy"], 0.2)
    assert features.loc[0, "sec_revenue_source_accession"] == "0001-24-000001"
    assert features.loc[0, "sec_revenue_source_uri"] == "https://sec.test/1"
    assert features.loc[0, "sec_revenue_source_document_sha256"] == "hash"
    assert features.loc[0, "sec_revenue_source_companyfacts_uri"] == facts["1"]["source_uri"]
    assert features.loc[0, "sec_revenue_source_companyfacts_snapshot_sha256"] == "snapshot-hash"
    assert features.loc[0, "sec_revenue_yoy_prior_accession"] == "old"
    assert features.loc[0, "sec_revenue_yoy_prior_source_uri"] == facts["1"]["source_uri"]
    assert features.loc[0, "sec_revenue_yoy_prior_companyfacts_snapshot_sha256"] == "snapshot-hash"
    assert features.loc[0, "sec_revenue_yoy_prior_available_at"] < pd.Timestamp("2024-01-03T00:00:00Z")
    assert features.loc[0, "sec_revenue_yoy_source_available_at"] < pd.Timestamp("2024-01-03T00:00:00Z")
    peer_sources = json.loads(features.loc[0, "sec_revenue_peer_rank_source_lineage"])
    assert peer_sources[0]["accession"] == "0001-24-000001"
    assert features.loc[0, "sec_revenue_peer_rank_source_available_at"] < pd.Timestamp("2024-01-03T00:00:00Z")
    assert features.loc[0, "sec_revenue_peer_rank"] == 1


def test_build_features_caches_snapshots_without_crossing_strict_pit_boundary() -> None:
    signals = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US", "AAA US", "AAA US"],
            "date": [
                "2024-01-03T00:00:00Z",
                "2024-01-04T00:00:00Z",
                "2024-01-04T00:00:00Z",
            ],
        }
    )
    mapping = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"],
            "cik": ["1"],
            "valid_from": ["2020-01-01"],
            "mapping_status": ["resolved"],
        }
    )
    facts = {
        "1": {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "val": 100,
                                    "start": "2022-01-01",
                                    "end": "2022-12-31",
                                    "filed": "2023-01-01",
                                    "accn": "old",
                                },
                                {
                                    "val": 120,
                                    "start": "2023-01-01",
                                    "end": "2023-12-31",
                                    "filed": "2024-01-01",
                                    "accn": "new",
                                },
                            ]
                        }
                    }
                }
            }
        }
    }

    features = build_features(signals, pd.DataFrame(), facts, mapping)
    assert features["sec_revenue_value"].tolist() == [100.0, 120.0, 120.0]
    assert features["sec_revenue_source_accession"].tolist() == ["old", "new", "new"]
    assert features["mapping_status"].tolist() == ["resolved"] * 3


def test_build_features_keeps_unmapped_rows_with_null_features() -> None:
    signals = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US", "UNKNOWN US"],
            "date": ["2024-01-03", "2024-01-03"],
        }
    )
    mapping = [{"numerai_ticker": "AAA US", "cik": "1", "valid_from": "2020-01-01"}]
    features = build_features(signals, pd.DataFrame(), {}, mapping)

    assert len(features) == 2
    assert features.loc[1, "mapping_status"] == "unmapped"
    assert pd.isna(features.loc[1, "cik"])
    assert pd.isna(features.loc[1, "sec_revenue_value"])


def test_companyfacts_prefers_latest_visible_concept_and_comparable_quarters() -> None:
    signals = pd.DataFrame({"numerai_ticker": ["AAA US"], "date": ["2024-11-07"]})
    mapping = [{"numerai_ticker": "AAA US", "cik": "1", "valid_from": "2020-01-01"}]
    facts = {
        "1": {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {"USD": [{"val": 100, "start": "2022-10-01", "end": "2023-09-30", "filed": "2023-11-01", "accn": "legacy"}]}
                    },
                    "RevenueFromContractWithCustomerExcludingAssessedTax": {
                        "units": {
                            "USD": [
                                {"val": 100, "start": "2022-10-01", "end": "2023-09-30", "filed": "2023-11-01", "accn": "prior-annual"},
                                {"val": 25, "start": "2023-07-01", "end": "2023-09-30", "filed": "2023-11-01", "accn": "prior-year-quarter"},
                                {"val": 28, "start": "2024-04-01", "end": "2024-06-30", "filed": "2024-08-01", "accn": "prior-quarter"},
                                {"val": 120, "start": "2023-10-01", "end": "2024-09-28", "filed": "2024-11-01", "accn": "current-annual"},
                                {"val": 30, "start": "2024-07-01", "end": "2024-09-28", "filed": "2024-11-01", "accn": "current-quarter"},
                            ]
                        }
                    },
                }
            }
        }
    }
    features = build_features(signals, pd.DataFrame(), facts, mapping)
    assert features.loc[0, "sec_revenue_value"] == 30
    assert features.loc[0, "sec_revenue_source_accession"] == "current-quarter"
    assert np.isclose(features.loc[0, "sec_revenue_yoy"], 0.2)
    assert np.isclose(features.loc[0, "sec_revenue_qoq"], 30 / 28 - 1)


def test_annual_facts_do_not_emit_quarter_over_quarter_change() -> None:
    signals = pd.DataFrame({"numerai_ticker": ["AAA US"], "date": ["2024-02-01"]})
    mapping = [{"numerai_ticker": "AAA US", "cik": "1", "valid_from": "2020-01-01"}]
    facts = {
        "1": {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {"val": 100, "start": "2022-01-01", "end": "2022-12-31", "filed": "2023-01-01", "accn": "annual-2022"},
                                {"val": 120, "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-01-01", "accn": "annual-2023"},
                            ]
                        }
                    }
                }
            }
        }
    }
    features = build_features(signals, pd.DataFrame(), facts, mapping)
    assert features.loc[0, "sec_revenue_value"] == 120
    assert np.isclose(features.loc[0, "sec_revenue_yoy"], 0.2)
    assert pd.isna(features.loc[0, "sec_revenue_qoq"])


def test_pit_audit_checks_growth_denominator_peer_lineage_and_events() -> None:
    date = pd.Timestamp("2024-01-03T00:00:00Z")
    features = pd.DataFrame(
        {
            "date": [date],
            "sec_revenue_value": [120.0],
            "sec_revenue_source_accession": ["current"],
            "sec_revenue_source_uri": ["https://sec.test/current"],
            "sec_revenue_source_companyfacts_uri": ["https://data.sec.gov/facts.json"],
            "sec_revenue_source_companyfacts_snapshot_sha256": ["snapshot"],
            "sec_revenue_source_available_at": [date - pd.Timedelta(days=1)],
            "sec_revenue_yoy": [0.2],
            "sec_revenue_yoy_source_available_at": [date - pd.Timedelta(days=1)],
            "sec_revenue_yoy_prior_available_at": [date - pd.Timedelta(days=366)],
            "sec_revenue_yoy_prior_accession": ["prior"],
            "sec_revenue_yoy_prior_source_uri": ["https://sec.test/prior"],
            "sec_revenue_yoy_prior_companyfacts_snapshot_sha256": ["snapshot"],
            "sec_revenue_peer_rank": [1.0],
            "sec_revenue_peer_rank_source_available_at": [date - pd.Timedelta(days=1)],
            "sec_revenue_peer_rank_source_lineage": [
                json.dumps(
                    [
                        {
                            "ticker": "AAA US",
                            "accession": "current",
                            "available_at": (date - pd.Timedelta(days=1)).isoformat(),
                            "source_uri": "https://sec.test/current",
                            "companyfacts_snapshot_sha256": "snapshot",
                        }
                    ]
                )
            ],
            "sec_event_sentiment": [0.1],
            "sec_event_source_available_at": [date - pd.Timedelta(days=1)],
            "sec_event_source_accession": ["event"],
            "sec_event_source_uri": ["https://sec.test/event"],
            "sec_event_source_document_sha256": ["event-hash"],
        }
    )

    audit = _audit_pit_sources(features)
    assert all(item["missing_source_time"] == 0 for item in audit.values())
    assert all(item["non_strict_source_time"] == 0 for item in audit.values())
    assert all(item["missing_lineage"] == 0 for item in audit.values())

    features.loc[0, "sec_revenue_yoy_prior_available_at"] = date
    audit = _audit_pit_sources(features)
    assert audit["sec_revenue_yoy"]["non_strict_source_time"] == 1

    features.loc[0, "sec_revenue_yoy_prior_available_at"] = date - pd.Timedelta(days=366)
    features.loc[0, "sec_revenue_peer_rank_source_lineage"] = json.dumps(
        [{"ticker": "AAA US", "accession": None, "source_uri": None, "available_at": None}]
    )
    audit = _audit_pit_sources(features)
    assert audit["sec_revenue_peer_rank"]["missing_source_time"] == 1
    assert audit["sec_revenue_peer_rank"]["missing_lineage"] == 1


def test_item_filter_and_mapping_dataframe_without_status() -> None:
    mapping = pd.DataFrame({"numerai_ticker": ["AAA US"], "cik": ["1"]})
    signals = pd.DataFrame({"numerai_ticker": ["AAA US"], "date": ["2024-01-01"]})
    assert apply_ticker_mapping(signals, mapping).loc[0, "cik"] == "0000000001"
    filings = pd.DataFrame(
        {
            "form": ["8-K", "8-K", "10-Q"],
            "items": ["2.02, 9.01", "5.02", "2.02"],
            "text": ["results beat expectations", "management change", "not an 8-K"],
            "filing_date": ["2024-01-01"] * 3,
        }
    )
    events = event_features(filings)
    assert len(events) == 1
    assert events.iloc[0]["extraction_version"] == "sec-lexicon-v1"


def test_apply_ticker_mapping_accepts_resolved_evidence_status() -> None:
    signals = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US", "AAA US"],
            "date": ["2024-01-01", "2025-01-01"],
        }
    )
    mapping = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"],
            "cik": ["1"],
            "valid_from": ["2020-01-01"],
            "mapping_status": ["resolved"],
        }
    )
    joined = apply_ticker_mapping(signals, mapping)
    assert joined["cik"].tolist() == ["0000000001", "0000000001"]
    assert joined["mapping_status"].tolist() == ["resolved", "resolved"]
