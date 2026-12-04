import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (
    SUPPORTED_FORMS,
    filing_features,
    hash_dataframe,
    manifest_for_paths,
    normalize_metadata,
    pit_features,
)


def test_all_target_forms_and_pit_timestamps_are_normalized_conservatively():
    accepted = "2024-02-01T12:00:00Z"
    raw = pd.DataFrame(
        [
            {
                "cik": 320193,
                "accessionNumber": f"0000320193-24-00000{i}",
                "form": form,
                "filingDate": "2024-02-01",
                "acceptanceDateTime": accepted,
            }
            for i, form in enumerate(SUPPORTED_FORMS, start=1)
        ]
    )
    normalized = normalize_metadata(raw)

    assert set(normalized["form"]) == set(SUPPORTED_FORMS)
    assert normalized["cik"].eq("0000320193").all()
    assert normalized["first_seen_at"].isna().all()
    assert normalized["available_at"].eq(pd.Timestamp("2024-02-02T12:00:00Z")).all()
    assert normalized["availability_source"].eq("acceptance_plus_24h").all()


def test_real_first_seen_is_preserved_and_used_as_availability():
    raw = pd.DataFrame(
        [
            {
                "cik": 1,
                "accessionNumber": "0000000001-24-000001",
                "form": "8-K",
                "acceptanceDateTime": "2024-02-01T12:00:00Z",
                "first_seen_at": "2024-02-01T12:04:00Z",
            }
        ]
    )
    normalized = normalize_metadata(raw)
    assert normalized.loc[0, "first_seen_at"] == pd.Timestamp("2024-02-01T12:04:00Z")
    assert normalized.loc[0, "available_at"] == pd.Timestamp("2024-02-01T12:04:00Z")
    assert normalized.loc[0, "availability_source"] == "first_seen"


def test_pit_join_excludes_same_timestamp_and_future_filings():
    signals = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US", "AAA US", "AAA US"],
            "date": [
                "2024-01-02T00:00:00Z",
                "2024-01-03T00:00:00Z",
                "2024-01-04T00:00:00Z",
            ],
        }
    )
    filings = pd.DataFrame(
        {
            "cik": [1, 1],
            "accession_number": ["a", "b"],
            "available_at": ["2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
            "sec_event_score": [10.0, 20.0],
            "source_uri": ["sec://a", "sec://b"],
        }
    )
    mapping = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"],
            "cik": [1],
            "valid_from": ["2020-01-01"],
            "valid_to": [None],
            "status": ["resolved"],
        }
    )

    result = pit_features(signals, filings, mapping)
    assert pd.isna(result.loc[0, "sec_event_score"])
    assert result.loc[1, "sec_event_score"] == 10.0
    assert result.loc[2, "sec_event_score"] == 20.0
    assert result.loc[1, "sec_source_uri"] == "sec://a"


def test_ambiguous_ticker_mapping_is_excluded_from_pit_join():
    signals = pd.DataFrame(
        {"numerai_ticker": ["AAA US"], "date": ["2024-01-04T00:00:00Z"]}
    )
    mapping = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US", "AAA US"],
            "cik": [1, 2],
            "valid_from": ["2020-01-01", "2020-01-01"],
            "valid_to": [None, None],
            "status": ["resolved", "resolved"],
        }
    )
    filings = pd.DataFrame(
        {
            "cik": [1, 2],
            "accession_number": ["a", "b"],
            "available_at": ["2024-01-02T00:00:00Z"] * 2,
            "sec_event_score": [10.0, 20.0],
        }
    )

    result = pit_features(signals, filings, mapping)
    assert pd.isna(result.loc[0, "sec_event_score"])


def test_unresolved_mapping_status_does_not_enter_join():
    signals = pd.DataFrame(
        {"numerai_ticker": ["AAA US"], "date": ["2024-01-04T00:00:00Z"]}
    )
    mapping = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"],
            "cik": [1],
            "valid_from": ["2020-01-01"],
            "valid_to": [None],
            "status": ["ambiguous"],
        }
    )
    filings = pd.DataFrame(
        {
            "cik": [1],
            "accession_number": ["a"],
            "available_at": ["2024-01-02T00:00:00Z"],
            "sec_event_score": [10.0],
        }
    )

    result = pit_features(signals, filings, mapping)
    assert pd.isna(result.loc[0, "sec_event_score"])


def test_filing_document_features_keep_content_hash_and_8k_item_202(tmp_path):
    document = tmp_path / "release.htm"
    document.write_text(
        "<html><body><p>Revenue and outlook guidance improved. Risk remains.</p></body></html>",
        encoding="utf-8",
    )
    metadata = normalize_metadata(
        pd.DataFrame(
            [
                {
                    "cik": 1,
                    "accessionNumber": "0000000001-24-000001",
                    "form": "8-K",
                    "items": "2.02",
                    "acceptanceDateTime": "2024-02-01T12:00:00Z",
                    "document_path": str(document),
                }
            ]
        )
    )
    features = filing_features(metadata)
    row = features.iloc[0]
    assert row["sec_event_8k"] == 1.0
    assert row["sec_item_2_02"] == 1.0
    assert row["sec_guidance_mentions"] == 2.0
    assert len(row["document_sha256"]) == 64
    assert row["source_uri"].endswith("0000000001-24-000001-index.htm")


def test_hash_and_manifest_are_deterministic_and_record_inputs(tmp_path):
    left = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    right = pd.DataFrame({"b": ["y", "x"], "a": [2, 1]})
    assert hash_dataframe(left) == hash_dataframe(right)

    source = tmp_path / "filings.jsonl"
    source.write_text('{"accession_number":"x"}\n', encoding="utf-8")
    manifest = manifest_for_paths(
        [source], command="test", code_version="v1", license_record="public SEC", root=tmp_path
    )
    assert manifest["source_files"][0]["sha256"]
    assert manifest["provenance"]["point_in_time_rule"] == "available_at < prediction_date"
    assert manifest["provenance"]["network_access"] is False


def test_metadata_requires_accession_and_cik():
    with pytest.raises(ValueError, match="contain cik"):
        normalize_metadata(pd.DataFrame([{"form": "8-K"}]))
    with pytest.raises(ValueError, match="accession"):
        normalize_metadata(pd.DataFrame([{"cik": 1, "form": "8-K"}]))
