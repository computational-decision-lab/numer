import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import (
    _read_companyfacts_dir,
    extract_historical_mapping_evidence,
    hash_dataframe,
    main,
    manifest_for_paths,
    normalize_metadata,
    pit_features,
    sha256_file,
)


def test_normalize_metadata_uses_explicit_pit_fallback_and_sec_aliases():
    raw = pd.DataFrame(
        [
            {
                "cik": 1234,
                "accessionNumber": "0000001234-26-000001",
                "form": "8-K",
                "filingDate": "2026-10-01",
                "acceptanceDateTime": "2026-10-01T20:00:00Z",
                "items": "2.02",
            }
        ]
    )

    normalized = normalize_metadata(raw)

    assert normalized.loc[0, "cik"] == "0000001234"
    assert normalized.loc[0, "availability_source"] == "acceptance_plus_24h"
    assert normalized.loc[0, "available_at"] == pd.Timestamp("2026-10-02T20:00:00Z")
    assert normalized.loc[0, "source_uri"].endswith("0000001234-26-000001-index.htm")


def test_normalize_metadata_parses_epoch_milliseconds_without_1970_drift():
    raw = pd.DataFrame(
        [
            {
                "cik": 1234,
                "accessionNumber": "0000001234-19-000001",
                "form": "8-K",
                "filingDate": "2019-10-31",
                "acceptanceDateTime": 1572559956000,
                "conservative_available_at": 1572646356000,
            }
        ]
    )
    normalized = normalize_metadata(raw)
    assert normalized.loc[0, "acceptance_datetime"] == pd.Timestamp("2019-10-31T22:12:36Z")
    assert normalized.loc[0, "available_at"] == pd.Timestamp("2019-11-01T22:12:36Z")


def test_pit_join_excludes_same_day_and_future_filings_and_keeps_latest_visible():
    signals = pd.DataFrame(
        {
            "numerai_ticker": ["ABC US", "ABC US", "ABC US"],
            "date": ["2026-01-10", "2026-01-11", "2026-01-11T08:00:00Z"],
        }
    )
    filings = pd.DataFrame(
        {
            "cik": ["0000000001", "0000000001", "0000000001"],
            "accession_number": ["old", "same-day", "future"],
            "available_at": [
                "2026-01-09T23:00:00Z",
                "2026-01-10T00:00:00Z",
                "2026-01-11T12:00:00Z",
            ],
            "sec_event_8k": [1.0, 2.0, 3.0],
        }
    )
    mapping = pd.DataFrame(
        {"numerai_ticker": ["ABC US"], "cik": [1], "valid_from": ["2020-01-01"]}
    )

    result = pit_features(signals, filings, mapping)

    assert result["sec_event_8k"].tolist()[:2] == [1.0, 2.0]
    assert result.loc[2, "sec_event_8k"] == 2.0
    assert result.loc[0, "sec_accession_number"] == "old"


def test_ambiguous_historical_mapping_is_not_guessed():
    signals = pd.DataFrame({"numerai_ticker": ["ABC US"], "date": ["2026-01-10"]})
    filings = pd.DataFrame(
        {"cik": ["0000000001"], "available_at": ["2026-01-01"], "value": [0.5]}
    )
    mapping = pd.DataFrame(
        {
            "numerai_ticker": ["ABC US", "ABC US"],
            "cik": [1, 2],
            "valid_from": ["2020-01-01", "2020-01-01"],
        }
    )

    result = pit_features(signals, filings, mapping)

    assert pd.isna(result.loc[0, "cik"])
    assert pd.isna(result.loc[0, "sec_value"])


def test_historical_mapping_collects_nested_dei_symbol_and_provenance(tmp_path):
    document = tmp_path / "filing.htm"
    document.write_text(
        '<ix:nonNumeric name="dei:TradingSymbol">AB<span>C</span></ix:nonNumeric>'
        '<ix:nonNumeric name="dei:SecurityExchangeName">NYSE</ix:nonNumeric>',
        encoding="utf-8",
    )
    metadata = pd.DataFrame(
        [
            {
                "cik": 1,
                "accessionNumber": "0000000001-26-000001",
                "acceptanceDateTime": "2026-01-01T12:00:00Z",
                "documentPath": "filing.htm",
                "documentSourceUri": "https://example.test/filing.htm",
            }
        ]
    )
    signals = pd.DataFrame(
        {
            "numerai_ticker": ["ABC US"],
            "composite_figi": ["BBG000ABC123"],
        }
    )

    from pipeline import extract_historical_mapping_evidence

    evidence = extract_historical_mapping_evidence(metadata, signals, tmp_path)

    assert len(evidence) == 1
    row = evidence.iloc[0]
    assert row["numerai_ticker"] == "ABC US"
    assert row["mapping_status"] == "candidate"
    assert row["exchange_evidence"] == '["NYSE"]'
    assert row["evidence_accession_number"] == "0000000001-26-000001"
    assert row["evidence_source_uri"] == "https://example.test/filing.htm"
    assert len(row["evidence_document_sha256"]) == 64
    assert row["composite_figi_crosscheck"] == '["BBG000ABC123"]'


def test_historical_mapping_omits_undated_or_missing_documents(tmp_path):
    document = tmp_path / "filing.htm"
    document.write_text(
        '<ix:nonNumeric name="dei:TradingSymbol">ABC</ix:nonNumeric>',
        encoding="utf-8",
    )
    metadata = pd.DataFrame(
        [
            {"cik": 1, "accessionNumber": "dated", "documentPath": "filing.htm"},
            {
                "cik": 1,
                "accessionNumber": "missing-document",
                "acceptanceDateTime": "2026-01-01T12:00:00Z",
                "documentPath": "missing.htm",
            },
        ]
    )
    signals = pd.DataFrame({"numerai_ticker": ["ABC US"]})

    from pipeline import extract_historical_mapping_evidence

    evidence = extract_historical_mapping_evidence(metadata, signals, tmp_path)

    assert evidence.empty


def test_historical_mapping_marks_shared_symbol_as_ambiguous(tmp_path):
    document = tmp_path / "filing.htm"
    document.write_text(
        '<ix:nonNumeric name="dei:TradingSymbol">ABC</ix:nonNumeric>',
        encoding="utf-8",
    )
    metadata = pd.DataFrame(
        [
            {
                "cik": 1,
                "accessionNumber": "0000000001-26-000001",
                "acceptanceDateTime": "2026-01-01T12:00:00Z",
                "documentPath": "filing.htm",
            }
        ]
    )
    signals = pd.DataFrame({"numerai_ticker": ["ABC US", "ABC GB"]})

    from pipeline import extract_historical_mapping_evidence

    evidence = extract_historical_mapping_evidence(metadata, signals, tmp_path)

    assert evidence["numerai_ticker"].tolist() == ["ABC GB", "ABC US"]
    assert evidence["mapping_status"].tolist() == ["ambiguous", "ambiguous"]


def test_dataframe_hash_is_row_and_column_order_independent():
    left = pd.DataFrame({"b": [2, 1], "a": ["y", "x"]})
    right = pd.DataFrame({"a": ["x", "y"], "b": [1, 2]})

    assert hash_dataframe(left) == hash_dataframe(right)


def test_cli_builds_parquet_and_manifest_with_duplicate_input_hashes(tmp_path):
    metadata = tmp_path / "filings.jsonl"
    row = {
        "cik": 1,
        "accessionNumber": "0000000001-26-000001",
        "form": "8-K",
        "filingDate": "2026-01-01",
        "acceptanceDateTime": "2026-01-01T10:00:00Z",
        "items": "2.02",
    }
    metadata.write_text(pd.Series(row).to_json() + "\n", encoding="utf-8")
    duplicate = tmp_path / "metadata-copy.jsonl"
    duplicate.write_bytes(metadata.read_bytes())
    signals_path = tmp_path / "signals.parquet"
    pd.DataFrame(
        {"numerai_ticker": ["ABC US"], "date": ["2026-01-03"], "signal": [0.2]}
    ).to_parquet(signals_path, index=False)
    mapping_path = tmp_path / "mapping.csv"
    pd.DataFrame(
        {"numerai_ticker": ["ABC US"], "cik": [1], "valid_from": ["2020-01-01"]}
    ).to_csv(mapping_path, index=False)
    output_path = tmp_path / "features.parquet"
    manifest_path = tmp_path / "features.manifest.json"

    assert main(
        [
            "build-features",
            "--metadata",
            str(metadata),
            "--signals",
            str(signals_path),
            "--mapping",
            str(mapping_path),
            "--output",
            str(output_path),
            "--manifest-output",
            str(manifest_path),
        ]
    ) == 0

    built = pd.read_parquet(output_path)
    manifest = pd.read_json(manifest_path, typ="series")
    assert built.loc[0, "sec_event_8k"] == 1.0
    assert built.loc[0, "sec_item_2_02"] == 1.0
    assert "document_sha256" not in built.columns
    assert manifest["feature_version"] == "sec-fundamental-v1"
    assert manifest["model_version"] == "none"
    assert manifest["license_record"]
    duplicate_manifest = manifest_for_paths(
        [metadata, duplicate], command="test", code_version="test", license_record="test"
    )
    assert duplicate_manifest["duplicate_input_hashes"]


def test_cli_mapping_audit_counts_unmapped_and_ambiguous_rows(tmp_path):
    mapping_path = tmp_path / "mapping.csv"
    pd.DataFrame(
        {
            "numerai_ticker": ["ABC US", "ABC US", "NOPE US"],
            "cik": [1, 2, None],
            "status": ["mapped", "mapped", "unmapped"],
        }
    ).to_csv(mapping_path, index=False)
    output_path = tmp_path / "audit.json"

    assert main(["map-audit", "--mapping", str(mapping_path), "--output", str(output_path)]) == 0

    import json

    audit = json.loads(output_path.read_text(encoding="utf-8"))
    assert audit["ambiguous_tickers"] == ["ABC US"]
    assert audit["null_cik_rows"] == 1
    assert audit["unmapped_input_rows"] == 1


def test_historical_mapping_uses_exact_dei_symbol_and_records_provenance_and_figi(tmp_path):
    document = tmp_path / "filing.htm"
    document.write_text(
        "<html><body>"
        '<ix:nonNumeric name="dei:TradingSymbol">abc</ix:nonNumeric>'
        '<ix:nonNumeric name="dei:SecurityExchangeName">Nasdaq</ix:nonNumeric>'
        '<ix:nonNumeric name="dei:Security12bTitle">Common Stock</ix:nonNumeric>'
        "</body></html>",
        encoding="utf-8",
    )
    metadata = pd.DataFrame(
        [
            {
                "cik": 1234,
                "accessionNumber": "0000001234-26-000001",
                "acceptanceDateTime": "2026-10-01T20:00:00Z",
                "document_path": str(document),
                "document_source_uri": "https://www.sec.gov/Archives/edgar/data/1234/filing.htm",
            }
        ]
    )
    signals = pd.DataFrame(
        {
            "numerai_ticker": ["ABC US", "ABCD US"],
            "composite_figi": ["BBG000B9XRY4", "BBG000B9XRY5"],
        }
    )

    result = extract_historical_mapping_evidence(metadata, signals, tmp_path)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["numerai_ticker"] == "ABC US"
    assert row["cik"] == "0000001234"
    assert row["mapping_status"] == "candidate"
    assert row["valid_from"] == pd.Timestamp("2026-10-02T20:00:00Z")
    assert row["evidence_accession_number"] == "0000001234-26-000001"
    assert row["evidence_source_uri"].endswith("filing.htm")
    assert row["evidence_document_sha256"] == sha256_file(document)
    assert json.loads(row["trading_symbols"]) == ["ABC"]
    assert json.loads(row["exchange_evidence"]) == ["Nasdaq"]
    assert json.loads(row["security_title_evidence"]) == ["Common Stock"]
    assert json.loads(row["composite_figi_crosscheck"]) == ["BBG000B9XRY4"]


def test_historical_mapping_skips_missing_document_and_undated_evidence(tmp_path):
    document = tmp_path / "undated.htm"
    document.write_text(
        '<ix:nonNumeric name="dei:TradingSymbol">ABC</ix:nonNumeric>', encoding="utf-8"
    )
    metadata = pd.DataFrame(
        [
            {
                "cik": 1,
                "accession_number": "missing-document",
                "acceptance_datetime": "2026-10-01T20:00:00Z",
                "document_path": str(tmp_path / "absent.htm"),
            },
            {
                "cik": 2,
                "accession_number": "missing-date",
                "document_path": str(document),
            },
        ]
    )
    signals = pd.DataFrame({"numerai_ticker": ["ABC US"]})

    result = extract_historical_mapping_evidence(metadata, signals, tmp_path)

    assert result.empty


def test_historical_mapping_keeps_multiple_exact_signal_matches_ambiguous(tmp_path):
    document = tmp_path / "ambiguous.htm"
    document.write_text(
        '<ix:nonNumeric name="dei:TradingSymbol">ABC</ix:nonNumeric>', encoding="utf-8"
    )
    metadata = pd.DataFrame(
        [
            {
                "cik": 42,
                "accession_number": "0000000042-26-000001",
                "filing_date": "2026-10-01",
                "document_path": str(document),
            }
        ]
    )
    signals = pd.DataFrame({"numerai_ticker": ["ABC US", "ABC CA"]})

    result = extract_historical_mapping_evidence(metadata, signals, tmp_path)

    assert set(result["numerai_ticker"]) == {"ABC US", "ABC CA"}
    assert result["mapping_status"].eq("ambiguous").all()
    assert result["cik"].eq("0000000042").all()


def test_cli_extracts_mapping_evidence_and_writes_manifest(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    document = documents / "filing.htm"
    document.write_text(
        '<ix:nonNumeric name="dei:TradingSymbol">ABC</ix:nonNumeric>', encoding="utf-8"
    )
    metadata_path = tmp_path / "filings.jsonl"
    pd.DataFrame(
        [
            {
                "cik": 1234,
                "accessionNumber": "0000001234-26-000001",
                "acceptanceDateTime": "2026-10-01T20:00:00Z",
                "document_path": "filing.htm",
            }
        ]
    ).to_json(metadata_path, orient="records", lines=True)
    signals_path = tmp_path / "signals.parquet"
    pd.DataFrame({"numerai_ticker": ["ABC US"]}).to_parquet(signals_path, index=False)
    output_path = tmp_path / "mapping.parquet"
    manifest_path = tmp_path / "mapping.manifest.json"

    assert main(
        [
            "extract-mappings",
            "--metadata",
            str(metadata_path),
            "--signals",
            str(signals_path),
            "--documents-dir",
            str(documents),
            "--output",
            str(output_path),
            "--manifest-output",
            str(manifest_path),
        ]
    ) == 0

    output = pd.read_parquet(output_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert output.loc[0, "numerai_ticker"] == "ABC US"
    assert output.loc[0, "mapping_status"] == "candidate"
    assert manifest["command"] == "extract-mappings"
    assert manifest["output_rows"] == 1
    assert manifest["mapping_evidence"]["ambiguous_matches_retained"] is True


def test_companyfacts_reader_uses_provenance_sidecar_without_treating_it_as_facts(tmp_path):
    facts_dir = tmp_path / "companyfacts"
    facts_dir.mkdir()
    facts_path = facts_dir / "CIK0000001234.json"
    facts_path.write_text('{"cik":1234,"facts":{"us-gaap":{"Revenues":{}}}}', encoding="utf-8")
    facts_path.with_suffix(".json.provenance.json").write_text(
        json.dumps(
            {
                "source_uri": "https://data.sec.gov/api/xbrl/companyfacts/CIK0000001234.json",
                "sha256": "a" * 64,
                "first_seen_at": "2026-10-02T12:00:00Z",
                "retrieved_at": "2026-10-02T12:00:01Z",
            }
        ),
        encoding="utf-8",
    )

    result = _read_companyfacts_dir(facts_dir)

    assert list(result) == ["0000001234"]
    assert "facts" in result["0000001234"]
    assert result["0000001234"]["document_sha256"] == "a" * 64
    assert result["0000001234"]["first_seen_at"] == "2026-10-02T12:00:00Z"


def test_unreviewed_mapping_candidates_are_excluded_from_signals_join():
    signals = pd.DataFrame({"numerai_ticker": ["ABC US"], "date": ["2026-10-03"]})
    filings = pd.DataFrame(
        {"cik": ["0000001234"], "available_at": ["2026-10-02"], "value": [1.0]}
    )
    mapping = pd.DataFrame(
        {
            "numerai_ticker": ["ABC US"],
            "cik": ["0000001234"],
            "valid_from": ["2026-10-02"],
            "mapping_status": ["candidate"],
        }
    )

    result = pit_features(signals, filings, mapping)

    assert pd.isna(result.loc[0, "cik"])
    assert pd.isna(result.loc[0, "sec_value"])
