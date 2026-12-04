from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from competition.sec_support_contract import build_contract, load_support, write_contract


def _write_support(path: Path) -> None:
    frame = pd.DataFrame(
        {
            "id": ["2020-01-03:AAA US", "2020-01-10:AAA US", "2020-01-03:BBB JP"],
            "date": ["2020-01-03", "2020-01-10", "2020-01-03"],
            "era": ["100", "101", "100"],
        }
    )
    frame.to_parquet(path, index=False)


def _write_facts(root: Path, cik: str, *, uri: str | None = None, schema: bool = True) -> Path:
    path = root / f"CIK{cik}.json"
    payload = {"entityName": "Example", "facts": {"us-gaap": {}}} if schema else {"entityName": "Example"}
    body = json.dumps(payload, sort_keys=True).encode()
    path.write_bytes(body)
    sidecar = {
        "source_uri": uri or f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
        "status_code": 200,
        "sha256": hashlib.sha256(body).hexdigest(),
        "first_seen_at": "2020-01-01T00:00:00Z",
    }
    path.with_suffix(path.suffix + ".provenance.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return path


def _write_mapping(root: Path, evidence: Path) -> Path:
    evidence.write_text("reviewed source\n", encoding="utf-8")
    mapping = pd.DataFrame(
        {
            "mapping_id": ["m-aaa"],
            "numerai_ticker": ["AAA US"],
            "cik": ["123456"],
            "valid_from": ["2019-01-01T00:00:00Z"],
            "valid_to": ["2021-01-01T00:00:00Z"],
            "public_at": ["2019-01-02T00:00:00Z"],
            "source_path": [evidence.name],
            "source_sha256": [hashlib.sha256(evidence.read_bytes()).hexdigest()],
        }
    )
    path = root / "mapping.csv"
    mapping.to_csv(path, index=False)
    return path


def test_load_support_validates_and_deduplicates(tmp_path: Path) -> None:
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    _write_support(first)
    pd.read_parquet(first).iloc[[0]].to_parquet(second, index=False)
    support, sources = load_support([first, second])
    assert len(support) == 3
    assert support.numerai_ticker.nunique() == 2
    assert len(sources) == 2
    assert set(support.market) == {"US", "JP"}


def test_build_contract_without_inputs_is_explicitly_blocked(tmp_path: Path) -> None:
    support_path = tmp_path / "support.parquet"
    _write_support(support_path)
    summary, ticker = build_contract([support_path])
    assert summary["decision"] == "SEC_SUPPORT_INCOMPLETE"
    assert summary["mapping"]["status"] == "MAPPING_ARTIFACT_MISSING"
    assert set(ticker.gap_reason) == {"no_verified_historical_mapping"}
    assert summary["labels_read"] is False
    assert summary["model_training_performed"] is False


def test_valid_mapping_and_companyfacts_only_cover_mapped_rows(tmp_path: Path) -> None:
    support_path = tmp_path / "support.parquet"
    _write_support(support_path)
    evidence = tmp_path / "evidence.txt"
    mapping_path = _write_mapping(tmp_path, evidence)
    facts_dir = tmp_path / "facts"
    facts_dir.mkdir()
    _write_facts(facts_dir, "0000123456")
    summary, ticker = build_contract([support_path], mapping_path=mapping_path, evidence_root=tmp_path, companyfacts_dir=facts_dir)
    assert summary["mapping"]["status"] == "MAPPING_ARTIFACT_VALIDATED"
    assert summary["companyfacts"]["verified_files"] == 1
    rows = ticker.set_index("numerai_ticker")
    assert rows.loc["AAA US", "gap_reason"] == "support_ready_for_feature_contract"
    assert rows.loc["BBB JP", "gap_reason"] == "no_verified_historical_mapping"
    assert summary["decision"] == "SEC_RAW_SUPPORT_READY_FEATURE_BUILD_PENDING"


def test_invalid_mapping_is_not_silently_accepted(tmp_path: Path) -> None:
    support_path = tmp_path / "support.parquet"
    _write_support(support_path)
    mapping = pd.DataFrame(
        {
            "mapping_id": ["bad"],
            "numerai_ticker": ["AAA US"],
            "cik": ["123456"],
            "valid_from": ["2020-01-01"],
            "valid_to": ["2021-01-01"],
            "public_at": ["2019-01-01"],
            "source_path": ["missing.txt"],
            "source_sha256": ["0" * 64],
        }
    )
    mapping_path = tmp_path / "bad.csv"
    mapping.to_csv(mapping_path, index=False)
    summary, ticker = build_contract([support_path], mapping_path=mapping_path, evidence_root=tmp_path)
    assert summary["mapping"]["status"] == "MAPPING_ARTIFACT_INVALID"
    assert set(ticker.mapping_status) == {"MAPPING_ARTIFACT_INVALID", "unmapped_no_mapping_artifact"} or set(ticker.mapping_status) == {"MAPPING_ARTIFACT_INVALID"}


def test_write_contract_refuses_overwrite(tmp_path: Path) -> None:
    support_path = tmp_path / "support.parquet"
    _write_support(support_path)
    summary, ticker = build_contract([support_path])
    write_contract(summary, ticker, tmp_path / "out")
    with pytest.raises(FileExistsError):
        write_contract(summary, ticker, tmp_path / "out")


def test_current_sec_census_is_candidate_only(tmp_path: Path) -> None:
    support_path = tmp_path / "support.parquet"
    _write_support(support_path)
    census_path = tmp_path / "company_tickers.json"
    census_path.write_text(
        json.dumps(
            {
                "0": {"cik_str": 123456, "ticker": "AAA", "title": "Example"},
                "1": {"cik_str": 123456, "ticker": "AAA", "title": "Example"},
            }
        ),
        encoding="utf-8",
    )
    summary, ticker = build_contract([support_path], current_tickers_path=census_path)
    row = ticker.set_index("numerai_ticker").loc["AAA US"]
    assert row.current_sec_cik == "0000123456"
    assert row.current_sec_candidate_status == "current_listing_candidate_not_historical"
    assert summary["current_ticker_census"]["historical_mapping_eligible"] is False
    assert summary["decision"] == "SEC_SUPPORT_INCOMPLETE"


def test_current_sec_census_does_not_cross_market_suffixes(tmp_path: Path) -> None:
    support_path = tmp_path / "support.parquet"
    pd.DataFrame(
        {
            "id": ["2020-01-03:AA GB", "2020-01-03:AA US"],
            "date": ["2020-01-03", "2020-01-03"],
            "era": ["100", "100"],
        }
    ).to_parquet(support_path, index=False)
    census_path = tmp_path / "company_tickers.json"
    census_path.write_text(json.dumps({"0": {"cik_str": 123456, "ticker": "AA", "title": "Example"}}), encoding="utf-8")
    _, ticker = build_contract([support_path], current_tickers_path=census_path)
    rows = ticker.set_index("numerai_ticker")
    assert pd.isna(rows.loc["AA GB", "current_sec_cik"])
    assert rows.loc["AA GB", "current_sec_candidate_status"] == "non_us_market_not_sec_candidate"
    assert rows.loc["AA US", "current_sec_cik"] == "0000123456"
