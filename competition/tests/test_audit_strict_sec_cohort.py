from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from competition.audit_strict_sec_cohort import (
    _facts_provenance,
    _load_filing_metadata,
    _verified_submission_filing_metadata,
    audit_mapping_rows,
    build_accession_facts,
    load_sources,
    write_outputs,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mapping_inputs(tmp_path: Path, *, available_at: str = "2020-01-02T12:00:00Z", expected_hash: str | None = None):
    document = tmp_path / "filing.htm"
    document.write_text("synthetic filing bytes", encoding="utf-8")
    digest = _sha256(document)
    accession = "0000001800-20-000001"
    mapping = pd.DataFrame(
        {
            "mapping_id": ["AAA US|accession"],
            "numerai_ticker": ["AAA US"],
            "cik": ["1800"],
            "valid_from": [available_at],
            "valid_to": ["2021-01-01T00:00:00Z"],
            "public_at": [available_at],
            "source_path": [str(document)],
            "source_sha256": [expected_hash or digest],
            "evidence_accession_number": [accession],
        }
    )
    evidence = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"],
            "cik": [1800],
            "valid_from": [available_at],
            "evidence_accession_number": [accession],
            "evidence_document_sha256": [digest],
        }
    )
    filings = pd.DataFrame(
        {
            "cik": [1800],
            "accessionNumber": [accession],
            "acceptanceDateTime": ["2020-01-01T12:00:00Z"],
            "conservative_available_at": [available_at],
            "document_path": [str(document)],
            "document_sha256": [digest],
        }
    )
    support = pd.DataFrame({"numerai_ticker": ["AAA US"], "last_required_date": ["2020-12-31"]})
    return mapping, evidence, filings, support, tmp_path


def test_mapping_document_hash_mismatch_is_blocked(tmp_path: Path) -> None:
    mapping, evidence, filings, support, raw_root = _mapping_inputs(tmp_path, expected_hash="0" * 64)

    audited = audit_mapping_rows(mapping, evidence, filings, support, raw_root)

    assert audited.loc[0, "mapping_document_hash_ok"] == False  # noqa: E712
    assert audited.loc[0, "filing_document_hash_ok"] == False  # noqa: E712
    assert "mapping_document_hash_ok" in audited.loc[0, "row_status"]


def test_companyfacts_sidecar_hash_mismatch_is_blocked(tmp_path: Path) -> None:
    path = tmp_path / "CIK0000001800.json"
    body = json.dumps({"cik": 1800, "entityName": "Example", "facts": {"us-gaap": {}}}).encode()
    path.write_bytes(body)
    path.with_suffix(path.suffix + ".provenance.json").write_text(
        json.dumps(
            {
                "source_uri": "https://data.sec.gov/api/xbrl/companyfacts/CIK0000001800.json",
                "status_code": 200,
                "sha256": "f" * 64,
            }
        ),
        encoding="utf-8",
    )

    status = _facts_provenance(path, "0000001800")

    assert status["schema_ok"]
    assert status["cik_ok"]
    assert not status["hash_ok"]
    assert not status["sidecar_ok"]


def test_companyfacts_accession_without_filing_metadata_is_blocked(tmp_path: Path) -> None:
    facts_root = tmp_path / "facts"
    facts_root.mkdir()
    path = facts_root / "CIK0000001800.json"
    body = json.dumps(
        {
            "cik": 1800,
            "entityName": "Example",
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "val": 100,
                                    "start": "2019-01-01",
                                    "end": "2019-12-31",
                                    "filed": "2020-02-01",
                                    "form": "10-K",
                                    "accn": "0000001800-20-000001",
                                }
                            ]
                        }
                    }
                }
            },
        },
        sort_keys=True,
    ).encode()
    path.write_bytes(body)
    path.with_suffix(path.suffix + ".provenance.json").write_text(
        json.dumps(
            {
                "source_uri": "https://data.sec.gov/api/xbrl/companyfacts/CIK0000001800.json",
                "status_code": 200,
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    provenance, accession_facts = build_accession_facts(facts_root, ["0000001800"], pd.DataFrame(columns=["cik", "accessionNumber"]))

    assert provenance.loc[0, "sidecar_ok"]
    assert len(accession_facts) == 1
    assert accession_facts.loc[0, "pit_lineage_status"] == "blocked_missing_filing_metadata"
    assert pd.isna(accession_facts.loc[0, "available_at"])

    filing_metadata = pd.DataFrame(
        {
            "cik": [1800],
            "accessionNumber": ["0000001800-20-000001"],
            "acceptanceDateTime": ["2020-02-01T12:00:00Z"],
            "conservative_available_at": ["2020-02-02T12:00:00Z"],
            "document_path": [None],
            "document_sha256": [None],
            "metadata_source_uri": ["https://data.sec.gov/submissions/CIK0000001800.json"],
            "source_response_sha256": ["a" * 64],
            "filing_metadata_source_path": ["/cache/submissions.json"],
            "metadata_provenance_verified": [True],
        }
    )
    _, joined = build_accession_facts(facts_root, ["0000001800"], filing_metadata)
    assert joined.loc[0, "pit_lineage_status"] == "acceptance_metadata_joined"
    assert joined.loc[0, "metadata_provenance_verified"]
    assert joined.loc[0, "filing_metadata_source_path"] == "/cache/submissions.json"
    assert joined.loc[0, "filing_source_uri"] == "https://data.sec.gov/submissions/CIK0000001800.json"


def test_mapping_requires_exact_acceptance_plus_24_hours(tmp_path: Path) -> None:
    mapping, evidence, filings, support, raw_root = _mapping_inputs(
        tmp_path,
        available_at="2020-01-02T11:59:59Z",
    )
    evidence.loc[0, "valid_from"] = "2020-01-02T11:59:59Z"

    audited = audit_mapping_rows(mapping, evidence, filings, support, raw_root)

    assert not audited.loc[0, "available_is_acceptance_plus_24h"]
    assert audited.loc[0, "filing_metadata_match"]
    assert "available_is_acceptance_plus_24h" in audited.loc[0, "row_status"]


def test_empty_accession_facts_are_writable(tmp_path: Path) -> None:
    empty = pd.DataFrame()
    paths = write_outputs(
        {
            "decision": "STRICT_RAW_AUDIT_COMPLETE_FEATURE_BUILD_BLOCKED",
            "mapping_rows": 0,
            "mapping_rows_verified": 0,
            "mapping_rows_blocked": 0,
            "mapping_tickers": 0,
            "mapping_ciks": 0,
            "facts_ciks": 0,
            "facts_provenance_complete": 0,
            "accession_fact_rows": 0,
            "accession_fact_keys": 0,
            "accession_keys_with_filing_metadata": 0,
            "accession_keys_blocked_missing_filing_metadata": 0,
            "fact_rows_blocked_missing_filing_metadata": 0,
            "filing_metadata_filing_date_range": [],
            "blocked_companyfacts_filed_date_range": [],
            "blocked_accessions_by_form": {},
            "gates": {},
            "blockers": [],
        },
        empty,
        empty,
        empty,
        tmp_path / "outputs",
    )

    assert Path(paths["accession_facts"]).is_file()
    assert pd.read_parquet(paths["accession_facts"]).empty
    summary = json.loads(Path(paths["summary"]).read_text(encoding="utf-8"))
    assert "summary" not in summary["sha256"]
    for artifact, digest in summary["sha256"].items():
        assert _sha256(Path(paths[artifact])) == digest


def test_submission_cache_requires_verified_response_hash(tmp_path: Path) -> None:
    root = tmp_path / "submissions" / "CIK0000001800"
    raw = root / "raw"
    raw.mkdir(parents=True)
    response = raw / "CIK0000001800-submissions-001.json"
    response.write_text(
        json.dumps(
            {
                "accessionNumber": ["0000001800-20-000001"],
                "form": ["10-Q"],
                "filingDate": ["2020-01-01"],
                "reportDate": ["2019-09-30"],
                "acceptanceDateTime": ["2020-01-01T12:00:00Z"],
            }
        ),
        encoding="utf-8",
    )
    digest = _sha256(response)
    response.with_suffix(response.suffix + ".provenance.json").write_text(
        json.dumps({
            "source_uri": "https://data.sec.gov/submissions/CIK0000001800-submissions-001.json",
            "status_code": 200,
            "sha256": digest,
        }),
        encoding="utf-8",
    )
    accepted = _verified_submission_filing_metadata(tmp_path / "submissions")
    assert len(accepted) == 1
    assert bool(accepted.iloc[0]["metadata_provenance_verified"])
    assert accepted.iloc[0]["acceptanceDateTime"] == "2020-01-01T12:00:00Z"
    assert accepted.iloc[0]["conservative_available_at"] == "2020-01-02T12:00:00Z"

    sidecar = response.with_suffix(response.suffix + ".provenance.json")
    provenance = json.loads(sidecar.read_text(encoding="utf-8"))
    provenance["sha256"] = "0" * 64
    sidecar.write_text(json.dumps(provenance), encoding="utf-8")
    assert _verified_submission_filing_metadata(tmp_path / "submissions").empty


def test_load_sources_keeps_submission_provenance_and_document_bytes(tmp_path: Path) -> None:
    accession = "0000001800-20-000003"
    raw_root = tmp_path / "annual"
    raw_root.mkdir()
    pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"],
            "cik": [1800],
            "valid_from": ["2020-01-02T12:00:00Z"],
            "evidence_accession_number": ["0000001800-20-000001"],
            "evidence_document_sha256": ["a" * 64],
        }
    ).to_parquet(raw_root / "dei-annual-evidence.parquet", index=False)
    mapping = tmp_path / "mapping.parquet"
    pd.DataFrame(
        {
            "mapping_id": ["AAA US|accession"],
            "numerai_ticker": ["AAA US"],
            "cik": ["1800"],
            "valid_from": ["2020-01-02T12:00:00Z"],
            "valid_to": ["2021-01-01T00:00:00Z"],
            "public_at": ["2020-01-02T12:00:00Z"],
            "source_path": ["evidence.htm"],
            "source_sha256": ["a" * 64],
            "evidence_accession_number": ["0000001800-20-000001"],
        }
    ).to_parquet(mapping, index=False)
    support = tmp_path / "support.csv"
    pd.DataFrame({"numerai_ticker": ["AAA US"], "last_required_date": ["2020-12-31"]}).to_csv(support, index=False)
    filing_index = tmp_path / "all-filings.jsonl"
    filing_index.write_text(
        json.dumps(
            {
                "cik": 1800,
                "accessionNumber": accession,
                "form": "10-K",
                "filingDate": "2020-02-01",
                "reportDate": "2019-12-31",
                "acceptanceDateTime": "2020-02-01T12:00:00Z",
                "conservative_available_at": "2020-02-02T12:00:00Z",
                "document_path": None,
                "document_sha256": None,
            }
        ) + "\n",
        encoding="utf-8",
    )
    document_index = tmp_path / "annual-filings.jsonl"
    document_index.write_text(
        json.dumps(
            {
                "cik": 1800,
                "accessionNumber": accession,
                "form": "10-K",
                "filingDate": "2020-02-01",
                "reportDate": "2019-12-31",
                "acceptanceDateTime": "2020-02-01T12:00:00Z",
                "conservative_available_at": "2020-02-02T12:00:00Z",
                "document_path": "filing.htm",
                "document_sha256": "b" * 64,
            }
        ) + "\n",
        encoding="utf-8",
    )
    submissions_root = tmp_path / "submissions"
    raw = submissions_root / "CIK0000001800" / "raw"
    raw.mkdir(parents=True)
    response = raw / "CIK0000001800.json"
    response.write_text(
        json.dumps(
            {
                "filings": {
                    "recent": {
                        "accessionNumber": [accession],
                        "form": ["10-K"],
                        "filingDate": ["2020-02-01"],
                        "reportDate": ["2019-12-31"],
                        "acceptanceDateTime": ["2020-02-01T12:00:00Z"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    digest = _sha256(response)
    response.with_suffix(response.suffix + ".provenance.json").write_text(
        json.dumps(
            {
                "source_uri": "https://data.sec.gov/submissions/CIK0000001800.json",
                "status_code": 200,
                "sha256": digest,
            }
        ),
        encoding="utf-8",
    )

    _, _, filings, _ = load_sources(
        raw_root,
        mapping,
        support,
        (filing_index, document_index),
        submissions_root,
    )
    row = filings.loc[filings.accessionNumber.eq(accession)].iloc[0]
    assert row["metadata_provenance_verified"]
    assert row["document_path"] == "filing.htm"
    assert row["document_sha256"] == "b" * 64


def test_metadata_index_prefers_document_bearing_annual_row(tmp_path: Path) -> None:
    metadata = tmp_path / "all.jsonl"
    metadata.write_text(
        json.dumps({
            "cik": 1800,
            "accessionNumber": "0000001800-20-000002",
            "form": "10-K",
            "acceptanceDateTime": "2021-02-01T12:00:00Z",
            "conservative_available_at": "2021-02-02T12:00:00Z",
            "document_path": None,
            "document_sha256": None,
        }) + "\n",
        encoding="utf-8",
    )
    annual = tmp_path / "annual.jsonl"
    annual.write_text(
        json.dumps({
            "cik": 1800,
            "accessionNumber": "0000001800-20-000002",
            "form": "10-K",
            "acceptanceDateTime": "2021-02-01T12:00:00Z",
            "conservative_available_at": "2021-02-02T12:00:00Z",
            "document_path": "annual.htm",
            "document_sha256": "a" * 64,
        }) + "\n",
        encoding="utf-8",
    )
    result = _load_filing_metadata((metadata, annual))
    assert len(result) == 1
    assert result.iloc[0]["document_path"] == "annual.htm"
