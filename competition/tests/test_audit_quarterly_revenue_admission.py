from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_PATH = Path(__file__).resolve().parents[1] / "audit_quarterly_revenue_admission.py"
SPEC = importlib.util.spec_from_file_location("quarterly_admission", MODULE_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(AUDIT)


def _fact(tmp_path: Path, accession: str, concept: str, start: str, end: str, value: int, accepted: str) -> dict:
    document = tmp_path / f"{accession}.htm"
    document.write_bytes(f"{accession}:{concept}:{start}:{end}:{value}".encode())
    digest = hashlib.sha256(document.read_bytes()).hexdigest()
    return {
        "cik": "0000000001", "accession": accession, "concept": concept, "unit": "USD",
        "value": value, "start": start, "end": end, "form": "10-K",
        "acceptance_datetime": accepted, "available_at": (pd.Timestamp(accepted) + pd.Timedelta(hours=24)).isoformat(),
        "filing_document_path": str(document), "filing_document_sha256": digest,
        "filing_source_uri": f"https://www.sec.gov/Archives/{accession}.htm",
        "version_verification_status": "verified_against_inline_tuple", "version_verified": True,
        "filing_metadata_present": True, "metadata_provenance_verified": True,
        "verified_tuple_context_id": f"ctx-{accession}-{start}", "exact_tuple_match": True,
    }


def _tuple(row: dict) -> dict:
    return {
        "cik": row["cik"], "accession": row["accession"],
        "fact_type": "nonfraction", "concept": f"us-gaap:{row['concept']}",
        "concept_namespace_uri": "http://fasb.org/us-gaap/2024", "unit": "iso4217:USD",
        "value": row["value"], "period_kind": "duration", "period_start": row["start"],
        "period_end": row["end"], "context_id": row["verified_tuple_context_id"],
        "dimensions_json": "[]", "issuer_matches_filing_cik": True, "bytes_hash_ok": True,
        "parse_status": "parsed_inline_bytes_only", "value_is_nil": False,
        "bytes_sha256": row["filing_document_sha256"],
    }


def _inputs(tmp_path: Path, *, prior_acceptance="2022-05-01T12:00:00Z", current_concept="Revenues"):
    rows = [
        _fact(tmp_path, "prior", "Revenues", "2022-01-01", "2022-03-31", 100, prior_acceptance),
        _fact(tmp_path, "current", current_concept, "2023-01-01", "2023-03-31", 125, "2023-05-01T12:00:00Z"),
    ]
    return pd.DataFrame(rows), pd.DataFrame([_tuple(row) for row in rows])


def test_pair_is_shadow_only_and_uses_verified_tuple_lineage(tmp_path):
    facts, tuples = _inputs(tmp_path)
    pairs, report = AUDIT.build_shadow_pairs(facts, tuples)
    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row.feature_value == 0.25
    assert row.current_accession == "current"
    assert row.prior_accession == "prior"
    assert row.shadow_only
    assert not row.selection_eligible
    assert not row.production_eligible
    assert row.calendar_gate == "blocked_unverified"
    assert report["quarterly_feature_ready"] is False


def test_prior_amendment_after_current_cutoff_is_not_used(tmp_path):
    facts, tuples = _inputs(tmp_path)
    amendment = _fact(tmp_path, "prior-amendment", "Revenues", "2022-01-01", "2022-03-31", 50, "2023-06-01T12:00:00Z")
    facts = pd.concat([facts, pd.DataFrame([amendment])], ignore_index=True)
    tuples = pd.concat([tuples, pd.DataFrame([_tuple(amendment)])], ignore_index=True)
    pairs, _ = AUDIT.build_shadow_pairs(facts, tuples)
    current = pairs[pairs.current_accession.eq("current")].iloc[0]
    assert current.prior_accession == "prior"
    assert current.feature_value == 0.25


def test_prefers_canonical_revenue_concept_without_duplicate_period(tmp_path):
    rows = [
        _fact(tmp_path, "p-rev", "Revenues", "2022-01-01", "2022-03-31", 100, "2022-05-01T12:00:00Z"),
        _fact(tmp_path, "p-contract", "RevenueFromContractWithCustomerExcludingAssessedTax", "2022-01-01", "2022-03-31", 100, "2022-05-01T12:00:00Z"),
        _fact(tmp_path, "c-rev", "Revenues", "2023-01-01", "2023-03-31", 130, "2023-05-01T12:00:00Z"),
        _fact(tmp_path, "c-contract", "RevenueFromContractWithCustomerExcludingAssessedTax", "2023-01-01", "2023-03-31", 120, "2023-05-01T12:00:00Z"),
    ]
    pairs, _ = AUDIT.build_shadow_pairs(pd.DataFrame(rows), pd.DataFrame([_tuple(row) for row in rows]))
    assert len(pairs) == 1
    assert pairs.iloc[0].concept == "Revenues"
    assert np.isclose(pairs.iloc[0].feature_value, 0.3)


def test_historical_mapping_interval_is_required(tmp_path):
    facts, tuples = _inputs(tmp_path)
    pairs, _ = AUDIT.build_shadow_pairs(facts, tuples)
    mapping = pd.DataFrame([{
        "cik": "0000000001", "numerai_ticker": "AAA US", "valid_from": "2023-05-02T12:00:00Z",
        "valid_to": "2024-05-02T12:00:00Z", "public_at": "2023-05-02T12:00:00Z",
        "mapping_id": "m1", "source_sha256": "a" * 64,
        "evidence_accession_number": "map-1", "evidence_source_uri": "https://www.sec.gov/map",
        "evidence_acceptance_datetime": "2023-05-01T12:00:00Z",
    }])
    attached, summary = AUDIT.attach_historical_mapping(pairs, mapping)
    assert attached.iloc[0].numerai_ticker == "AAA US"
    assert attached.iloc[0].mapping_status == "verified_historical"
    assert summary["pair_rows_with_mapping"] == 1


def test_missing_mapping_interval_preserves_candidate_as_unmapped(tmp_path):
    facts, tuples = _inputs(tmp_path)
    pairs, _ = AUDIT.build_shadow_pairs(facts, tuples)
    mapping = pd.DataFrame([{
        "cik": "0000000001", "numerai_ticker": "AAA US", "valid_from": "2024-01-01T00:00:00Z",
        "valid_to": None, "public_at": "2024-01-01T00:00:00Z", "mapping_id": "future",
        "source_sha256": "a" * 64, "evidence_accession_number": "map-1",
        "evidence_source_uri": "https://www.sec.gov/map", "evidence_acceptance_datetime": "2023-12-31T00:00:00Z",
    }])
    attached, summary = AUDIT.attach_historical_mapping(pairs, mapping)
    assert len(attached) == 1
    assert pd.isna(attached.iloc[0].numerai_ticker)
    assert attached.iloc[0].mapping_status == "unmapped_mapping_interval"
    assert summary["unmapped_pair_rows"] == 1


def test_fully_filtered_rows_return_empty_without_crash(tmp_path):
    facts, tuples = _inputs(tmp_path)
    facts["version_verified"] = False
    pairs, report = AUDIT.build_shadow_pairs(facts, tuples)
    assert pairs.empty
    assert report["candidate_pairs"] == 0


def test_available_at_must_not_precede_acceptance_plus_delay(tmp_path):
    facts, tuples = _inputs(tmp_path)
    facts.loc[facts.accession.eq("current"), "available_at"] = "2023-05-02T11:59:59Z"
    pairs, _ = AUDIT.build_shadow_pairs(facts, tuples)
    assert pairs.empty
