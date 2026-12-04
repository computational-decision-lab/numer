from __future__ import annotations

import pandas as pd

from competition.match_sec_xbrl_versions import match_versions


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    facts = pd.DataFrame({
        "cik": [1, 1], "accession": ["a", "b"], "concept": ["Revenues", "Revenues"], "namespace": ["us-gaap", "us-gaap"],
        "unit": ["USD", "USD"], "value": [100.0, 200.0], "start": ["2023-01-01", "2023-01-01"],
        "end": ["2023-03-31", "2023-03-31"], "filing_document_path": ["x", "y"],
        "filing_document_sha256": ["a" * 64, "b" * 64], "version_verified": [False, False],
    })
    tuples = pd.DataFrame({
        "cik": [1], "accession": ["a"], "concept": ["us-gaap:Revenues"], "concept_namespace_uri": ["http://fasb.org/us-gaap/2023"], "unit": ["iso4217:USD"],
        "value": [100.0], "period_start": ["2023-01-01"], "period_end": ["2023-03-31"],
        "issuer_matches_filing_cik": [True], "dimensions_json": ["[]"], "bytes_hash_ok": [True],
        "parser_version": ["parser"], "context_id": ["c1"], "bytes_sha256": ["a" * 64],
    })
    return facts, tuples


def test_exact_tuple_match_verifies_only_matching_accession() -> None:
    out, report = match_versions(*_inputs())
    assert report["facts_exact_tuple_verified"] == 1
    assert out.loc[out.accession.eq("a"), "version_verified"].item() is True
    assert out.loc[out.accession.eq("b"), "version_verified"].item() is False
    assert out.loc[out.accession.eq("a"), "version_verification_status"].item() == "verified_against_inline_tuple"


def test_issuer_or_dimension_gate_blocks_match() -> None:
    facts, tuples = _inputs()
    tuples.loc[0, "issuer_matches_filing_cik"] = False
    out, report = match_versions(facts, tuples)
    assert report["facts_exact_tuple_verified"] == 0
    assert not out.version_verified.any()
