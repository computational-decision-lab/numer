from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from competition.xbrl_tuple_audit import PARSER_VERSION, _parse_document, audit_documents, write_outputs


def _inline_document(path: Path) -> str:
    path.write_text(
        """<html xmlns:ix=\"http://www.xbrl.org/2013/inlineXBRL\" xmlns:xbrli=\"http://www.xbrl.org/2003/instance\" xmlns:us-gaap=\"http://fasb.org/us-gaap/2023\">
        <ix:header><xbrli:context id=\"c1\"><xbrli:entity><xbrli:identifier scheme=\"http://www.sec.gov/CIK\">0000000001</xbrli:identifier></xbrli:entity><xbrli:period><xbrli:startDate>2023-01-01</xbrli:startDate><xbrli:endDate>2023-03-31</xbrli:endDate></xbrli:period></xbrli:context><xbrli:unit id=\"usd\"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit></ix:header>
        <body><ix:nonFraction name=\"us-gaap:Revenues\" contextRef=\"c1\" unitRef=\"usd\" scale=\"3\">1,234</ix:nonFraction><ix:nonnumeric name=\"dei:EntityRegistrantName\" contextRef=\"c1\">Example Inc.</ix:nonnumeric></body></html>""",
        encoding="utf-8",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_parse_inline_document_records_lineage(tmp_path: Path) -> None:
    document = tmp_path / "filing.htm"
    digest = _inline_document(document)
    rows, status = _parse_document(document, declared_hash=digest, cik="1", accession="0000000001-23-000001", inline_declared=True)
    assert status["parse_status"] == "parsed_inline_bytes_only"
    revenue = next(row for row in rows if row["revenue_concept"])
    assert revenue["concept"] == "us-gaap:Revenues"
    assert revenue["unit"] == "iso4217:USD"
    assert revenue["period_start"] == "2023-01-01"
    assert revenue["period_end"] == "2023-03-31"
    assert revenue["issuer_identifier"] == "0000000001"
    assert revenue["value"] == 1234000.0
    assert revenue["bytes_sha256"] == digest
    assert revenue["parser_version"] == PARSER_VERSION
    assert revenue["version_verified"] is False


def test_non_inline_document_is_blocked(tmp_path: Path) -> None:
    document = tmp_path / "filing.htm"
    digest = _inline_document(document)
    rows, status = _parse_document(document, declared_hash=digest, cik="1", accession="a", inline_declared=False)
    assert rows == []
    assert status["parse_status"] == "blocked_non_inline_xbrl"
    assert status["detected_ix_fact_count"] == 2


def test_audit_outputs_are_writable(tmp_path: Path) -> None:
    document = tmp_path / "filing.htm"
    digest = _inline_document(document)
    facts = pd.DataFrame({"cik": [1], "accession": ["0000000001-23-000001"], "filing_document_path": [str(document)], "filing_document_sha256": [digest]})
    filings = pd.DataFrame({"cik": [1], "accessionNumber": ["0000000001-23-000001"], "isInlineXBRL": [1], "document_path": [str(document)]})
    facts_path = tmp_path / "facts.parquet"; filings_path = tmp_path / "filings.jsonl"
    facts.to_parquet(facts_path, index=False); filings.to_json(filings_path, orient="records", lines=True)
    parsed, documents, summary = audit_documents(facts_path, filings_path, raw_root=tmp_path)
    assert len(parsed) == 2
    assert documents.iloc[0].parse_status == "parsed_inline_bytes_only"
    paths = write_outputs(parsed, documents, summary, tmp_path / "out", overwrite=True)
    assert Path(paths["facts"]).is_file()
    assert json.loads(Path(paths["summary"]).read_text())["inline_fact_rows"] == 2
