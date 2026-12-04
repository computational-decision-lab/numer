"""Verify the strict identity gate feeds the opt-in SEC revenue helper directly."""

import hashlib
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from competition.sec_mapping_contract import apply_mapping


MODULE = Path(__file__).resolve().parents[2] / "example-scripts/signals/sec_fundamental/quarterly_revenue_v2.py"
SPEC = importlib.util.spec_from_file_location("sec_quarterly_revenue_integration", MODULE)
assert SPEC is not None and SPEC.loader is not None
REVENUE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REVENUE)


def test_verified_mapping_to_revenue_preserves_global_support(tmp_path):
    evidence = tmp_path / "mapping.txt"
    evidence.write_text("Synthetic historical identity evidence, not a real filing.")
    mapping = pd.DataFrame([{
        "mapping_id": "verified-a", "numerai_ticker": "AAA US", "cik": "1",
        "valid_from": "2020-01-01", "valid_to": "2024-01-01", "public_at": "2020-01-01",
        "source_path": str(evidence), "source_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
    }])
    observations = pd.DataFrame({
        "id": ["2023-05-03:AAA US", "2023-05-03:UNKNOWN JP"],
        "numerai_ticker": ["AAA US", "UNKNOWN JP"], "date": ["2023-05-03"]*2,
        "prediction_timestamp": ["2023-05-03T12:00:00Z"]*2,
    },index=[42,9])
    mapped = apply_mapping(observations,mapping,evidence_root=tmp_path)
    facts=[]
    for year,value in [(2022,100),(2023,120)]:
        payload=tmp_path/f"accession-{year}.txt"
        payload.write_text(f"Synthetic standalone Q1 revenue fixture: {value}")
        facts.append({
            "cik":"0000000001","namespace":"us-gaap","concept":"Revenues","unit":"USD",
            "value":value,"start":f"{year}-01-01","end":f"{year}-03-31",
            "accession_number":f"accession-{year}","acceptance_datetime":f"{year}-05-01T12:00:00Z",
            "available_at":f"{year}-05-02T12:00:00Z",
            "source_uri":f"https://www.sec.gov/Archives/synthetic/{year}",
            "document_path":str(payload),"document_sha256":hashlib.sha256(payload.read_bytes()).hexdigest(),
            "version_verified":True,"period_basis":"standalone_quarter",
            "fiscal_calendar_id":"verified-calendar-1","entity_scope":"consolidated",
        })
    result=REVENUE.build_quarterly_revenue_v2(mapped,pd.DataFrame(facts))
    pd.testing.assert_frame_equal(result[mapped.columns],mapped)
    pd.testing.assert_frame_equal(result[observations.columns],observations)
    assert result.index.tolist()==[42,9]
    assert result.loc[42,"cik"]=="0000000001"
    assert result.mapping_status.tolist()==["verified_historical","unmapped_no_evidence"]
    assert result.loc[42,REVENUE.FEATURE]==pytest.approx(.2)
    assert pd.isna(result.loc[9,REVENUE.FEATURE])
    assert result[f"{REVENUE.FEATURE}_coverage"].tolist()==[1,0]
    assert result.loc[9,f"{REVENUE.FEATURE}_status"]=="unverified_mapping"
