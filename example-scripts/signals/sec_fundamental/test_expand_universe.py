from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from expand_universe import build_candidates, load_company_tickers


def test_load_company_tickers_normalizes_cik_and_hashes_snapshot(tmp_path):
    source = tmp_path / "company_tickers.json"
    source.write_text(
        json.dumps({"0": {"cik_str": 320193, "ticker": "aapl", "title": "Apple Inc."}}),
        encoding="utf-8",
    )

    companies, provenance = load_company_tickers(source)

    assert companies.to_dict("records") == [
        {"sec_ticker": "AAPL", "cik": "0000320193", "company_title": "Apple Inc."}
    ]
    assert provenance["snapshot_sha256"]
    assert provenance["snapshot_bytes"] == source.stat().st_size


def test_build_candidates_selects_most_frequent_unique_live_tickers():
    counts = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US", "BBB US", "CCC US", "DUP US", "AAPL US"],
            "validation_rows": [10, 30, 20, 40, 50],
        }
    )
    sec = pd.DataFrame(
        {
            "sec_ticker": ["AAA", "BBB", "CCC", "DUP", "DUP", "AAPL"],
            "cik": ["0000000001", "0000000002", "0000000003", "0000000004", "0000000005", "00000320193"],
            "company_title": ["A", "B", "C", "D1", "D2", "Apple"],
        }
    )

    result = build_candidates(counts, {"AAA US", "BBB US", "CCC US", "DUP US", "AAPL US"}, sec, cohort_size=2)

    assert result["numerai_ticker"].drop_duplicates().tolist() == ["BBB US", "CCC US"]
    assert result["mapping_status"].eq("candidate_current_snapshot").all()
    assert "DUP US" not in set(result["numerai_ticker"])
    assert "AAPL US" not in set(result["numerai_ticker"])


def test_build_candidates_requires_live_intersection_and_respects_exclusions():
    counts = pd.DataFrame(
        {"numerai_ticker": ["AAA US", "BBB US"], "validation_rows": [50, 10]}
    )
    sec = pd.DataFrame(
        {
            "sec_ticker": ["AAA", "BBB"],
            "cik": ["0000000001", "0000000002"],
            "company_title": ["A", "B"],
        }
    )

    result = build_candidates(counts, {"BBB US"}, sec, cohort_size=5, excluded={"BBB US"})

    assert result.empty
