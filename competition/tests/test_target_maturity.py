import pandas as pd
import pytest

from competition.target_maturity import audit_target_maturity, render_markdown


def test_target_maturity_reports_conservative_cutoff(tmp_path):
    path = tmp_path / "validation.parquet"
    pd.DataFrame({
        "date": ["2025-01-03", "2025-01-03", "2025-01-10", "2025-01-10", "2025-01-17", "2025-01-17"],
        "target_jupiter_60": [0.1, 0.9, 0.2, None, None, 1.4],
    }).to_parquet(path, index=False)
    result = audit_target_maturity(path)
    assert result["summary"]["complete_dates"] == 1
    assert result["summary"]["first_incomplete_date"].startswith("2025-01-10")
    assert result["summary"]["conservative_contiguous_maturity_cutoff"].startswith("2025-01-03")
    assert "diagnostic only" in render_markdown(result)


def test_target_maturity_rejects_empty_input(tmp_path):
    path = tmp_path / "empty.parquet"
    pd.DataFrame({"date": [], "target_jupiter_60": []}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="empty"):
        audit_target_maturity(path)


def test_target_maturity_rejects_missing_dates(tmp_path):
    path = tmp_path / "missing-date.parquet"
    pd.DataFrame({"date": [None], "target_jupiter_60": [0.2]}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="date column"):
        audit_target_maturity(path)
