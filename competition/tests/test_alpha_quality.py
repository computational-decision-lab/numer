import json

import pandas as pd

from competition.alpha_quality import audit_alpha_quality
from competition.oof_store import write_oof_store


def _frame(model="core"):
    rows = []
    for date in ("2025-01-03", "2025-01-10", "2025-01-17", "2025-01-24"):
        for ticker, prediction, target, benchmark in (
            ("AAA US", 0.8, 0.8, 0.3),
            ("BBB US", 0.2, 0.2, 0.7),
        ):
            rows.append({
                "date": date,
                "numerai_ticker": ticker,
                "model_id": model,
                "model_version": "v1",
                "experiment_id": "exp1",
                "validation_fold": "fold1",
                "prediction": prediction,
                "target": target,
                "benchmark_prediction": benchmark,
                "target_name": "target_jupiter_60",
                "dataset_version": "v6.0",
                "data_snapshot_hash": f"{model}-data",
                "feature_schema_hash": f"{model}-features",
            })
    return pd.DataFrame(rows)


def _write_stores(tmp_path):
    left, right = tmp_path / "core.parquet", tmp_path / "satellite.parquet"
    write_oof_store(_frame("core"), left, maturity_cutoff="2025-01-24")
    satellite = _frame("satellite")
    satellite["prediction"] = [0.7, 0.3] * 4
    write_oof_store(satellite, right, maturity_cutoff="2025-01-24")
    return [left, right]


def test_alpha_quality_reports_proxy_and_does_not_select(tmp_path):
    periods = tmp_path / "periods.yaml"
    periods.write_text("periods: []\n", encoding="utf-8")
    result = audit_alpha_quality(
        _write_stores(tmp_path),
        periods_path=periods,
        block_length=2,
        n_resamples=30,
        seed=7,
    )
    assert result["selection_allowed"] is True
    assert result["selection"] == "not_performed"
    assert result["per_model"]["core"]["benchmark_contribution_proxy"]["n_dates"] == 4
    assert result["per_model"]["core"]["official_scores"]["nmmc"] == "unavailable"
    json.dumps(result, allow_nan=False)


def test_alpha_quality_blocks_consumed_dates(tmp_path):
    periods = tmp_path / "periods.yaml"
    periods.write_text("""
periods:
  - id: consumed_test_window
    start: '2025-01-01'
    end: '2025-01-31'
    status: consumed_for_development_and_selection
""", encoding="utf-8")
    result = audit_alpha_quality(
        _write_stores(tmp_path),
        periods_path=periods,
        block_length=2,
        n_resamples=30,
    )
    assert result["selection_allowed"] is False
    assert result["consumed_period_overlaps"][0]["period_id"] == "consumed_test_window"
