import pandas as pd
import pytest

from competition.oof_quality import audit_oof_quality
from competition.oof_store import write_oof_store


def _frame(model="core", feature_hash="featurehash", dates=("2025-01-03", "2025-01-10")):
    rows = []
    for date in dates:
        for ticker, prediction, target in (("AAA US", 0.2, 0.7), ("BBB US", 0.8, 0.3)):
            rows.append({
                "date": date,
                "numerai_ticker": ticker,
                "model_id": model,
                "model_version": "v1",
                "experiment_id": "exp1",
                "validation_fold": "fold1",
                "prediction": prediction,
                "target": target,
                "benchmark_prediction": 0.3 if ticker == "AAA US" else 0.7,
                "target_name": "target_jupiter_60",
                "dataset_version": "v6.0",
                "data_snapshot_hash": "datahash",
                "feature_schema_hash": feature_hash,
            })
    return pd.DataFrame(rows)


def test_audit_reports_support_quality_and_pairwise_similarity(tmp_path):
    left = tmp_path / "left.parquet"
    right = tmp_path / "right.parquet"
    write_oof_store(_frame("core"), left, maturity_cutoff="2025-01-10")
    write_oof_store(_frame("satellite").assign(prediction=[0.8, 0.2, 0.7, 0.3]), right, maturity_cutoff="2025-01-10")
    result = audit_oof_quality([left, right])
    assert result["read_only"] is True
    assert result["contract"]["support_rows"] == 4
    assert result["per_model"]["core"]["dates"] == 2
    assert result["pairwise_spearman_by_date_mean"]["core"]["satellite"] == pytest.approx(-1.0)
    assert result["official_metrics"]["nmmc"] == "unavailable"


def test_audit_rejects_different_support(tmp_path):
    left = tmp_path / "left.parquet"
    right = tmp_path / "right.parquet"
    write_oof_store(_frame("core"), left, maturity_cutoff="2025-01-10")
    write_oof_store(_frame("satellite", dates=("2025-01-03",)), right, maturity_cutoff="2025-01-10")
    with pytest.raises(ValueError, match="identical .*support"):
        audit_oof_quality([left, right])


def test_audit_allows_distinct_feature_schemas_and_snapshots(tmp_path):
    left = tmp_path / "left.parquet"
    right = tmp_path / "right.parquet"
    write_oof_store(_frame("core"), left, maturity_cutoff="2025-01-10")
    satellite = _frame("satellite", feature_hash="sec-schema")
    satellite["data_snapshot_hash"] = "sec-snapshot"
    write_oof_store(satellite, right, maturity_cutoff="2025-01-10")
    result = audit_oof_quality([left, right])
    assert result["model_inputs"]["core"]["feature_schema_hashes"] == ["featurehash"]
    assert result["model_inputs"]["satellite"]["data_snapshot_hashes"] == ["sec-snapshot"]


def test_audit_rejects_different_target_values(tmp_path):
    left = tmp_path / "left.parquet"
    right = tmp_path / "right.parquet"
    write_oof_store(_frame("core"), left, maturity_cutoff="2025-01-10")
    satellite = _frame("satellite")
    satellite.loc[0, "target"] = 0.6
    write_oof_store(satellite, right, maturity_cutoff="2025-01-10")
    with pytest.raises(ValueError, match="targets differ"):
        audit_oof_quality([left, right])


def test_audit_rejects_different_validation_folds(tmp_path):
    left = tmp_path / "left.parquet"
    right = tmp_path / "right.parquet"
    write_oof_store(_frame("core"), left, maturity_cutoff="2025-01-10")
    satellite = _frame("satellite")
    satellite["validation_fold"] = "other_fold"
    write_oof_store(satellite, right, maturity_cutoff="2025-01-10")
    with pytest.raises(ValueError, match="validation folds"):
        audit_oof_quality([left, right])


def test_audit_rejects_different_benchmark_rows(tmp_path):
    left = tmp_path / "left.parquet"
    right = tmp_path / "right.parquet"
    write_oof_store(_frame("core"), left, maturity_cutoff="2025-01-10")
    satellite = _frame("satellite")
    satellite.loc[0, "benchmark_prediction"] = 0.25
    write_oof_store(satellite, right, maturity_cutoff="2025-01-10")
    with pytest.raises(ValueError, match="benchmark predictions differ"):
        audit_oof_quality([left, right])
