import pandas as pd

from competition.oof_ensemble_diagnostic import run_diagnostic
from competition.oof_store import write_oof_store


def _frame(model, predictions):
    rows = []
    dates = pd.date_range("2025-01-03", periods=6, freq="7D", tz="UTC")
    for era, date in enumerate(dates):
        for ticker_index, ticker in enumerate(("AAA US", "BBB US", "CCC US")):
            rows.append(
                {
                    "date": date,
                    "numerai_ticker": ticker,
                    "era": era,
                    "model_id": model,
                    "model_version": "v1",
                    "experiment_id": "exp1",
                    "validation_fold": "fold_0" if era < 3 else "fold_1",
                    "prediction": predictions[era][ticker_index],
                    "target": (ticker_index + era % 2) / 4.0,
                    "target_name": "target_jupiter_60",
                    "dataset_version": "v6.0",
                    "data_snapshot_hash": "datahash",
                    "feature_schema_hash": f"{model}-schema",
                    "benchmark_prediction": [0.2, 0.5, 0.8][ticker_index],
                }
            )
    return pd.DataFrame(rows)


def test_fixed_weight_diagnostic_is_read_only(tmp_path):
    core = _frame("lgbm_raw_control", [[0.2, 0.5, 0.8]] * 6)
    satellite = _frame("satellite", [[0.8, 0.5, 0.2]] * 6)
    core_path = tmp_path / "core.parquet"
    satellite_path = tmp_path / "satellite.parquet"
    write_oof_store(core, core_path, maturity_cutoff="2025-02-14", governance_status="consumed", selection_eligible=False)
    write_oof_store(satellite, satellite_path, maturity_cutoff="2025-02-14", governance_status="consumed", selection_eligible=False)

    result = run_diagnostic([core_path, satellite_path], core_model="lgbm_raw_control", block_length=2, n_resamples=50)

    assert result["read_only"] is True
    assert result["selection_performed"] is False
    assert result["official_metrics"]["nmmc"] == "unavailable"
    assert len(result["fixed_weight_blends"]) == 4
    assert all(row["production_authorized"] is False for row in result["fixed_weight_blends"])
