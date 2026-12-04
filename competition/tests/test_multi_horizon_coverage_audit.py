import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from competition.multi_horizon_coverage_audit import audit_coverage, render_report


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _audit_fixture(tmp_path):
    dates = pd.date_range("2020-01-03", periods=2, freq="7D", tz="UTC")
    sample = pd.DataFrame({
        "id": ["x:AAA US", "x:BBB US"],
        "date": dates,
    })
    sample_path = tmp_path / "sample.parquet"
    sample.to_parquet(sample_path, index=False)

    tile = pd.DataFrame({
        "numerai_ticker": ["AAA US", "BBB US"],
        "date": dates,
        "f__hist_rank_2w": [np.nan, 0.5],
        "g__hist_rank_2w": [0.5, np.nan],
    })
    tile_path = tmp_path / "features-0000.parquet"
    tile.to_parquet(tile_path, index=False)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "status": "complete",
        "target": "target_jupiter_60",
        "sample_rows": 2,
        "sample_dates": 2,
        "features": ["f", "g"],
        "horizons_weeks": [2],
        "output_hash": "fixture-output-hash",
        "tiles": [{
            "path": str(tile_path),
            "feature_block": 0,
            "features": ["f", "g"],
            "generated_columns": ["f__hist_rank_2w", "g__hist_rank_2w"],
            "rows": 2,
            "sha256": _sha256(tile_path),
        }],
    }), encoding="utf-8")
    return manifest_path, sample_path, tile_path


def test_audit_reports_cell_and_row_coverage_and_checks_exact_support(tmp_path):
    manifest_path, sample_path, _ = _audit_fixture(tmp_path)
    payload = audit_coverage(
        tile_manifest_path=manifest_path,
        sample_path=sample_path,
        expected_horizons=(2,),
    )

    coverage = payload["coverage"][0]
    assert payload["support_check"]["sample_bidirectional_key_match"] is True
    assert coverage["cell_coverage"] == 0.5
    assert coverage["row_any_coverage"] == 1.0
    assert coverage["row_all_coverage"] == 0.0
    assert coverage["feature_coverage_median"] == 0.5
    assert "BMC proxy is not official NMMC" in render_report(payload)


def test_audit_rejects_rank_tile_hash_mismatch(tmp_path):
    manifest_path, sample_path, tile_path = _audit_fixture(tmp_path)
    tile_path.write_bytes(tile_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        audit_coverage(
            tile_manifest_path=manifest_path,
            sample_path=sample_path,
            expected_horizons=(2,),
        )


def test_audit_measures_oof_subset_separately(tmp_path):
    manifest_path, sample_path, _ = _audit_fixture(tmp_path)
    oof_path = tmp_path / "oof.parquet"
    pd.DataFrame({"id": ["x:BBB US"], "era": [2]}).to_parquet(oof_path, index=False)

    payload = audit_coverage(
        tile_manifest_path=manifest_path,
        sample_path=sample_path,
        oof_prediction_path=oof_path,
        expected_horizons=(2,),
    )

    assert payload["oof_predictions"]["rows"] == 1
    assert payload["support_check"]["oof_prediction_support_is_exact_unique_subset"] is True
    assert payload["oof_coverage"][0]["row_any_coverage"] == 1.0
    assert payload["oof_coverage"][0]["row_all_coverage"] == 0.0
