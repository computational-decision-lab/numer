import json

from competition.multi_horizon_universe_validation import (
    candidate_features,
    candidate_name,
    _config,
    render_report,
)


def test_full_universe_candidate_keeps_raw_features_and_one_lookback():
    features = ["feature_a", "feature_b"]
    candidate = candidate_features(52, features)
    assert candidate == [
        "feature_a",
        "feature_b",
        "feature_a__hist_rank_52w",
        "feature_b__hist_rank_52w",
    ]
    assert candidate_name(52) == "unity350_hist_rank_52w"


def test_candidate_config_uses_jupiter_target_and_frozen_walk_forward_contract(tmp_path):
    features = candidate_features(26, ["feature_a"])
    config = _config(26, tmp_path / "candidate.parquet", features)
    assert config["data"]["target_col"] == "target_jupiter_60"
    assert config["training"]["cv"]["embargo"] == 13
    assert config["training"]["cv"]["folds"] == [
        {"validation_start": 836, "validation_end": 939},
        {"validation_start": 940, "validation_end": 1096},
    ]
    assert config["research_contract"]["selection_eligible"] is False


def test_report_includes_raw_control_as_explicit_baseline():
    report = render_report({
        "created_utc": "2026-11-08T00:00:00+00:00",
        "rows": [],
        "raw_control": {
            "feature_count": 350,
            "oof_rows": 10,
            "oof_eras": 2,
            "corr_mean": 0.01,
            "bmc_mean": 0.002,
            "bmc_last_200_mean": 0.002,
            "per_fold": {"0": {"eras": 2, "corr_mean": 0.01, "bmc_mean": 0.002}},
        },
    })
    assert "`raw control`" in report
    assert "0.010000 | 0.002000" in report


def test_executed_registry_keeps_full_universe_diagnostics_in_research(tmp_path, monkeypatch):
    import competition.multi_horizon_universe_validation as validation

    source = validation.REGISTRY_SOURCE
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    registry_source = tmp_path / "registry.json"
    registry_source.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    summary_path = experiment / "summary.json"
    summary_path.write_text("{}\n", encoding="utf-8")
    rows = []
    for horizon in validation.HORIZONS:
        candidate = validation.candidate_name(horizon)
        (experiment / "predictions").mkdir(exist_ok=True)
        (experiment / "predictions" / f"{candidate}.parquet").write_bytes(candidate.encode("ascii"))
        rows.append({
            "candidate": candidate,
            "horizon_weeks": horizon,
            "oof_rows": 100,
            "oof_eras": 10,
            "per_fold": {"0": {"eras": 5}, "1": {"eras": 5}},
            "corr_mean": 0.01,
            "bmc_mean": 0.001,
            "bmc_last_200_mean": 0.001,
            "bmc_bootstrap_interval": [-0.001, 0.002],
            "paired_bmc_delta_interval": [-0.001, 0.002],
            "prediction_corr_with_raw": 0.9,
            "paired_bmc_delta_vs_raw": 0.0001,
        })
    summary = {
        "rows": rows,
        "evidence_scope": "consumed development diagnostic",
        "coverage_audit": {
            "oof_coverage": [
                {
                    "horizon_weeks": horizon,
                    "cell_coverage": 0.9,
                    "row_any_coverage": 0.9,
                    "row_all_coverage": 0.9,
                }
                for horizon in validation.HORIZONS
            ]
        },
    }
    monkeypatch.setattr(validation, "REGISTRY_SOURCE", registry_source)
    monkeypatch.setattr(validation, "EXPERIMENT", experiment)

    output, report = validation.write_executed_registry(summary, summary_path)
    payload = json.loads(output.read_text(encoding="utf-8"))
    executed = {
        row["horizon_weeks"]: row
        for row in payload["records"]
        if row["family"] == "temporal" and row["transform"] == "hist_rank"
    }
    assert len(executed) == 5
    assert all(row["status"] == "RESEARCH" for row in executed.values())
    assert all(row["production_status"] == "NOT_PRODUCTION" for row in executed.values())
    assert all(row["selection_eligible"] is False for row in executed.values())
    assert all(row["nmmc"] is None for row in executed.values())
    assert all(row["model_configuration"]["prediction_support_coverage"] == 1.0 for row in executed.values())
    assert all(row["model_configuration"]["rank_feature_oof_cell_coverage"] == 0.9 for row in executed.values())
    assert report.is_file()
