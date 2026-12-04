import json

import numpy as np
import pandas as pd

from competition.support_controlled_family_audit import build_transform_support, render_report, run_audit


def _fixture(tmp_path):
    dates = pd.to_datetime(
        ["2020-01-03"] * 4 + ["2020-01-10"] * 4,
        utc=True,
    )
    tickers = ["AAA US", "BBB US", "CCC US", "DDD US"] * 2
    rank_frame = pd.DataFrame({
        "numerai_ticker": tickers,
        "date": dates,
        "f__hist_rank_52w": [0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, np.nan],
    })
    slope_frame = pd.DataFrame({
        "numerai_ticker": tickers,
        "date": dates,
        "f__slope_52w": [0.1, np.nan, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4],
    })
    rank_path = tmp_path / "rank.parquet"
    slope_path = tmp_path / "slope.parquet"
    rank_frame.to_parquet(rank_path, index=False)
    slope_frame.to_parquet(slope_path, index=False)
    rank_manifest = tmp_path / "rank_manifest.json"
    slope_manifest = tmp_path / "slope_manifest.json"
    rank_manifest.write_text(json.dumps({"status": "complete", "tiles": [{"path": rank_path.name, "features": ["f"]}]}), encoding="utf-8")
    slope_manifest.write_text(json.dumps({"status": "complete", "tiles": [{"path": slope_path.name, "features": ["f"]}]}), encoding="utf-8")
    rows = []
    for era, date in [(1, "2020-01-03"), (2, "2020-01-10")]:
        for ticker, prediction, target in [
            ("AAA US", 0.2, 0.3),
            ("BBB US", 0.8, 0.7),
            ("CCC US", 0.4, 0.5),
            ("DDD US", 0.6, 0.4),
        ]:
            rows.append({"id": f"{date}:{ticker}", "era": era, "target_jupiter_60": target, "prediction": prediction})
    raw = pd.DataFrame(rows)
    benchmark = pd.DataFrame({
        "id": raw["id"],
        "era": raw["era"],
        "lgbm_jupiter_60": [0.25, 0.75, 0.45, 0.55] * 2,
    })
    raw_path = tmp_path / "raw.parquet"
    rank_pred = tmp_path / "rank_pred.parquet"
    slope_pred = tmp_path / "slope_pred.parquet"
    benchmark_path = tmp_path / "benchmark.parquet"
    raw.to_parquet(raw_path, index=False)
    raw.assign(prediction=raw["prediction"] + 0.01).to_parquet(rank_pred, index=False)
    raw.assign(prediction=raw["prediction"] - 0.01).to_parquet(slope_pred, index=False)
    benchmark.to_parquet(benchmark_path, index=False)
    return rank_manifest, slope_manifest, raw_path, rank_pred, slope_pred, benchmark_path


def test_family_support_requires_finite_generated_value(tmp_path):
    rank_manifest, slope_manifest, *_ = _fixture(tmp_path)
    rank, rank_meta = build_transform_support(rank_manifest, horizon=52, suffix="__hist_rank_{horizon}w")
    slope, slope_meta = build_transform_support(slope_manifest, horizon=52, suffix="__slope_{horizon}w")
    assert rank.tolist() == [True, True, True, True, True, True, True, False]
    assert slope.tolist() == [True, False, True, True, True, True, True, True]
    assert rank_meta["finite_rows"] == 7
    assert slope_meta["finite_rows"] == 7


def test_family_audit_uses_intersection_and_is_diagnostic(tmp_path):
    rank_manifest, slope_manifest, raw, rank_pred, slope_pred, benchmark = _fixture(tmp_path)
    rank, rank_meta = build_transform_support(rank_manifest, horizon=52, suffix="__hist_rank_{horizon}w")
    slope, slope_meta = build_transform_support(slope_manifest, horizon=52, suffix="__slope_{horizon}w")
    payload = run_audit(
        raw_prediction_path=raw,
        candidate_prediction_paths={"rank_52w": rank_pred, "slope_52w": slope_pred},
        candidate_supports={"rank_52w": rank, "slope_52w": slope},
        support_metadata={"rank_52w": rank_meta, "slope_52w": slope_meta},
        benchmark_path=benchmark,
        primary_comparison=("slope_52w", "rank_52w"),
        bootstrap_resamples=20,
    )
    assert payload["support"]["common_rows"] == 6
    assert payload["primary_comparison"] == {
        "left": "slope_52w",
        "right": "rank_52w",
        "metric": "paired per-era BMC proxy difference on common finite transform support",
    }
    assert "bmc_last_200_mean" in payload["rows"][0]
    candidate_row = next(row for row in payload["rows"] if row["candidate"] == "slope_52w")
    assert isinstance(candidate_row["paired_bootstrap_seed"], int)
    assert isinstance(payload["pairwise"][0]["bootstrap_seed"], int)
    assert payload["selection_status"] == "diagnostic_only_no_production_promotion"
    assert "official NMMC" in render_report(payload)


def test_family_audit_bootstrap_is_invariant_to_candidate_order(tmp_path):
    rank_manifest, slope_manifest, raw, rank_pred, slope_pred, benchmark = _fixture(tmp_path)
    rank, rank_meta = build_transform_support(rank_manifest, horizon=52, suffix="__hist_rank_{horizon}w")
    slope, slope_meta = build_transform_support(slope_manifest, horizon=52, suffix="__slope_{horizon}w")
    common = {
        "raw_prediction_path": raw,
        "candidate_supports": {"rank_52w": rank, "slope_52w": slope},
        "support_metadata": {"rank_52w": rank_meta, "slope_52w": slope_meta},
        "benchmark_path": benchmark,
        "bootstrap_resamples": 20,
    }
    first = run_audit(
        **common,
        candidate_prediction_paths={"rank_52w": rank_pred, "slope_52w": slope_pred},
    )
    second = run_audit(
        **common,
        candidate_prediction_paths={"slope_52w": slope_pred, "rank_52w": rank_pred},
    )
    first_rows = {row["candidate"]: row for row in first["rows"]}
    second_rows = {row["candidate"]: row for row in second["rows"]}
    for name in first_rows:
        assert first_rows[name]["paired_bmc_delta_interval"] == second_rows[name]["paired_bmc_delta_interval"]
    assert first["pairwise"][0]["interval"] == second["pairwise"][0]["interval"]
