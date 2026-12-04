import json

import numpy as np
import pandas as pd

from competition.support_controlled_horizon_audit import (
    build_horizon_support,
    render_report,
    run_audit,
)


def _fixture(tmp_path):
    tiles = []
    for block, feature in enumerate(("f", "g")):
        frame = pd.DataFrame(
            {
                "numerai_ticker": ["AAA US", "BBB US", "CCC US", "AAA US", "BBB US", "CCC US"],
                "date": pd.to_datetime(
                    ["2020-01-03", "2020-01-03", "2020-01-03", "2020-01-10", "2020-01-10", "2020-01-10"],
                    utc=True,
                ),
                f"{feature}__hist_rank_26w": [0.2, np.nan, 0.4, 0.3, np.nan, 0.5],
                f"{feature}__hist_rank_104w": [0.4, np.nan, 0.6, 0.5, np.nan, 0.7],
            }
        )
        path = tmp_path / f"features-{block:04d}.parquet"
        frame.to_parquet(path, index=False)
        tiles.append({"path": path.name, "features": [feature]})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"status": "complete", "tiles": tiles}), encoding="utf-8")

    rows = []
    for era, date in [(1, "2020-01-03"), (2, "2020-01-10")]:
        for ticker, prediction, target, benchmark in [
            ("AAA US", 0.2 + era * 0.01, 0.3 + era * 0.01, 0.25),
            ("BBB US", 0.8 - era * 0.01, 0.7 - era * 0.01, 0.75),
            ("CCC US", 0.4 + era * 0.01, 0.5 + era * 0.01, 0.45),
        ]:
            rows.append(
                {
                    "id": f"{date}:{ticker}",
                    "era": era,
                    "target_jupiter_60": target,
                    "prediction": prediction,
                    "benchmark": benchmark,
                }
            )
    predictions = pd.DataFrame(rows).drop(columns="benchmark")
    benchmark = pd.DataFrame(rows)[["id", "era", "benchmark"]].rename(columns={"benchmark": "lgbm_jupiter_60"})
    raw = tmp_path / "raw.parquet"
    candidate = tmp_path / "candidate.parquet"
    benchmark_path = tmp_path / "benchmark.parquet"
    predictions.to_parquet(raw, index=False)
    candidate_frame = predictions.copy()
    candidate_frame["prediction"] = candidate_frame["prediction"] + 0.01
    candidate_frame.to_parquet(candidate, index=False)
    benchmark.to_parquet(benchmark_path, index=False)
    return manifest, raw, candidate, benchmark_path


def test_support_requires_all_feature_blocks_to_share_finite_mask(tmp_path):
    manifest, _, _, _ = _fixture(tmp_path)
    supports = build_horizon_support(manifest, [26, 104])
    assert supports[26].tolist() == [True, False, True, True, False, True]
    assert supports[104].tolist() == [True, False, True, True, False, True]


def test_audit_uses_exact_intersection_and_marks_diagnostic(tmp_path):
    manifest, raw, candidate, benchmark = _fixture(tmp_path)
    payload = run_audit(
        manifest_path=manifest,
        prediction_paths={"raw_control": raw, "hist_rank_26w": candidate},
        benchmark_path=benchmark,
        horizons=[26],
        bootstrap_resamples=20,
    )
    assert payload["support"]["common_rows"] == 4
    assert all(row["support_rows"] == 4 for row in payload["rows"])
    assert payload["selection_status"] == "diagnostic_only_no_production_promotion"
    assert "official NMMC" in render_report(payload)
