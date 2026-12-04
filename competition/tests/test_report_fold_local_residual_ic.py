import numpy as np
import pandas as pd

from competition.report_fold_local_residual_ic import build_report, render_markdown


def test_report_uses_paired_era_support_and_marks_results_diagnostic(tmp_path):
    rng = np.random.default_rng(17)
    prediction_rows = []
    benchmark_rows = []
    for era in range(1, 15):
        ids = [f"{era}:{ticker}" for ticker in range(32)]
        target = np.linspace(0.0, 1.0, len(ids))
        baseline_prediction = rng.normal(size=len(ids))
        benchmark_prediction = rng.normal(size=len(ids))
        for row_id, y, pred, bench in zip(
            ids, target, baseline_prediction, benchmark_prediction, strict=True
        ):
            prediction_rows.append(
                {
                    "id": row_id,
                    "era": era,
                    "target_jupiter_60": y,
                    "prediction": pred,
                    "cv_fold": 0,
                }
            )
            benchmark_rows.append(
                {"id": row_id, "era": era, "lgbm_jupiter_60": bench}
            )

    baseline = pd.DataFrame(prediction_rows)
    benchmark = pd.DataFrame(benchmark_rows)
    baseline_path = tmp_path / "baseline.parquet"
    benchmark_path = tmp_path / "benchmark.parquet"
    experiment = tmp_path / "experiment"
    (experiment / "predictions").mkdir(parents=True)
    candidate_path = experiment / "predictions/residual_ic_k128.parquet"
    baseline.to_parquet(baseline_path, index=False)
    benchmark.to_parquet(benchmark_path, index=False)
    baseline.to_parquet(candidate_path, index=False)

    report = build_report(
        experiment_dir=experiment,
        baseline_path=baseline_path,
        benchmark_path=benchmark_path,
        bootstrap_resamples=50,
    )

    candidate = report["candidates"][0]
    assert report["period_status"] == "consumed_development_diagnostic"
    assert report["official_nmmc_available"] is False
    assert candidate["paired_bmc_delta"]["mean"] == 0.0
    assert candidate["paired_bmc_delta"]["interval"] == [0.0, 0.0]
    assert candidate["paired_bmc_delta"]["holm_adjusted_p_value"] == 1.0
    assert candidate["metrics"]["coverage"]["fraction"] == 1.0
    assert "not official NMMC" in render_markdown(report)
