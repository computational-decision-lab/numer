import pandas as pd
import pytest

from competition.date_density_ablation_reporting import _render_report, _score_summary, summarize_density_contrasts


def test_score_summary_reads_columns_named_like_dataframe_methods():
    frame = pd.DataFrame(
        {
            "era": [1, 2],
            "corr": [0.1, 0.2],
            "bmc": [0.01, -0.02],
            "spearman_with_benchmark": [0.3, 0.4],
            "rows": [10, 10],
            "benchmark_rows": [10, 10],
            "cv_fold": [0, 0],
        }
    )
    result = _score_summary(frame)
    assert result["corr_mean"] == pytest.approx(0.15)
    assert result["bmc_mean"] == pytest.approx(-0.005)
    assert result["per_fold"]["0"]["coverage"]["n_eras"] == 2


def test_report_renderer_reads_corr_column_instead_of_dataframe_method():
    raw = pd.DataFrame(
        {"density": ["every_4_weeks", "every_2_weeks", "weekly"],
         "era": [836, 836, 836], "corr": [0.01, 0.02, 0.03], "bmc": [0.001, 0.002, 0.003]}
    )
    neutral = pd.DataFrame(
        {"density": ["every_4_weeks", "every_2_weeks", "weekly"],
         "era": [836, 836, 836], "neutral_corr": [0.01, 0.02, 0.03],
         "neutral_bmc_proxy": [0.001, 0.002, 0.003]}
    )
    report = _render_report(
        {
            "contrasts": {},
            "primary_diagnostic_decision": "UNCONFIRMED",
            "execution": {
                density: {"total_fit_seconds": 60, "total_predict_seconds": 30,
                          "max_peak_rss_bytes": 1024**3}
                for density in ("every_4_weeks", "every_2_weeks", "weekly")
            },
        },
        raw,
        neutral,
    )
    assert "| every_4_weeks | 0.010000000 |" in report


def test_year_deltas_are_grouped_from_dates_after_era_alignment():
    raw_rows = []
    neutral_rows = []
    dates = ["2019-12-20", "2019-12-27", "2020-01-03", "2020-01-10"]
    eras = [887, 888, 889, 890]
    folds = [0, 0, 0, 0]
    for density, raw_values, neutral_values in (
        ("every_4_weeks", [0.0, 0.1, 0.2, 0.3], [0.0, 0.1, 0.2, 0.3]),
        ("every_2_weeks", [0.1, 0.3, 0.4, 0.7], [0.2, 0.4, 0.5, 0.7]),
        ("weekly", [0.2, 0.5, 0.7, 1.1], [0.1, 0.4, 0.8, 1.0]),
    ):
        for date, era, fold, raw_value, neutral_value in zip(dates, eras, folds, raw_values, neutral_values):
            raw_rows.append({"date": date, "era": era, "cv_fold": fold, "density": density,
                             "corr": raw_value, "bmc": raw_value})
            neutral_rows.append({"date": date, "era": era, "cv_fold": fold, "density": density,
                                 "neutral_bmc_proxy": neutral_value, "neutral_corr": neutral_value})

    contrasts = summarize_density_contrasts(
        pd.DataFrame(raw_rows),
        pd.DataFrame(neutral_rows),
        bootstrap={"block_length": 2, "n_resamples": 20, "seed": 7, "confidence": 0.95},
    )

    weekly_delta = contrasts["weekly_minus_every_4_weeks"]["metrics"]["bmc"]
    assert weekly_delta["fold_deltas"]["0"] == pytest.approx(0.475)
    assert weekly_delta["year_deltas"] == pytest.approx({"2019": 0.3, "2020": 0.65})

    neutral_delta = contrasts["weekly_minus_every_4_weeks"]["metrics"]["neutral_bmc_proxy"]
    assert neutral_delta["year_deltas"] == pytest.approx({"2019": 0.2, "2020": 0.65})
