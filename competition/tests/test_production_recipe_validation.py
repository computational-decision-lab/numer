"""Synthetic scoring/contract regressions; never fit or load tournament data."""
import json

import numpy as np
import pandas as pd
import pytest
from numerai_tools.scoring import correlation_contribution, numerai_corr

from competition import production_recipe_validation as runner


@pytest.fixture
def records():
    rng = np.random.default_rng(29)
    count = 26 * 12
    eras = np.repeat(np.arange(836, 862), 12)
    dates = pd.Series(pd.Timestamp("2003-01-03") + pd.to_timedelta((eras - 1) * 7, unit="D")).dt.strftime("%Y-%m-%d")
    tickers = np.tile([f"TEST{i:02d}" for i in range(12)], 26)
    frame = pd.DataFrame({
        "id": dates + ":" + tickers,
        "date": dates,
        "era": eras,
        "numerai_ticker": tickers,
        runner.TARGET: np.tile(np.linspace(0, 1, 12), 26),
        "prediction": rng.normal(size=count),
        "p0_replayed": rng.normal(size=count),
        "cv_fold": np.repeat([0, 1], 13 * 12),
    })
    benchmark = frame[["id", "era", "date", "numerai_ticker"]].copy()
    benchmark[runner.p0.BENCHMARK] = rng.uniform(size=count).astype(np.float32)
    return frame, benchmark


def test_extract_benchmark_preserves_requested_order_and_numeric_era_types(tmp_path, records):
    frame, benchmark = records
    keys = frame.iloc[::-1].copy()
    benchmark["era"] = benchmark.era.astype(np.int32)
    extra = benchmark.iloc[[0]].assign(id="2000-01-01:EXTRA", date="2000-01-01", numerai_ticker="EXTRA")
    path = tmp_path / "benchmark.parquet"
    pd.concat([benchmark.sample(frac=1, random_state=8), extra], ignore_index=True).to_parquet(path, index=False)
    aligned = runner.extract_benchmark(keys, path)
    assert aligned.id.tolist() == keys.id.tolist()
    np.testing.assert_array_equal(aligned[runner.p0.BENCHMARK], benchmark.set_index("id").loc[keys.id, runner.p0.BENCHMARK])


@pytest.mark.parametrize("fault", ["missing", "duplicate", "era", "date", "numerai_ticker", "nan", "inf"])
def test_extract_benchmark_rejects_incomplete_or_corrupt_matching_rows(tmp_path, records, fault):
    keys, benchmark = records
    if fault == "missing":
        benchmark = benchmark.iloc[1:]
    elif fault == "duplicate":
        benchmark = pd.concat([benchmark, benchmark.iloc[[0]]], ignore_index=True)
    elif fault in {"era", "date", "numerai_ticker"}:
        benchmark.loc[0, fault] = {"era": 9999, "date": "2003-01-03", "numerai_ticker": "WRONG"}[fault]
    else:
        benchmark.loc[0, runner.p0.BENCHMARK] = np.nan if fault == "nan" else np.inf
    path = tmp_path / "benchmark.parquet"
    benchmark.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        runner.extract_benchmark(keys, path)


def test_summarize_uses_official_corr_contribution_and_paired_era_bootstrap(tmp_path, records, monkeypatch):
    frame, benchmark = records
    (tmp_path / "frozen").mkdir()
    benchmark.sample(frac=1, random_state=5).to_parquet(tmp_path / "frozen/benchmark.parquet", index=False)
    monkeypatch.setattr(runner, "load_registration", lambda output: {"registration_sha256": "synthetic"})
    monkeypatch.setattr(runner, "report", lambda *args: None)
    for fold in (0, 1):
        folder = tmp_path / f"fold{fold}"
        folder.mkdir()
        subset = frame.loc[frame.cv_fold.eq(fold)].reset_index(drop=True)
        subset.to_parquet(folder / "predictions.parquet", index=False)
        subset[["id", "date", "era", "numerai_ticker", runner.TARGET]].to_parquet(
            tmp_path / f"frozen/fold{fold}_validation_keys.parquet", index=False)
        runner.write_json(folder / "result.json", {"registration_sha256": "synthetic", "prediction_sha256": runner.p0.sha256_file(folder / "predictions.parquet")})
        runner.write_json(folder / "fit.json", {"fold": fold})

    result = runner.summarize(tmp_path)
    expected = {name: {"corr": [], "bmc": []} for name in ("prediction", "p0_replayed")}
    ordinary_corr_difference = []
    for era, group in frame.groupby("era", sort=True):
        bench = benchmark.set_index("id").loc[group.id, runner.p0.BENCHMARK]
        bench.index = group.index
        for name in expected:
            expected[name]["corr"].append(float(numerai_corr(group[[name]], group[runner.TARGET].copy()).iloc[0]))
            expected[name]["bmc"].append(float(correlation_contribution(group[[name]], bench, group[runner.TARGET].copy()).iloc[0]))
        ordinary_corr_difference.append(group.prediction.corr(group[runner.TARGET]) - bench.corr(group[runner.TARGET]))
    for name in expected:
        assert result["metrics"][name]["corr_mean"] == pytest.approx(np.mean(expected[name]["corr"]), abs=1e-12)
        assert result["metrics"][name]["bmc_mean"] == pytest.approx(np.mean(expected[name]["bmc"]), abs=1e-12)
        assert result["metrics"][name]["coverage"]["prediction_rows"] == len(frame)
        assert set(result["metrics"][name]["per_fold"]) == {"0", "1"}
    assert not np.isclose(result["metrics"]["prediction"]["bmc_mean"], np.mean(ordinary_corr_difference))
    delta = pd.Series(np.asarray(expected["prediction"]["bmc"]) - expected["p0_replayed"]["bmc"], index=sorted(frame.era.unique()))
    assert result["paired_bmc_delta"] == runner.moving_block_bootstrap_delta(delta, **runner.BOOTSTRAP)
    assert abs(result["metrics"]["benchmark_prediction"]["bmc_mean"]) < 1e-12
    assert result["production_promotion"] is False
    assert result["official_nmmc"] is None
    json.dumps(result, allow_nan=False)
