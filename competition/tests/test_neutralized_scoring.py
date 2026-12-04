import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numerai_tools.scoring import (
    gaussian,
    neutralize,
    orthogonalize,
    pearson_correlation,
    tie_kept_rank,
)

from competition import neutralized_diagnostic as diagnostic
from competition.neutralized_scoring import (
    neutral_contribution_proxy,
    neutral_corr,
)


def test_neutralized_metrics_match_locked_formula_primitives():
    rng = np.random.default_rng(21)
    index = pd.Index([f"id-{i:03d}" for i in range(64)], name="id")
    predictions = pd.DataFrame(
        {"first": rng.normal(size=64), "second": rng.normal(size=64)}, index=index
    )
    benchmark = pd.Series(rng.normal(size=64), index=index, name="benchmark")
    target = pd.Series(rng.uniform(size=64), index=index, name="target")
    neutralizers = pd.DataFrame(rng.normal(size=(64, 4)), index=index)

    centered_target = target - target.mean()
    ranked_predictions = neutralize(gaussian(tie_kept_rank(predictions)), neutralizers)
    expected_corr = ranked_predictions.apply(
        lambda column: pearson_correlation(centered_target, column)
    )
    np.testing.assert_allclose(neutral_corr(predictions, target, neutralizers), expected_corr)

    p = ranked_predictions.to_numpy()
    m = neutralize(gaussian(tie_kept_rank(benchmark.to_frame())), neutralizers).iloc[:, 0].to_numpy()
    residual = orthogonalize(p, m)
    scaled_centered_target = target.to_numpy() * 4.0
    scaled_centered_target -= scaled_centered_target.mean()
    expected_contribution = scaled_centered_target @ residual / len(target)
    np.testing.assert_allclose(
        neutral_contribution_proxy(predictions, benchmark, target, neutralizers),
        expected_contribution,
    )


def test_neutralized_metrics_reject_misaligned_indices():
    index = pd.Index(["a", "b", "c", "d"], name="id")
    predictions = pd.DataFrame({"p": [0.1, 0.2, 0.8, 0.9]}, index=index)
    target = pd.Series([0.1, 0.2, 0.8, 0.9], index=index)
    neutralizers = pd.DataFrame({"n": [0.4, 0.1, 0.8, 0.2]}, index=index)

    with pytest.raises(ValueError, match="exactly aligned"):
        neutral_corr(predictions, target, neutralizers.iloc[::-1])


def test_neutralizer_cache_writes_a_partial_then_one_row_group_per_date(tmp_path, monkeypatch):
    columns = ["neutralizer_column_0", "neutralizer_column_1"]
    source = tmp_path / "source.parquet"
    cache = tmp_path / "cache.parquet"
    source_frame = pd.DataFrame(
        {
            "date": ["2020-01-03", "2020-01-03", "2020-01-10"],
            "numerai_ticker": ["AAA", "BBB", "CCC"],
            columns[0]: [0.1, 0.2, 0.3],
            columns[1]: [0.4, 0.5, 0.6],
        }
    )
    pq.write_table(pa.Table.from_pandas(source_frame, preserve_index=False), source)
    ids = ["2020-01-03:BBB", "2020-01-10:CCC"]
    predictions = pd.DataFrame(
        {
            "id": pd.Series(ids, dtype="string"),
            "era": pd.Series([1, 2], dtype="int32"),
            "target_jupiter_60": [0.2, 0.8],
            "prediction": [0.1, 0.9],
        }
    )
    monkeypatch.setattr(diagnostic, "NEUTRALIZER_COLUMNS", columns)
    monkeypatch.setattr(diagnostic, "NEUTRALIZER_SOURCE", source)
    monkeypatch.setattr(diagnostic, "NEUTRALIZER_CACHE", cache)
    monkeypatch.setattr(diagnostic, "_load_predictions", lambda: (predictions, ["cell"]))

    manifest = diagnostic.build_neutralizer_cache()

    assert manifest["rows"] == 2
    parquet = pq.ParquetFile(cache)
    assert parquet.metadata.num_row_groups == 2
    for row_group in range(2):
        date_rows = parquet.read_row_group(row_group, columns=["date"]).to_pandas()
        assert len(date_rows) == 1
        assert date_rows["date"].nunique() == 1
    assert not cache.with_suffix(".parquet.partial").exists()
    assert cache.with_suffix(".parquet.manifest.json").is_file()


def test_factorial_effects_use_paired_2x2_contrasts():
    eras = list(range(20))
    rows = []
    values = {
        "medium_150k": 0.0,
        "medium_full": 0.1,
        "all_150k": 0.4,
        "all_full": 0.8,
    }
    for era in eras:
        for cell, offset in values.items():
            rows.append({"era": era, "cell": cell, "metric": offset + era * 0.001})
    frame = pd.DataFrame(rows)

    effects = diagnostic._factorial_effects(frame, "metric")

    assert effects is not None
    assert effects["feature_main"]["mean_delta"] == pytest.approx(0.55)
    assert effects["sample_main"]["mean_delta"] == pytest.approx(0.25)
    assert effects["feature_sample_interaction"]["mean_delta"] == pytest.approx(0.3)
    assert all("interval" in effect for effect in effects.values())


def test_prediction_loader_aligns_cells_without_merging(tmp_path, monkeypatch):
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    monkeypatch.setattr(diagnostic, "EXPERIMENT", tmp_path)
    base = pd.DataFrame(
        {
            "id": ["2020-01-10:BBB", "2020-01-03:AAA", "2020-01-10:AAA"],
            "era": pd.Series([2, 1, 2], dtype="int32"),
            "target_jupiter_60": [0.2, 0.1, 0.3],
            "prediction": [0.8, 0.1, 0.4],
        }
    )
    reordered = base.iloc[[2, 0, 1]].copy()
    reordered["prediction"] = [0.9, 0.7, 0.2]
    base.to_parquet(prediction_dir / "first.parquet", index=False)
    reordered.to_parquet(prediction_dir / "second.parquet", index=False)

    loaded, cells = diagnostic._load_predictions(["first", "second"])

    assert cells == ["first", "second"]
    assert loaded.index.tolist() == ["2020-01-03:AAA", "2020-01-10:AAA", "2020-01-10:BBB"]
    assert loaded["first"].tolist() == [0.1, 0.4, 0.8]
    assert loaded["second"].tolist() == [0.2, 0.9, 0.7]


def test_prediction_loader_rejects_null_ids_and_key_mismatch(tmp_path, monkeypatch):
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    monkeypatch.setattr(diagnostic, "EXPERIMENT", tmp_path)
    frame = pd.DataFrame(
        {
            "id": ["a", "b"],
            "era": pd.Series([1, 1], dtype="int32"),
            "target_jupiter_60": [0.2, 0.3],
            "prediction": [0.4, 0.5],
        }
    )
    frame.to_parquet(prediction_dir / "first.parquet", index=False)
    mismatch = frame.copy()
    mismatch.loc[1, "target_jupiter_60"] = 0.9
    mismatch.to_parquet(prediction_dir / "second.parquet", index=False)
    with pytest.raises(ValueError, match="identical OOF support/targets"):
        diagnostic._load_predictions(["first", "second"])

    null_id = frame.copy()
    null_id.loc[0, "id"] = None
    null_id.to_parquet(prediction_dir / "null_id.parquet", index=False)
    with pytest.raises(ValueError, match="null ids"):
        diagnostic._load_predictions(["null_id"])


def test_score_command_records_custom_inputs_and_output(tmp_path):
    experiment_dir = tmp_path / "candidate predictions"
    cache_path = tmp_path / "neutralizer.parquet"
    output_dir = tmp_path / "diagnostics"

    command = diagnostic._score_command(
        cells=["baseline", "candidate"],
        baseline_cell="baseline",
        experiment_dir=experiment_dir,
        cache_path=cache_path,
        output_dir=output_dir,
    )

    assert "--cells" in command and "baseline,candidate" in command
    assert "--experiment-dir" in command and str(experiment_dir) in command
    assert "--neutralizer-cache" in command and str(cache_path) in command
    assert "--output-dir" in command and str(output_dir) in command
