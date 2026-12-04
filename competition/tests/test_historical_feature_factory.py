import numpy as np
import pandas as pd
import pytest

from competition.historical_feature_factory import (
    transform_history,
    write_feature_chunks,
    write_temporal_feature_chunks,
)


def _frame(values_a, values_b=None):
    rows = []
    values_b = values_b if values_b is not None else values_a
    for ticker, values in (("AAA US", values_a), ("BBB US", values_b)):
        for i, value in enumerate(values):
            date = pd.Timestamp("2020-01-03", tz="UTC") + pd.Timedelta(weeks=i)
            rows.append({"numerai_ticker": ticker, "date": date, "f": value})
    return pd.DataFrame(rows)


def test_history_transforms_are_grouped_and_keep_short_history_missing():
    frame = _frame([1, 2, 3, 4], [4, 3, 2, 1])
    result = transform_history(frame, ["f"], short_window=2, long_window=3, min_periods=3)
    aaa = result[result.numerai_ticker == "AAA US"].sort_values("date")
    assert aaa["f__hist_rank_52w"].iloc[:2].isna().all()
    assert aaa["f__hist_rank_52w"].iloc[2] == pytest.approx((2 + 0.5) / 3)
    assert aaa["f__mean_delta_13_52w"].iloc[2] == pytest.approx(0.5)
    assert aaa["f__weeks_since_high_52w"].iloc[2] == 0
    assert aaa["f__staleness_w"].iloc[2] == 0
    bbb = result[result.numerai_ticker == "BBB US"].sort_values("date")
    assert bbb["f__hist_rank_52w"].iloc[2] == pytest.approx((0 + 0.5) / 3)


def test_future_change_does_not_change_prior_output():
    base = _frame([1, 2, 3, 4], [4, 3, 2, 1])
    changed = _frame([1, 2, 3, 4, 100], [4, 3, 2, 1, 100])
    left = transform_history(base, ["f"], short_window=2, long_window=3, min_periods=1)
    right = transform_history(changed, ["f"], short_window=2, long_window=3, min_periods=1)
    prior = right[right.date <= "2020-01-24"].reset_index(drop=True)
    assert np.allclose(
        left[["f__hist_rank_52w", "f__mean_delta_13_52w", "f__weeks_since_high_52w", "f__staleness_w"]].to_numpy(),
        prior[["f__hist_rank_52w", "f__mean_delta_13_52w", "f__weeks_since_high_52w", "f__staleness_w"]].to_numpy(),
        equal_nan=True,
    )


def test_missing_values_reset_staleness_and_do_not_become_zero():
    frame = _frame([1.0, 1.0, np.nan, 2.0], [1.0, 2.0, 2.0, 2.0])
    result = transform_history(frame, ["f"], short_window=2, long_window=3, min_periods=1)
    aaa = result[result.numerai_ticker == "AAA US"].sort_values("date")
    assert pd.isna(aaa["f__staleness_w"].iloc[2])
    assert aaa["f__staleness_w"].iloc[3] == 0


def test_missing_ticker_weeks_use_elapsed_calendar_weeks():
    frame = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US", "AAA US", "AAA US"],
            "date": pd.to_datetime(["2020-01-03", "2020-01-10", "2020-01-24"], utc=True),
            "f": [4.0, 2.0, 2.0],
        }
    )
    result = transform_history(frame, ["f"], short_window=3, long_window=4, min_periods=2)
    current = result.iloc[-1]
    assert current["f__hist_rank_52w"] == pytest.approx(1 / 3)
    assert current["f__mean_delta_13_52w"] == pytest.approx(2.0 - 8.0 / 3.0)
    assert current["f__weeks_since_high_52w"] == 3
    assert current["f__staleness_w"] == 0


def test_staleness_counts_consecutive_weeks_and_restarts_after_a_gap():
    frame = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"] * 4,
            "date": pd.to_datetime(
                ["2020-01-03", "2020-01-10", "2020-01-17", "2020-01-31"], utc=True
            ),
            "f": [2.0, 2.0, 2.0, 2.0],
        }
    )
    result = transform_history(frame, ["f"], short_window=2, long_window=3, min_periods=1)
    assert result["f__staleness_w"].tolist() == [0.0, 1.0, 2.0, 0.0]


def test_daily_rows_do_not_satisfy_a_52_week_history_requirement():
    dates = pd.date_range("2020-01-01", periods=60, freq="D", tz="UTC")
    frame = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"] * len(dates),
            "date": dates,
            "f": np.arange(len(dates), dtype=float),
        }
    )
    result = transform_history(frame, ["f"], short_window=13, long_window=52, min_periods=52)
    assert result["f__hist_rank_52w"].isna().all()
    assert result["f__weeks_since_high_52w"].isna().all()


def test_accelerator_matches_reference_with_irregular_ticker_dates():
    frame = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"] * 8,
            "date": pd.to_datetime(
                ["2020-01-03", "2020-01-10", "2020-01-24", "2020-01-31",
                 "2020-02-07", "2020-02-14", "2020-02-21", "2020-02-28"],
                utc=True,
            ),
            "f": [4, 2, 2, 2, 1, 3, 0, 4],
        }
    )
    reference = transform_history(frame, ["f"], short_window=3, long_window=4, min_periods=3, backend="reference")
    accelerated = transform_history(frame, ["f"], short_window=3, long_window=4, min_periods=3, backend="binned_numba")
    columns = [column for column in reference if column.startswith("f__")]
    assert np.allclose(reference[columns], accelerated[columns], equal_nan=True)


def test_duplicate_key_is_rejected():
    frame = _frame([1, 2], [2, 3])
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        transform_history(frame, ["f"], short_window=1, long_window=1, min_periods=1)


def test_binned_accelerator_matches_reference():
    frame = _frame([0, 1, 4, 2, 3, 3, 1], [4, 3, 2, 1, 0, 0, 4])
    reference = transform_history(
        frame, ["f"], short_window=2, long_window=4, min_periods=4, backend="reference"
    )
    accelerated = transform_history(
        frame, ["f"], short_window=2, long_window=4, min_periods=4, backend="binned_numba"
    )
    generated = [column for column in reference if column.startswith("f__")]
    assert np.allclose(reference[generated], accelerated[generated], equal_nan=True)


def test_chunk_writer_preserves_key_and_writes_manifest(tmp_path):
    frame = _frame([0, 1, 2, 3, 4], [4, 3, 2, 1, 0])
    source = tmp_path / "source.parquet"
    output = tmp_path / "chunks"
    frame.to_parquet(source, index=False)
    manifest = write_feature_chunks(
        source,
        output,
        ["f"],
        chunk_size=1,
        long_window=3,
        short_window=2,
        min_periods=3,
        backend="binned_numba",
    )
    assert manifest["generated_features"] == 4
    assert (output / "manifest.json").is_file()
    chunk = pd.read_parquet(output / "features-0000.parquet")
    assert list(chunk.columns) == [
        "numerai_ticker",
        "date",
        "f",
        "f__hist_rank_52w",
        "f__mean_delta_13_52w",
        "f__weeks_since_high_52w",
        "f__staleness_w",
    ]
    assert manifest["version"] == "unity-history-features-v2"
    assert manifest["dataset_version"] == "v6.0"
    assert len(manifest["feature_schema_hash"]) == 64


def test_binned_backend_rejects_non_binned_values():
    frame = _frame([0.1, 1.0, 2.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="complete integral 0-4"):
        transform_history(frame, ["f"], backend="binned_numba", short_window=1, long_window=2, min_periods=1)


def test_temporal_chunks_match_full_transform_and_carry_staleness(tmp_path):
    dates = pd.date_range("2020-01-03", periods=12, freq="7D", tz="UTC")
    frame = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"] * len(dates) + ["BBB US"] * len(dates),
            "date": list(dates) + list(dates),
            # AAA remains unchanged across multiple date tiles.  Its
            # staleness value must continue across the tile boundary.
            "f": [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
            + [4, 3, 2, 1, 0, 4, 3, 2, 1, 0, 4, 3],
        }
    )
    source = tmp_path / "source.parquet"
    output = tmp_path / "temporal"
    frame.to_parquet(source, index=False)

    expected = transform_history(
        frame,
        ["f"],
        short_window=2,
        long_window=4,
        min_periods=4,
        backend="reference",
    ).sort_values(["numerai_ticker", "date"]).reset_index(drop=True)
    manifest = write_temporal_feature_chunks(
        source,
        output,
        ["f"],
        chunk_size_features=1,
        dates_per_chunk=3,
        short_window=2,
        long_window=4,
        min_periods=4,
        backend="reference",
    )
    assert manifest["date_block_count"] == 4
    assert manifest["feature_block_count"] == 1
    tiles = [
        pd.read_parquet(path)
        for path in sorted((output / "features-0000").glob("dates-*.parquet"))
    ]
    actual = pd.concat(tiles, ignore_index=True).sort_values(
        ["numerai_ticker", "date"]
    ).reset_index(drop=True)
    generated = [column for column in expected if column.startswith("f__")]
    assert np.allclose(actual[generated], expected[generated], equal_nan=True)
    aaa = actual[actual["numerai_ticker"] == "AAA US"].reset_index(drop=True)
    assert aaa["f__staleness_w"].iloc[5] == 5
    assert all(tile["output"]["rows"] > 0 for tile in manifest["chunks"])

    sliced_output = tmp_path / "temporal-slice"
    sliced_manifest = write_temporal_feature_chunks(
        source,
        sliced_output,
        ["f"],
        chunk_size_features=1,
        dates_per_chunk=3,
        short_window=2,
        long_window=4,
        min_periods=4,
        backend="reference",
        date_start="2020-02-07",
        date_end="2020-03-20",
    )
    sliced_paths = sorted((sliced_output / "features-0000").glob("dates-*.parquet"))
    sliced = pd.concat([pd.read_parquet(path) for path in sliced_paths], ignore_index=True)
    expected_slice = expected[
        (expected["date"] >= "2020-02-07") & (expected["date"] <= "2020-03-20")
    ].reset_index(drop=True)
    sliced = sliced.sort_values(["numerai_ticker", "date"]).reset_index(drop=True)
    assert np.allclose(sliced[generated], expected_slice[generated], equal_nan=True)
    assert sliced_manifest["date_range"]["state_replay_start"] == "2020-01-03"


def test_temporal_chunks_support_multiple_feature_blocks(tmp_path):
    dates = pd.date_range("2021-01-01", periods=6, freq="7D", tz="UTC")
    frame = pd.DataFrame(
        {
            "numerai_ticker": ["AAA US"] * len(dates),
            "date": dates,
            "f": [0, 1, 2, 3, 4, 0],
            "g": [4, 4, 3, 3, 2, 2],
        }
    )
    source = tmp_path / "source.parquet"
    output = tmp_path / "temporal"
    frame.to_parquet(source, index=False)
    manifest = write_temporal_feature_chunks(
        source,
        output,
        ["f", "g"],
        chunk_size_features=1,
        dates_per_chunk=2,
        short_window=1,
        long_window=2,
        min_periods=2,
        backend="binned_numba",
    )
    assert manifest["feature_block_count"] == 2
    assert manifest["date_block_count"] == 3
    assert len(manifest["chunks"]) == 6
    for feature_block in ("features-0000", "features-0001"):
        paths = sorted((output / feature_block).glob("dates-*.parquet"))
        assert len(paths) == 3
        assert all(len(pd.read_parquet(path)) == 2 for path in paths)
