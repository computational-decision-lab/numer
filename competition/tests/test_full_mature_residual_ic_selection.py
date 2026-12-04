import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from competition.full_mature_residual_ic_selection import (
    _era_from_dates,
    _fast_per_era_feature_rank_ic,
    compute_mature_era_ics,
    feature_sha256,
)
from competition.fold_local_residual_ic_selection import per_era_feature_rank_ic


def _write_panel(path, rows):
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_era_mapping_requires_weekly_anchor():
    assert _era_from_dates(pd.Series(["2003-01-03", "2003-01-10"])).tolist() == [1, 2]
    with pytest.raises(ValueError, match="Friday weekly"):
        _era_from_dates(pd.Series(["2003-01-04"]))


def test_full_mature_scan_exact_key_alignment_and_cutoff(tmp_path):
    source = tmp_path / "source.parquet"
    benchmark = tmp_path / "benchmark.parquet"
    rows = []
    bench = []
    # Deliberately write row groups in reverse chronological order. The
    # selector must discover their era ownership instead of trusting file
    # order.
    for date in ("2026-08-07", "2003-01-10", "2003-01-03"):
        for ticker, value in (("AAA US", 0.2), ("BBB US", 0.8), ("CCC US", 0.5)):
            identifier = f"{date}:{ticker}"
            rows.append(
                {
                    "date": date,
                    "numerai_ticker": ticker,
                    "target_jupiter_60": value,
                    "f1": value + (0.1 if ticker == "AAA US" else 0.0),
                }
            )
            # Benchmark intentionally has no post-cutoff rows: those labels
            # must never enter the mature scan even if they are non-null.
            if date != "2026-08-07":
                bench.append({"id": identifier, "era": int(_era_from_dates(pd.Series([date]))[0]), "lgbm_jupiter_60": value})
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), source, row_group_size=3)
    pd.DataFrame(bench).to_parquet(benchmark, index=False)

    ics, summary = compute_mature_era_ics(
        source_paths=[source],
        benchmark_path=benchmark,
        feature_columns=["f1"],
        mature_cutoff="2026-07-31",
    )

    assert 1 in ics.index and 2 in ics.index
    assert 1232 not in ics.index
    assert summary["mature_cutoff"] == "2026-07-31"
    assert summary["selected_era_count"] == 2
    assert summary["mature_source_rows"] == 6


def test_feature_hash_is_order_sensitive():
    assert feature_sha256(["f1", "f2"]) != feature_sha256(["f2", "f1"])


def test_fast_rank_ic_matches_reference_for_discrete_and_continuous_columns():
    rng = np.random.default_rng(7)
    features = np.column_stack(
        [
            rng.integers(0, 5, size=200),
            rng.normal(size=200),
            rng.integers(0, 5, size=200).astype(float),
        ]
    )
    residual = rng.normal(size=200)
    expected = per_era_feature_rank_ic(features, residual)
    actual = _fast_per_era_feature_rank_ic(features, residual)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_fast_rank_ic_preserves_pairwise_missing_support():
    rng = np.random.default_rng(11)
    features = rng.integers(0, 5, size=(100, 2)).astype(float)
    features[::7, 0] = np.nan
    residual = rng.normal(size=100)
    expected = per_era_feature_rank_ic(features, residual)
    actual = _fast_per_era_feature_rank_ic(features, residual)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True)
