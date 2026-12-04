import numpy as np
import pandas as pd
import pytest
from numerai_tools.scoring import gaussian, tie_kept_rank

from competition.benchmark_residual_experiment import (
    BENCHMARK, TARGET, align_benchmark, matched_eras, residual_labels,
)
from competition import refit_k512_2048_shadow as refit
from competition.replay_full_universe_capacity import dates


def test_residual_labels_keep_era_means_and_remove_only_benchmark_direction():
    frame = pd.DataFrame({'era': [1, 2, 1, 2, 1, 2], TARGET: [0.0, 1.0, 0.25, 0.0, 1.0, 0.5]})
    bench = pd.Series([0.2, 0.2, 0.8, 0.3, 0.4, 0.3], name=BENCHMARK)
    labels, eras = residual_labels(frame, bench)
    np.testing.assert_array_equal(eras.rows, [3, 3])
    for positions in frame.groupby('era').indices.values():
        direction = gaussian(tie_kept_rank(bench.iloc[positions].to_frame())).to_numpy()[:, 0]
        np.testing.assert_allclose(labels[positions].mean(), frame[TARGET].iloc[positions].mean(), atol=1e-7)
        np.testing.assert_allclose((direction - direction.mean()) @ labels[positions], 0, atol=1e-7)
    with pytest.raises(ValueError, match='index must match'):
        residual_labels(frame, bench.iloc[::-1])


def test_matched_support_excludes_missing_eras_and_rejects_partial_eras():
    keys = pd.DataFrame({'id': ['a', 'b', 'c', 'd'], 'era': [1, 1, 2, 2]}, index=[4, 1, 5, 2])
    bench = pd.DataFrame({'id': ['d', 'c'], 'era': [2, 2], BENCHMARK: [0.9, 0.4]})
    aligned = align_benchmark(keys, bench)
    pd.testing.assert_index_equal(aligned.index, keys.index)
    assert matched_eras(keys, aligned) == [2]
    np.testing.assert_array_equal(aligned.dropna(), [0.4, 0.9])
    with pytest.raises(ValueError, match='whole eras'):
        matched_eras(keys, align_benchmark(keys, bench.iloc[:1]))


def test_full_replay_restores_dates_split_across_row_groups(tmp_path):
    path = tmp_path / 'input.parquet'
    day = '2019-01-04'
    next_day = '2019-01-11'
    data = pd.DataFrame({'date': [day] * 3 + [next_day], 'numerai_ticker': ['B', 'A', 'C', 'B'], 'x': range(4)})
    data.to_parquet(path, row_group_size=2, index=False)
    (first, one), (second, two) = list(dates(path, ['x']))
    assert (first, second) == (day, next_day)
    assert one.index.tolist() == ['A', 'B', 'C']
    assert two.x.tolist() == [3]


def test_shadow_extension_keeps_eligible_physical_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(refit, 'PER_DATE', 2)
    day = '2024-01-05'
    later = '2024-01-12'
    path = tmp_path / 'validation.parquet'
    raw = pd.DataFrame({'date': [day] * 4 + [later], 'numerai_ticker': ['A', 'B', 'C', 'D', 'A'],
                        'data_type': ['validation'] * 5, TARGET: [0.5, np.nan, 0.25, 0.75, 1.0],
                        'feature_test': np.arange(5, dtype=np.int8)})
    raw.to_parquet(path, index=False, row_group_size=4)
    [result] = list(refit.extend_dates(path, '2023-12-29', day, ['feature_test']))
    eligible = raw.iloc[[0, 2, 3]].copy()
    eligible['_hash'] = pd.util.hash_pandas_object(eligible[['numerai_ticker', 'date']], index=False)
    expected = eligible.sort_values('_hash').head(2).sort_index()
    assert result.id.tolist() == (expected.date + ':' + expected.numerai_ticker).tolist()
    np.testing.assert_array_equal(result.feature_test, expected.feature_test)
