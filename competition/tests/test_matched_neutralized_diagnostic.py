"""Small synthetic checks; no real tournament scoring or model fitting."""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from competition import matched_neutralized_diagnostic as runner


@pytest.fixture
def score_inputs():
    rng = np.random.default_rng(17)
    index = pd.Index([f'id{i:03}' for i in range(80)])
    predictions = pd.DataFrame({'a': rng.integers(0, 5, 80), 'b': rng.normal(size=80)}, index=index)
    target = pd.Series(rng.choice([0., .25, .5, .75, 1.], 80), index=index)
    neutralizers = pd.DataFrame(rng.normal(size=(80, 4)), index=index)
    neutralizers[4] = neutralizers[0]
    neutralizers[5] = 1.
    benchmark = pd.Series(rng.normal(size=80), index=index)
    return predictions, target, neutralizers, benchmark


def test_batched_formula_matches_individual_formulas_with_ties_and_rank_deficiency(score_inputs):
    pred, target, neutralizers, benchmark = score_inputs
    actual = runner.score_group(pred.astype(np.float32), target, neutralizers, benchmark)
    expected = runner.formula.score_era(pred.astype(np.float32).astype(float), target, neutralizers, benchmark)
    for cell in pred:
        for metric in runner.METRICS:
            assert actual[cell][metric] == pytest.approx(expected[cell][metric], abs=1e-12)


@pytest.mark.parametrize('column', ['prediction', 'benchmark'])
def test_exactly_neutralized_prediction_or_benchmark_is_undefined(score_inputs, column):
    pred, target, neutralizers, benchmark = score_inputs
    source = pred[['a']] if column == 'prediction' else benchmark.to_frame('benchmark')
    neutralizers = runner.neutral.gaussian(runner.neutral.tie_kept_rank(source))
    with pytest.raises(ValueError, match='zero numerical residual'):
        runner.score_group(pred, target, neutralizers, benchmark)


@pytest.mark.parametrize('fault', ['target_constant', 'benchmark_constant', 'pred_constant', 'nan',
                                 'infinite_neutralizer', 'duplicate_id', 'reserved', 'duplicate_column', 'shuffle'])
def test_undefined_or_unaligned_scores_fail_without_filling_or_dropping(score_inputs, fault):
    pred, target, neutralizers, benchmark = score_inputs
    if fault == 'target_constant':
        target[:] = .5
    elif fault == 'benchmark_constant':
        benchmark[:] = 1
    elif fault == 'pred_constant':
        pred['a'] = 1
    elif fault == 'nan':
        pred.iloc[0, 0] = np.nan
    elif fault == 'infinite_neutralizer':
        neutralizers.iloc[0, 0] = np.inf
    elif fault == 'duplicate_id':
        pred.index = ['duplicate'] * len(pred)
    elif fault == 'reserved':
        pred = pred.rename(columns={'a': '__benchmark'})
    elif fault == 'duplicate_column':
        pred.columns = ['same', 'same']
    else:
        pred = pred.iloc[::-1]
    with pytest.raises(ValueError):
        runner.score_group(pred, target, neutralizers, benchmark)


def cache_fixture():
    dates = ['2019-01-04'] * 3 + ['2019-01-11'] * 3
    frame = pd.DataFrame({'date': dates, 'numerai_ticker': ['A', 'B', 'C'] * 2, 'n0': np.arange(6.)})
    keys = pd.DataFrame({'id': frame.date + ':' + frame.numerai_ticker, 'date': frame.date, 'era': [836] * 3 + [837] * 3})
    return frame, {'weekly': keys.loc[keys.id.str.endswith(':A')].copy(), 'slope': keys.loc[~keys.id.str.endswith(':C')].copy()}


def test_streams_distinct_supports_across_split_date_batches(tmp_path):
    frame, supports = cache_fixture()
    source = tmp_path / 'source.parquet'
    frame.to_parquet(source, index=False)
    output = tmp_path / 'frozen'
    output.mkdir()
    counts = runner.stream_neutralizers(source, supports, output, columns=['n0'], batch_size=2)
    assert counts == {'weekly': 2, 'slope': 4}
    for name, expected in supports.items():
        cache = pq.ParquetFile(output / f'{name}_neutralizers.parquet')
        assert cache.num_row_groups == 2
        actual = cache.read().to_pandas()
        assert set(actual.id) == set(expected.id)
        for i in range(cache.num_row_groups):
            assert cache.read_row_group(i).to_pandas().date.nunique() == 1


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'nonfinite', 'out_of_order'])
def test_stream_rejects_invalid_support_and_keeps_partial_evidence(tmp_path, fault):
    frame, supports = cache_fixture()
    if fault == 'missing':
        frame = frame.iloc[:-3]
    elif fault == 'duplicate':
        frame = pd.concat([frame.iloc[:4], frame.iloc[[3]], frame.iloc[4:]], ignore_index=True)
    elif fault == 'nonfinite':
        frame.loc[3, 'n0'] = np.inf
    else:
        frame = frame.iloc[::-1]
    source = tmp_path / 'source.parquet'
    frame.to_parquet(source, index=False)
    with pytest.raises(ValueError):
        runner.stream_neutralizers(source, supports, tmp_path, columns=['n0'], batch_size=2)
    if fault != 'out_of_order':
        assert (tmp_path / 'weekly_neutralizers.parquet').is_file()


def test_contrasts_never_pool_unchanged_fold0_with_weighted_fold1():
    records = []
    for support, cells in runner.CELLS.items():
        for era in range(836, 1097):
            date = pd.Timestamp('2003-01-03') + pd.Timedelta(weeks=era - 1)
            fold = int(era >= 940)
            for cell in cells:
                value = 999. if cell == 'weighted' and fold == 0 else (0.02 if cell in {'weighted', 'slope'} else 0.01)
                records.append({'support': support, 'cell': cell, 'era': era, 'date': str(date.date()),
                                'cv_fold': fold, 'rows': 1024 if support == 'weekly' else 2048,
                                'neutral_corr': value, 'neutral_bmc_proxy': value})
    result = runner.summarize_contrasts(pd.DataFrame(records))
    weighted = result['weighted_vs_weekly_fold1']
    assert weighted['coverage'] == {'rows': 160768, 'eras': 157, 'fraction': 1.0}
    assert weighted['metrics']['neutral_bmc_proxy']['paired']['mean_delta'] == pytest.approx(.01)
    assert set(weighted['metrics']['neutral_bmc_proxy']['fold_deltas']) == {'1'}
    assert result['slope_vs_p0']['coverage']['rows'] == 534528
    assert result['weekly_vs_p0']['coverage']['rows'] == 267264
    json.dumps(result, allow_nan=False)


def test_prepare_failure_is_preserved_and_directory_cannot_be_reused(tmp_path, monkeypatch):
    output = tmp_path / 'diagnostic'
    def fail():
        raise ValueError('synthetic invalid inputs')
    monkeypatch.setattr(runner, 'sources_and_predictions', fail)
    with pytest.raises(ValueError, match='synthetic'):
        runner.prepare(output, tmp_path / 'no-source')
    assert json.loads((output / 'prepare_failure.json').read_text())['type'] == 'ValueError'
    with pytest.raises(FileExistsError):
        runner.prepare(output, tmp_path / 'no-source')


def test_preparation_hashes_cannot_override_earlier_preregistration(tmp_path, monkeypatch):
    artifact = tmp_path / 'frozen.parquet'
    artifact.write_bytes(b'synthetic original')
    original = runner.p0.sha256_file(artifact)
    reg = {'version': runner.VERSION, **runner.base.FLAGS, 'runtime': {'test': True},
           'contrasts': runner.CONTRASTS, 'bootstrap': runner.base.BOOTSTRAP,
           'cells': runner.CELLS, 'target': runner.TARGET, 'neutralizer_columns': runner.neutral.NEUTRALIZER_COLUMNS,
           'formula': runner.formula.SCORING_FORMULA, 'sources_sha256': {},
           'frozen_before_cache_sha256': {str(artifact): original}}
    reg['registration_sha256'] = runner.p0.canonical_hash(reg)
    prepared = {'registration_sha256': reg['registration_sha256'], 'frozen_sha256': {str(artifact): 'changed'}}
    (tmp_path / 'PREREGISTRATION.json').write_text(json.dumps(reg))
    (tmp_path / 'PREPARATION.json').write_text(json.dumps(prepared))
    monkeypatch.setattr(runner.p0, 'runtime', lambda: {'test': True})
    with pytest.raises(ValueError, match='overlapping frozen hashes disagree'):
        runner.load_registration(tmp_path)
