import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from competition import sampling_bridge_diagnostic as bridge


def _predictions():
    frame = pd.DataFrame({
        'id': [f'id_{index:02d}' for index in range(16)],
        'era': np.repeat([100, 101, 102, 103], 4),
        bridge.TARGET: np.tile([0.0, 0.25, 0.75, 1.0], 4),
        'cv_fold': np.repeat([0, 1], 8),
        'prediction': np.tile([0.1, 0.4, 0.5, 0.9], 4),
    })
    return frame


def test_support_accepts_row_permutation_and_equivalent_parquet_dtypes():
    frame = _predictions()
    reference = frame.astype({
        'id': 'string[python]', 'era': 'Int32',
        bridge.TARGET: 'Float32', 'cv_fold': 'int16',
    }).sample(frac=1, random_state=17)
    bridge.require_same_support(frame, reference)
    bridge.require_same_support(reference, frame)


@pytest.mark.parametrize('column,value', [
    ('id', 'different_id'), ('era', 111), ('cv_fold', 1),
    (bridge.TARGET, 1e-12),
])
def test_support_rejects_exact_value_or_alignment_changes(column, value):
    frame = _predictions()
    changed = frame.copy()
    changed.loc[0, column] = value
    with pytest.raises(ValueError, match='support differs'):
        bridge.require_same_support(frame, changed)


@pytest.mark.parametrize('column', ['era', 'cv_fold', bridge.TARGET])
def test_support_rejects_values_assigned_to_wrong_ids(column):
    frame = _predictions()
    changed = frame.copy()
    changed[column] = np.roll(changed[column].to_numpy(), 1)
    with pytest.raises(ValueError, match='support differs'):
        bridge.require_same_support(frame, changed)


def test_support_rejects_missing_duplicate_null_and_empty_keys():
    frame = _predictions()
    for changed in [frame.iloc[:-1], pd.concat([frame, frame.iloc[[0]]]),
                    frame.assign(id=None), frame.iloc[:0]]:
        with pytest.raises(ValueError):
            bridge.require_same_support(frame, changed)


def _saved_experiment(tmp_path, monkeypatch):
    output = tmp_path / 'existing'
    for directory in ['models', 'predictions']:
        (output / directory).mkdir(parents=True, exist_ok=True)
    fits = []
    for name in bridge.CONFIGS:
        prediction = _predictions()
        for fold in [0, 1]:
            model = output / 'models' / f'{name}_fold{fold}.txt'
            model.write_text(f'immutable fitted model {name} {fold}')
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            prediction.loc[prediction.cv_fold.eq(fold), 'model_sha256'] = digest
            prediction.loc[prediction.cv_fold.eq(fold), 'feature_manifest_sha256'] = f'frozen_fold_{fold}'
            fits.append({
                'candidate': name, 'fold': fold, 'train_rows': 8,
                'valid_rows': 8, 'model_sha256': digest,
                'feature_manifest_sha256': f'frozen_fold_{fold}',
            })
        prediction.to_parquet(output / 'predictions' / f'{name}.parquet', index=False)
    (output / 'fit_progress.json').write_text(json.dumps(fits))
    reference = tmp_path / 'reference.parquet'
    _predictions().astype({'id': 'string[python]'}).to_parquet(reference, index=False)
    benchmark = tmp_path / 'benchmark.parquet'
    frame = _predictions()
    frame[['id', 'era']].assign(**{bridge.BENCHMARK: frame.prediction}).to_parquet(benchmark, index=False)
    monkeypatch.setattr(bridge, 'REFERENCE_PATH', reference)
    monkeypatch.setattr(bridge, 'BENCHMARK_PATH', benchmark)
    monkeypatch.setattr(bridge, 'DATA_PATH', tmp_path / 'not_available_or_needed.parquet')
    return output, fits


def test_recovery_cli_rebuilds_reports_without_training_or_overwriting_artifacts(tmp_path, monkeypatch):
    output, fits = _saved_experiment(tmp_path, monkeypatch)
    protected = [*output.joinpath('models').glob('*'), *output.joinpath('predictions').glob('*'), output / 'fit_progress.json']
    original = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in protected}
    calls = []

    monkeypatch.setattr(bridge, 'run', lambda *args: pytest.fail('recovery must not train'))
    monkeypatch.setattr(bridge, 'read_selected', lambda *args: pytest.fail('recovery must not read training features'))

    def metrics(frame, benchmark):
        return {'corr_mean': 0.02, 'bmc_mean': 0.01,
                'bmc_last_200_eras': {'mean': 0.012},
                'spearman_with_benchmark_mean': 0.2, 'bmc': {'max_drawdown': 0.04}}

    def scores(frame, benchmark):
        index = sorted(frame.era.unique())
        return pd.DataFrame({'corr': [0.01, 0.02, 0.03, 0.04],
                             'bmc': [0.02, -0.01, 0.03, 0.04],
                             'cv_fold': [0, 0, 1, 1]}, index=pd.Index(index, name='era'))

    def bootstrap(candidate, control, **kwargs):
        calls.append(kwargs)
        return {'mean_delta': 0.0, 'interval': [-0.01, 0.01]}

    monkeypatch.setattr(bridge, 'evaluate_predictions', metrics)
    monkeypatch.setattr(bridge, 'per_era_scores', scores)
    monkeypatch.setattr(bridge, 'moving_block_bootstrap_delta', bootstrap)
    assert bridge.main(['--output-dir', str(output), '--summarize-existing']) == 0
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['summarized_existing'] is True
    assert summary['fits'] == fits
    assert summary['support_rows'] == 16 and summary['support_eras'] == 4
    assert set(summary['scores']) == {*bridge.CONFIGS, bridge.REFERENCE_NAME}
    assert summary['official_nmmc'] is None
    assert summary['selection_eligible'] is False
    assert summary['submission_performed'] is False
    assert (output / 'experiment.md').is_file()
    assert (output / 'plots' / 'cumulative_corr_bmc.png').is_file()
    assert len(calls) == 6
    for index, options in enumerate(calls):
        assert options['n_resamples'] == 4000 and options['seed'] == 20261111
        if index % 2:
            assert options['confidence'] == 1 - .05 / len(bridge.CONTRASTS)
        else:
            assert 'confidence' not in options
    for path, (content, timestamp) in original.items():
        assert path.read_bytes() == content
        assert path.stat().st_mtime_ns == timestamp
    # Rebuilding a completed report is supported; prediction snapshots remain
    # untouched, including the reference snapshot written on the first pass.
    reference_snapshot = output / 'predictions' / f'{bridge.REFERENCE_NAME}.parquet'
    snapshot = (reference_snapshot.read_bytes(), reference_snapshot.stat().st_mtime_ns)
    bridge.summarize_existing(output)
    assert (reference_snapshot.read_bytes(), reference_snapshot.stat().st_mtime_ns) == snapshot


def test_recovery_rejects_incomplete_predictions_without_starting_training(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, 'run', lambda *args: pytest.fail('recovery must not train'))
    with pytest.raises(FileNotFoundError, match='incomplete experiment'):
        bridge.main(['--output-dir', str(tmp_path), '--summarize-existing'])


@pytest.mark.parametrize('corruption', ['count', 'duplicate_fit', 'model', 'prediction_hash'])
def test_recovery_rejects_inconsistent_saved_fits(tmp_path, monkeypatch, corruption):
    output, fits = _saved_experiment(tmp_path, monkeypatch)
    if corruption == 'count':
        fits[0]['valid_rows'] += 1
    elif corruption == 'duplicate_fit':
        fits.append(fits[0])
    elif corruption == 'model':
        (output / 'models' / 'legacy_head256_fold0.txt').write_text('changed')
    else:
        path = output / 'predictions' / 'legacy_head256.parquet'
        frame = pd.read_parquet(path)
        frame.loc[0, 'model_sha256'] = 'changed'
        frame.to_parquet(path, index=False)
    (output / 'fit_progress.json').write_text(json.dumps(fits))
    with pytest.raises(ValueError, match='fit_progress'):
        bridge.summarize_existing(output)
    assert not (output / 'summary.json').exists()
