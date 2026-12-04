"""Integrity tests only: no model is fitted and no experiment job is launched."""
import copy
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from competition import full_support_recipe_diagnostic as diagnostic


@pytest.fixture(autouse=True)
def prohibit_training(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('integrity tests must not fit or launch a worker')
    monkeypatch.setattr(lgb.LGBMRegressor, 'fit', forbidden)
    monkeypatch.setattr(diagnostic.subprocess, 'run', forbidden)


@pytest.fixture
def support():
    return pd.DataFrame({
        'id': ['2020-01-03:a', '2020-01-03:b', '2020-01-10:c', '2020-01-10:d'],
        'date': ['2020-01-03'] * 2 + ['2020-01-10'] * 2,
        'era': [836, 836, 837, 837], 'cv_fold': [0] * 4,
        diagnostic.TARGET: np.array([.25, .5, .75, 1], dtype=np.float32),
        'prediction': np.array([.123456789123, .345678901234, .567890123456, .789012345678]),
    })


def test_prediction_tolerance_is_strict_and_rejects_float32_rounding(support):
    gate, _ = diagnostic.prediction_comparison(support, support)
    assert gate['passed'] and gate['max_abs_error'] == 0
    near = support.assign(prediction=support.prediction + 5e-13)
    assert diagnostic.prediction_comparison(near, support)[0]['passed']
    outside = support.copy()
    outside.loc[0, 'prediction'] += 2e-12
    gate, by_era = diagnostic.prediction_comparison(outside, support)
    assert not gate['passed'] and gate['rows_outside_tolerance'] == 1
    assert by_era.loc[836, 'rows_outside_tolerance'] == 1
    rounded = support.assign(prediction=support.prediction.astype('float32').astype('float64'))
    assert not diagnostic.prediction_comparison(rounded, support)[0]['passed']


@pytest.mark.parametrize('column,value', [('id', 'other'), ('date', '2020-01-04'),
    ('era', 838), ('cv_fold', 1), (diagnostic.TARGET, .125)])
def test_exact_support_rejects_metadata_drift(support, column, value):
    changed = support.copy()
    changed.loc[0, column] = value
    with pytest.raises(ValueError, match='support values'):
        diagnostic.exact_support(changed, support)


def test_exact_support_rejects_reordering_only_when_order_is_required(support):
    diagnostic.exact_support(support.iloc[::-1], support)
    with pytest.raises(ValueError, match='source row order'):
        diagnostic.exact_support(support.iloc[::-1], support, ordered=True)
    with pytest.raises(ValueError, match='duplicate support'):
        diagnostic.exact_support(pd.concat([support, support.iloc[:1]]), support)


def test_row_error_artifact_preserves_raw_float64(support):
    changed = support.copy()
    changed.loc[1, 'prediction'] += 1e-8
    rows = diagnostic.prediction_comparison_rows(changed.iloc[::-1], support)
    assert rows.reproduced_prediction.dtype == np.float64
    assert rows.historical_prediction.dtype == np.float64
    assert rows.within_tolerance.tolist() == [True, False, True, True]
    assert rows.loc[1, 'error'] == changed.loc[1, 'prediction'] - support.loc[1, 'prediction']


@pytest.mark.parametrize('entry', ['require', 'stage', 'fit', 'predict'])
def test_every_p1_entry_recomputes_failed_p0_despite_forged_pass(tmp_path, monkeypatch, support, entry):
    (tmp_path / 'predictions').mkdir()
    support.to_parquet(tmp_path / 'predictions' / f'{diagnostic.REFERENCE_NAME}.parquet', index=False)
    (tmp_path / 'P0_REPRODUCTION.json').write_text('{"passed": true}')
    registration = {'registration_sha256': 'test'}
    changed = support.assign(prediction=support.prediction + 1e-6)
    monkeypatch.setattr(diagnostic, 'load_registration', lambda path: registration)
    monkeypatch.setattr(diagnostic, 'collect_stage', lambda *args: (changed, [], []))
    with pytest.raises(ValueError, match='P1 is prohibited'):
        if entry == 'require':
            diagnostic.require_p0_pass(tmp_path, registration)
        elif entry == 'stage':
            diagnostic.run_stage(tmp_path, 'p1')
        elif entry == 'fit':
            diagnostic.fit_worker(tmp_path, 'p1', 0)
        else:
            diagnostic.predict_worker(tmp_path, 'p1', 0)


def _resign(manifest):
    manifest.pop('manifest_sha256', None)
    manifest['manifest_sha256'] = diagnostic.canonical_hash(manifest)
    return manifest


@pytest.fixture
def manifest_case():
    # Only existing fold0 manifest and feature metadata are decoded, no labels.
    manifest = json.loads((diagnostic.NEW / 'manifests/fold_0_k512.json').read_text())
    fold = {'fold': 0, 'validation_era_min': 836, 'validation_era_max': 939,
            'validation_eras': list(range(836, 940))}
    allowed = set(json.loads(diagnostic.FEATURES_JSON.read_text())['feature_sets']['all'])
    feature_hash = diagnostic.sha256_file(diagnostic.FEATURES_JSON)
    return manifest, fold, allowed, feature_hash


def test_existing_manifest_passes_without_training(manifest_case):
    manifest, fold, allowed, feature_hash = manifest_case
    assert len(diagnostic.validate_new_manifest(manifest, fold, allowed, feature_hash)) == 512


@pytest.mark.parametrize('mutation', ['final', 'fold2', 'future', 'promote', 'feature_order'])
def test_manifest_rejects_final_fold2_future_and_lineage_drift(manifest_case, mutation):
    manifest, fold, allowed, feature_hash = copy.deepcopy(manifest_case)
    if mutation == 'final':
        manifest['kind'] = 'final_training_selection'
    elif mutation == 'fold2':
        manifest['fold'] = fold['fold'] = 2
    elif mutation == 'future':
        manifest['selection_eras'].append(823)
        manifest['selection_era_max'] = 823
        manifest['selection_era_count'] += 1
    elif mutation == 'promote':
        manifest['production_promotion'] = True
    else:
        manifest['feature_order'][0], manifest['feature_order'][1] = manifest['feature_order'][1], manifest['feature_order'][0]
    _resign(manifest)
    with pytest.raises(ValueError):
        diagnostic.validate_new_manifest(manifest, fold, allowed, feature_hash)


def test_attempts_are_immutable_and_cells_bounded(tmp_path):
    path = tmp_path / 'attempt.json'
    args = {'stage': 'p0', 'fold': 0, 'kind': 'fit', 'registration': {'registration_sha256': 'fixed'}}
    diagnostic.begin_attempt(path, **args)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        diagnostic.begin_attempt(path, **args)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match='undeclared'):
        diagnostic.begin_attempt(tmp_path / 'fold2.json', **{**args, 'fold': 2})


def _registration(tmp_path, monkeypatch):
    source = tmp_path / 'source.txt'
    source.write_text('frozen source')
    monkeypatch.setattr(diagnostic, 'runtime', lambda: {'test_version': 1})
    data = {'params': diagnostic.PARAMS, 'cells': diagnostic.CELLS,
            'p0_gate': {'atol': diagnostic.ATOL, 'rtol': diagnostic.RTOL},
            'runtime': diagnostic.runtime(), 'folds': [{'fold': 0}, {'fold': 1}],
            'sources_sha256': {str(source): diagnostic.sha256_file(source)}, 'frozen_files_sha256': {}}
    data['registration_sha256'] = diagnostic.canonical_hash(data)
    (tmp_path / 'PREREGISTRATION.json').write_text(json.dumps(data))
    return source, data


@pytest.mark.parametrize('drift', ['input', 'runtime', 'tolerance', 'params'])
def test_registration_rejects_drift(tmp_path, monkeypatch, drift):
    source, data = _registration(tmp_path, monkeypatch)
    assert diagnostic.load_registration(tmp_path) == data
    if drift == 'input':
        source.write_text('modified')
    elif drift == 'runtime':
        monkeypatch.setattr(diagnostic, 'runtime', lambda: {'test_version': 2})
    else:
        data.pop('registration_sha256')
        if drift == 'tolerance':
            data['p0_gate']['atol'] = 1e-6
        else:
            data['params'] = {**data['params'], 'max_bin': 63}
        data['registration_sha256'] = diagnostic.canonical_hash(data)
        (tmp_path / 'PREREGISTRATION.json').write_text(json.dumps(data))
    with pytest.raises(ValueError):
        diagnostic.load_registration(tmp_path)


def test_compact_matrix_preserves_values_nan_and_feature_order():
    frame = pd.DataFrame({'integer': np.array([0, -1, 4], dtype='int8'),
                          'float': np.array([.25, np.nan, 1], dtype='float32')})
    matrix = diagnostic.float32_matrix(frame, ['float', 'integer'])
    assert matrix.dtype == np.float32 and matrix.flags.f_contiguous
    np.testing.assert_array_equal(matrix[:, 0], frame['float'].to_numpy())
    np.testing.assert_array_equal(matrix[:, 1], frame.integer.to_numpy())
    wrapper = pd.DataFrame(matrix, columns=['float', 'integer'], copy=False)
    assert np.shares_memory(wrapper.to_numpy(copy=False), matrix)
    with pytest.raises(ValueError, match='dtype drift'):
        diagnostic.float32_matrix(frame.astype({'float': 'float64'}), ['float'])
    with pytest.raises(ValueError, match='infinite'):
        diagnostic.float32_matrix(frame.assign(float=np.array([0, np.inf, 1], dtype='float32')), ['float'])


def test_streamed_era_projection_preserves_physical_order_and_batch_bound(tmp_path, support):
    source = pd.concat([support.assign(era=839), support.assign(era=836),
                        support.assign(era=840), support.assign(era=837)], ignore_index=True)
    source['id'] = ['row_' + str(i) for i in range(len(source))]
    source['feature_a'] = np.arange(len(source), dtype='int8')
    source['unused'] = np.arange(len(source), dtype='float64')
    path = tmp_path / 'source.parquet'
    pq.write_table(pa.Table.from_pandas(source, preserve_index=False), path, row_group_size=4)
    assert diagnostic.selected_row_groups(path, [836, 837]) == [1, 3]
    batches = list(diagnostic.feature_batches(path, [836, 837], ['feature_a'], batch_size=3))
    assert max(map(len, batches)) <= 3
    actual = pd.concat(batches, ignore_index=True)
    expected = source.loc[source.era.isin([836, 837]), diagnostic.KEY_COLUMNS + ['feature_a']].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected)
    assert 'unused' not in actual
