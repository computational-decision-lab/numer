"""Synthetic calendar-weight and provenance regressions; no tournament fitting."""
import json

import numpy as np
import pandas as pd
import pytest

from competition import production_temporal_weight_validation as runner


def test_weights_restore_original_recent_share_preserving_total_hessian_scale():
    dates = pd.Series(['2018-12-28'] * (835 * 3) + ['2019-01-04'] * (91 * 3))
    weights = runner.temporal_weights(dates)
    assert weights.dtype == np.float64
    assert weights.sum() == pytest.approx(len(dates), abs=1e-9)
    assert weights[-1] / weights[0] == pytest.approx(835 / 209)
    assert weights[-273:].sum() / weights.sum() == pytest.approx(91 / 300)
    shuffled = dates.sample(frac=1, random_state=17)
    np.testing.assert_allclose(runner.temporal_weights(shuffled), weights[shuffled.index], rtol=1e-14)


def test_boundary_is_fixed_calendar_cutoff_not_latest_training_date():
    weights = runner.temporal_weights(['2018-12-31', '2019-01-01', '2020-09-25'])
    assert weights[1] == weights[2]
    assert weights[0] / weights[1] == pytest.approx(209 / 835)
    np.testing.assert_array_equal(runner.temporal_weights(['2003-01-03', '2018-09-28']), np.ones(2))


@pytest.mark.parametrize('dates', [[], [None], ['not-a-date'], ['2019-01-01T00:00:00Z']])
def test_invalid_training_dates_are_rejected(dates):
    with pytest.raises((ValueError, TypeError)):
        runner.temporal_weights(dates)


def failed_summaries():
    shared = {'status': 'COMPLETED_CONSUMED_DIAGNOSTIC', **runner.base.FLAGS}
    return ({**shared, 'historically_supported_recipe_improvement': False},
            {**shared, 'historically_supported_slope_improvement': False})


def test_only_two_completed_failed_local_diagnostics_unlock_prepare():
    production, slope = failed_summaries()
    runner.require_failed_diagnostics(production, slope)
    for field, value in [('status', 'RUNNING'), ('production_promotion', True),
                         ('submission_performed', True), ('stake_performed', True), ('official_nmmc', .1),
                         ('historically_supported_slope_improvement', True)]:
        with pytest.raises(ValueError):
            runner.require_failed_diagnostics(production, {**slope, field: value})
    with pytest.raises(ValueError):
        runner.require_failed_diagnostics(production, {})


def support_frame():
    return pd.DataFrame({'id': ['a', 'b'], 'date': ['2021-01-08'] * 2, 'era': [940] * 2,
                         'numerai_ticker': ['X', 'Y'], runner.base.TARGET: [.25, .75],
                         'cv_fold': [1] * 2, 'prediction': [.1, .9], 'p0_replayed': [.2, .8]})


@pytest.mark.parametrize('fault', ['shuffle', 'target', 'ticker', 'date', 'fold', 'duplicate', 'nonfinite'])
def test_comparison_cannot_silently_change_support_or_labels(fault):
    expected = support_frame()
    actual = expected.copy()
    if fault == 'shuffle':
        actual = actual.iloc[::-1]
    elif fault == 'target':
        actual.loc[0, runner.base.TARGET] = .9
    elif fault == 'ticker':
        actual.loc[0, 'numerai_ticker'] = 'WRONG'
    elif fault == 'date':
        actual.loc[0, 'date'] = '2022-01-01'
    elif fault == 'fold':
        actual.loc[0, 'cv_fold'] = 0
    elif fault == 'duplicate':
        actual.loc[0, 'id'] = 'b'
    else:
        actual.loc[0, 'prediction'] = np.nan
    runner.verify_prediction_support(expected, expected, 1)
    with pytest.raises(ValueError):
        runner.verify_prediction_support(actual, expected, 1)


def test_existing_output_is_immutable_before_reading_inputs(tmp_path):
    with pytest.raises(FileExistsError):
        runner.prepare(tmp_path, tmp_path / 'absent', tmp_path / 'absent')


def test_changed_frozen_file_is_rejected_before_fitting(tmp_path, monkeypatch):
    source = tmp_path / 'source.txt'
    source.write_text('original')
    reg = {'version': runner.VERSION, **runner.base.FLAGS, 'runtime': {'synthetic': True},
           'params': runner.base.PARAMS, 'weight_rule': runner.WEIGHT_RULE,
           'bootstrap': runner.base.BOOTSTRAP, 'baseline': str(tmp_path),
           'upstream_registration_sha256': 'upstream',
           'files_sha256': {str(source): runner.p0.sha256_file(source)}}
    reg['registration_sha256'] = runner.p0.canonical_hash(reg)
    (tmp_path / 'PREREGISTRATION.json').write_text(json.dumps(reg))
    monkeypatch.setattr(runner.p0, 'runtime', lambda: {'synthetic': True})
    monkeypatch.setattr(runner.base, 'load_registration', lambda path: {'registration_sha256': 'upstream'})
    assert runner.load_registration(tmp_path)['production_promotion'] is False
    source.write_text('changed')
    with pytest.raises(ValueError, match='frozen input changed'):
        runner.load_registration(tmp_path)


@pytest.mark.parametrize('field,value', [('runtime', {}), ('weights_sha256', 'wrong'),
    ('weight_sum', 1), ('weight_sum', float('nan')), ('actual_trees', 301), ('fold', 0),
    ('training_ids_sha256', 'wrong'), ('feature_order_sha256', 'wrong'), ('production_promotion', True)])
def test_fit_provenance_rejects_metadata_changes(field, value):
    reg = {'registration_sha256': 'registration', 'runtime': {'synthetic': True},
           'weights_sha256': 'weights', 'weight_sum': 948224.,
           'feature_order_sha256': 'features', 'train_ids_sha256': 'ids'}
    record = {**reg, **runner.base.FLAGS, 'training_ids_sha256': 'ids',
              'train_rows': 948224, 'actual_trees': 300, 'fold': 1}
    runner.verify_fit_record(record, reg)
    with pytest.raises(ValueError, match='weighted fit metadata'):
        runner.verify_fit_record({**record, field: value}, reg)
