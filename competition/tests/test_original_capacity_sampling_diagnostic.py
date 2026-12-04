"""No-training checks for the fixed-sample experiment's integrity gates."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from competition import original_capacity_sampling_diagnostic as diagnostic


def test_same_keys_rejects_row_reordering_and_membership_changes():
    keys = pd.DataFrame({'id': ['a', 'b'], 'date': ['2020-01-03'] * 2,
                         'sampling_hash': ['aa', 'bb']})
    diagnostic._same_keys(keys.copy(), keys)
    for altered in [keys.iloc[::-1], keys.assign(id=['a', 'c']),
                    keys.assign(sampling_hash=['aa', 'cc'])]:
        with pytest.raises(ValueError, match='row order'):
            diagnostic._same_keys(altered, keys)


def _registration(tmp_path):
    source = tmp_path / 'source.txt'
    source.write_text('frozen source')
    registration = {'params': diagnostic.PARAMS, 'lightgbm_version': lgb.__version__,
                    'numpy_version': np.__version__, 'pandas_version': pd.__version__,
                    'sources_sha256': {str(source): diagnostic.sha256_file(source)},
                    'frozen_files_sha256': {}}
    registration['registration_sha256'] = diagnostic.json_hash(registration)
    (tmp_path / 'PREREGISTRATION.json').write_text(json.dumps(registration))
    return source, registration


def test_registration_rejects_input_drift_without_fitting(tmp_path, monkeypatch):
    source, registration = _registration(tmp_path)
    monkeypatch.setattr(lgb.LGBMRegressor, 'fit', lambda *a, **k: pytest.fail('unexpected fit'))
    assert diagnostic.load_registration(tmp_path) == registration
    source.write_text('changed source')
    with pytest.raises(ValueError, match='frozen input changed'):
        diagnostic.load_registration(tmp_path)


def test_registration_rejects_tampered_parameters(tmp_path):
    _, registration = _registration(tmp_path)
    registration['params'] = {**registration['params'], 'max_bin': 63}
    (tmp_path / 'PREREGISTRATION.json').write_text(json.dumps(registration))
    with pytest.raises(ValueError, match='preregistration or parameters'):
        diagnostic.load_registration(tmp_path)
