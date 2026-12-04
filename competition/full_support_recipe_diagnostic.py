"""Bounded full-support reproduction (P0), then fold-local recipe comparison (P1).

prepare never fits. p0 must reproduce the frozen historical float64 OOF at
atol=rtol=1e-12 before p1 can fit. Each of the four possible fits runs once in
its own process; another process streams raw predictions in 8192-row batches.
Only the consumed all_support development panel and fold 0/1 are decoded.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.fold_local_residual_ic_selection import (
    BASE_PARAMS, DATA_PATH, BENCHMARK_PATH, FEATURES_JSON, TARGET, BENCHMARK,
    chronological_folds, sha256_file, validate_selection_manifest,
)
from competition.scoring import evaluate_predictions, per_era_scores, moving_block_bootstrap_delta

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'local_research/full_support_recipe_20261112'
OLD = ROOT / 'local_research/fold_local_residual_ic_selection_20261109'
NEW = ROOT / 'local_research/full_mature_residual_ic_selection_20261109_run3'
REFERENCE = OLD / 'predictions/residual_ic_k512.parquet'
REFERENCE_RESULT = OLD / 'results/residual_ic_k512.json'
REFERENCE_SHA = 'feed5dae9e636442c8a61ef2bd999fc6a1f96f89e74edb27e9241379da2e36ee'
DATA_SHA = '5a31c60de385bb1f500bfc80c55a00e40e33a6ca46b5d32f731a32833168a631'
BRIDGE = ROOT / 'local_research/improvement_review_20261111/original_capacity_sampling'
REFERENCE_NAME = 'historical_k512_300_reference'
CELLS = {'p0': 'original_full_reproduced', 'p1': 'full_mature_selection'}
KEY_COLUMNS = ['id', 'date', 'era', TARGET]
ATOL = RTOL = 1e-12
BATCH_SIZE = 8192
PARAMS = {
    'n_estimators': 300, 'learning_rate': 0.04, 'num_leaves': 31,
    'max_depth': 6, 'min_child_samples': 500, 'colsample_bytree': 0.5,
    'subsample': 1.0, 'reg_alpha': 0.0, 'reg_lambda': 1.0,
    'random_state': 20261104, 'n_jobs': 1, 'verbosity': -1,
    'deterministic': True, 'force_col_wise': True, 'max_bin': 255,
}
EXPECTED_TRAIN_ROWS = {0: 421888, 1: 614400}
EXPECTED_VALID_ROWS = {0: 212992, 1: 321536}
EXPECTED_TRAIN_IDS = {
    0: '6d73023780eb43dbe7e09a02598df0d1d9d9d022d1b03904f4c72ab83cd449dc',
    1: '244e21d835f26114fbb3afd1d1472505c7d7e9f27f18b79f38ad9b646aec2304',
}
EXPECTED_NEW_MANIFESTS = {
    0: '70fb783fa94f8754e4bfcfbc9b28292fbfde6903709799070bb96b65bf836087',
    1: 'af72658ebb761abeedebb57fa2fb992cd2ad86c34f326bb56145a001753ffdcb',
}
FLAGS = {'selection_eligible': False, 'production_promotion': False,
         'submission_performed': False, 'stake_performed': False, 'official_nmmc': None}
LIMITATIONS = [
    'All 2019-2023 validation eras and the historical K512 choice are consumed research evidence.',
    'Full support means 2048 sampled stocks per available development era, not the complete tournament population.',
    'P1 compares frozen feature-selection procedures, including ranking support and ordered lists; it is not a pure column-replacement count experiment.',
    'P1 fold0 selection ends at era822 while the sparse model-fitting support ends at821; 822+13<836 still satisfies the declared embargo.',
    'The declared primary contrast is P1 minus P0 raw BMC proxy; neutralized metrics are secondary exploratory sampled-support diagnostics, not official NCORR/NMMC.',
    'Bootstrap intervals do not undo previous selection, establish fresh confirmation, or authorize production promotion.',
]


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def ordered_ids_hash(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def write_json(path, value, *, exclusive=False):
    with Path(path).open('x' if exclusive else 'w') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def runtime():
    import lightgbm as lgb
    library = Path(lgb.basic._LIB._name).resolve()
    return {'python': platform.python_version(), 'executable': str(Path(sys.executable).resolve()),
            'platform': platform.platform(), 'lightgbm_library_sha256': sha256_file(library),
            'packages': {name: importlib.metadata.version(name) for name in
                         ('lightgbm', 'numpy', 'pandas', 'pyarrow', 'scipy', 'scikit-learn', 'numerai-tools')}}


def resources():
    info = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name, value = line.split(':', 1)
        if name in ('MemAvailable', 'MemTotal', 'SwapTotal', 'SwapFree'):
            info[name + '_bytes'] = int(value.split()[0]) * 1024
    for name in ('memory.max', 'memory.high', 'memory.current'):
        path = Path('/sys/fs/cgroup') / name
        if path.is_file():
            info['cgroup_' + name] = path.read_text().strip()
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            scope = Path('/sys/fs/cgroup') / line[3:].lstrip('/')
            info['process_cgroup_path'] = str(scope)
            for name in ('memory.max', 'memory.high', 'memory.current', 'memory.events'):
                path = scope / name
                if path.is_file():
                    info['process_cgroup_' + name] = path.read_text().strip()
    info['rlimit_as'] = list(resource.getrlimit(resource.RLIMIT_AS))
    info['process_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return info


def with_date(frame):
    if 'date' in frame:
        return frame
    return frame.assign(date=frame.id.str.split(':', n=1).str[0])


def exact_support(actual, expected, *, ordered=False, include_fold=True):
    """Check exact metadata, allowing only equivalent numerical/string dtypes."""
    actual, expected = with_date(actual), with_date(expected)
    cols = KEY_COLUMNS + (['cv_fold'] if include_fold else [])
    for frame in (actual, expected):
        if frame.empty or not frame.columns.is_unique or not set(cols).issubset(frame):
            raise ValueError('missing or empty support')
        if frame[cols].isna().any().any() or frame.id.duplicated().any():
            raise ValueError('null or duplicate support keys')
    left, right = actual[cols], expected[cols]
    if not ordered:
        left, right = left.sort_values('id'), right.sort_values('id')
    try:
        pd.testing.assert_frame_equal(left.reset_index(drop=True), right.reset_index(drop=True),
                                      check_dtype=False, check_exact=True, check_categorical=False)
    except AssertionError as error:
        raise ValueError('support values or source row order differ') from error


def validate_new_manifest(manifest, fold, allowed, features_hash):
    payload = dict(manifest)
    digest = payload.pop('manifest_sha256', None)
    if digest != canonical_hash(payload):
        raise ValueError('new selection manifest hash mismatch')
    if (manifest.get('kind') != 'fold_training_selection' or manifest.get('status') != 'DIAGNOSTIC_ONLY'
            or manifest.get('fold') != fold['fold'] or fold['fold'] not in (0, 1)
            or manifest.get('target') != TARGET or manifest.get('benchmark_column') != BENCHMARK
            or manifest.get('fresh_oof_claim') is not False):
        raise ValueError('only frozen diagnostic fold0/1 recipes are permitted')
    for name in ('selection_eligible', 'production_promotion', 'submission_performed', 'stake_performed'):
        if manifest.get(name) is not False:
            raise ValueError('invalid selection promotion flags')
    contract = manifest['input_contract']
    if canonical_hash(contract) != manifest['input_contract_sha256']:
        raise ValueError('selection input contract hash mismatch')
    if contract['features_json_sha256'] != features_hash or contract['embargo_eras'] != 13:
        raise ValueError('selection feature metadata or embargo changed')
    features = manifest['feature_order']
    if (len(features) != 512 or len(set(features)) != 512 or manifest['feature_count'] != 512
            or not set(features).issubset(allowed)
            or [item['feature'] for item in manifest['selected_features']] != features
            or ordered_ids_hash(features) != manifest['feature_sha256']):
        raise ValueError('invalid new ordered K512 recipe')
    eras = manifest['selection_eras']
    if (not eras or eras != sorted(set(eras)) or min(eras) != manifest['selection_era_min']
            or max(eras) != manifest['selection_era_max'] or len(eras) != manifest['selection_era_count']
            or max(eras) != {0: 822, 1: 926}[fold['fold']]
            or max(eras) + 13 >= fold['validation_era_min']
            or max(eras) > manifest['train_era_max']
            or min(eras) < manifest['train_era_min']
            or manifest['embargo_eras'] != 13):
        raise ValueError('selection era support or embargo differs')
    for key, value in [('validation_era_min', fold['validation_era_min']),
                       ('validation_era_max', fold['validation_era_max']),
                       ('validation_era_count', len(fold['validation_eras']))]:
        if manifest[key] != value:
            raise ValueError('new selection validation fold differs')
    return features


def _plan_text(registration):
    return '\n'.join([
        '# Full-support recipe diagnostic — 2026-11-12', '',
        'P0: reproduce the historical K512 full-support OOF using its original physical training row order, fixed old fold-local feature order and original parameters.',
        'P0 compares finite raw float64 predictions against the immutable historical float64 OOF using np.isclose(candidate, reference, atol=1e-12, rtol=1e-12). Every row in both folds must pass. Exact ID/date/era/target/fold support is a separate requirement.',
        'P0 failure preserves predictions, per-era errors/correlations and score deltas, and prevents every P1 fitting entry point. No tolerance change or retry is allowed within this registration.', '',
        'P1: only after P0 passes, fit the existing full-mature run3 fold0/1 K512 lists on precisely the same full training/validation supports and parameters. No final list, fold2 labels, new selection, seed, K or window search.',
        'Primary contrast: full_mature_selection minus original_full_reproduced raw BMC proxy, paired by era; 13-era moving-block bootstrap, 4000 resamples, seed20261112, 95% interval. Report CORR, BMC/recent200, each fold and calendar-year deltas, drawdown and prediction Pearson/Spearman correlations.',
        'The raw BMC increase is only described as supported on this consumed sample when its lower 95% interval is positive and every predefined fold/year mean delta is positive; otherwise mark unconfirmed. This is not a promotion criterion.',
        'Secondary exploratory neutralized contrast uses the same two frozen OOFs and verified 300-column cache, the same bootstrap settings, and is defined in SECONDARY_NEUTRALIZED_PLAN.md. The generic tool 2000-draw intervals must not replace the registered 4000-draw postprocessing.', '',
        'Fixed parameters: ' + json.dumps(PARAMS, sort_keys=True),
        'Original omitted max_bin is pinned to its LightGBM default255. Default subsample_for_bin=200000, subsample_freq=0 and regression objective remain unchanged. Fit target is raw target_jupiter_60; preserve native feature NaNs without filling, row deletion, or zero-as-missing changes.',
        'Training loads only compact int8/float32 columns, constructs one F-contiguous float32 matrix (exact values), wraps it as a DataFrame without copying to retain the historical sklearn/pandas path, and never reads validation features. After saving the tree it exits. A new process verifies a small raw training Golden fixture, then predicts validation in8192-row batches. Predictions are float64; no Hosted rank transformation.', '',
        'Maximum four fitting attempts: two P0 then, conditionally, two P1. Attempts and model files are never overwritten; a failed attempt stops execution and is not automatically retried. One worker at a time, 3600-second fitting and900-second prediction timeouts. OOM stops the experiment without reducing rows or changing parameters.',
        'Training/validation rows: fold0 421888/212992; fold1 614400/321536. Float32 training values alone use824/1200MiB; validation batches about16MiB. Actual RSS includes decompression, metadata and LightGBM and must be measured; no4GB offline-training restriction is assumed.', '',
        *LIMITATIONS, '',
        'Commands from project root:', '```bash',
        'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 example-scripts/.venv/bin/python -m competition.full_support_recipe_diagnostic prepare',
        'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 example-scripts/.venv/bin/python -m competition.full_support_recipe_diagnostic p0',
        '# Only if P0 passed:',
        'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 example-scripts/.venv/bin/python -m competition.full_support_recipe_diagnostic p1',
        '# Rebuild derived summaries without fitting:',
        'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 example-scripts/.venv/bin/python -m competition.full_support_recipe_diagnostic summarize',
        '```', '', 'Preparation runtime: ' + json.dumps(registration['runtime'], sort_keys=True), '',
    ])


def prepare(output):
    """Verify existing artifacts and freeze keys/design. This command never fits."""
    output = Path(output).resolve()
    for name in ('PREREGISTRATION.json', 'PREREGISTRATION.md', 'frozen', 'models', 'attempts', 'predictions', 'results', 'configs'):
        if (output / name).exists():
            raise FileExistsError(f'refusing to overwrite frozen experiment path: {name}')
    secondary = output / 'SECONDARY_NEUTRALIZED_PLAN.md'
    if not secondary.is_file():
        raise FileNotFoundError('secondary neutralized design must be frozen before prepare')
    if {**BASE_PARAMS, 'max_bin': 255} != PARAMS:
        raise ValueError('historical BASE_PARAMS changed')
    sources = {str(path.resolve()): sha256_file(path) for path in (
        DATA_PATH, BENCHMARK_PATH, FEATURES_JSON, REFERENCE, REFERENCE_RESULT,
        Path(__file__), ROOT / 'competition/fold_local_residual_ic_selection.py',
        ROOT / 'competition/sampling_bridge_diagnostic.py', ROOT / 'competition/scoring.py',
        ROOT / 'competition/neutralized_diagnostic.py', ROOT / 'competition/neutralized_scoring.py',
        secondary, output / 'summarize_neutralized.py',
        ROOT / 'local_research/improvement_review_20261111/NEXT_TRAINING_RECIPE_CHECK.md',
    )}
    for audit in sorted(output.glob('*PREFLIGHT*')):
        if audit.is_file():
            sources[str(audit.resolve())] = sha256_file(audit)
    if sources[str(DATA_PATH.resolve())] != DATA_SHA or sources[str(REFERENCE.resolve())] != REFERENCE_SHA:
        raise ValueError('historical data or OOF checksum changed')
    original = json.loads(REFERENCE_RESULT.read_text())
    if original['prediction_sha256'] != REFERENCE_SHA or original['feature_count'] != 512 or original['target'] != TARGET:
        raise ValueError('historical result does not identify expected K512 OOF')
    schema = pq.ParquetFile(DATA_PATH).schema_arrow
    if pq.ParquetFile(REFERENCE).schema_arrow.field('prediction').type != pa.float64():
        raise ValueError('historical OOF must be float64; no post-hoc tolerance changes')
    keys = pd.read_parquet(DATA_PATH, columns=KEY_COLUMNS, use_threads=False)
    if (keys.empty or keys[KEY_COLUMNS].isna().any().any() or keys.id.duplicated().any()
            or not keys.groupby('era').size().eq(2048).all()
            or keys.groupby('era').date.nunique().ne(1).any() or keys.groupby('date').era.nunique().ne(1).any()
            or not np.isfinite(keys[TARGET]).all() or not keys[TARGET].between(0, 1).all()
            or int(keys.era.max()) != 1096):
        raise ValueError('invalid frozen consumed-development support')
    reference = pd.read_parquet(REFERENCE)
    allowed = set(json.loads(FEATURES_JSON.read_text())['feature_sets']['all']) - {'feature_country'}
    frozen_folds, train_support, valid_support, manifests_to_copy = [], {}, {}, {}
    for fold in chronological_folds(keys.era.unique()):
        f = fold['fold']
        if f not in (0, 1):
            raise ValueError('only fold0/1 are permitted')
        train = keys.loc[keys.era.isin(fold['train_eras'])].reset_index(drop=True)
        valid = keys.loc[keys.era.isin(fold['validation_eras'])].reset_index(drop=True)
        valid['cv_fold'] = f
        if (len(train) != EXPECTED_TRAIN_ROWS[f] or len(valid) != EXPECTED_VALID_ROWS[f]
                or ordered_ids_hash(train.id) != EXPECTED_TRAIN_IDS[f]
                or set(train.id).intersection(valid.id)):
            raise ValueError('full physical training/validation support changed')
        exact_support(reference.loc[reference.cv_fold.eq(f)], valid)
        recipes = {}
        for stage, folder in [('p0', OLD), ('p1', NEW)]:
            path = folder / 'manifests' / f'fold_{f}_k512.json'
            manifest = json.loads(path.read_text())
            if stage == 'p0':
                features = validate_selection_manifest(manifest, allowed_features=allowed,
                    data_sha256=DATA_SHA, benchmark_sha256=sources[str(BENCHMARK_PATH.resolve())])
                if (manifest['fold'] != f or manifest['train_eras'] != fold['train_eras']
                        or manifest['validation_eras'] != fold['validation_eras']
                        or manifest['inputs']['features_json_sha256'] != sources[str(FEATURES_JSON.resolve())]):
                    raise ValueError('old fold manifest changed')
                original_fold = next(item for item in original['folds'] if item['fold'] == f)
                if (original_fold['manifest_sha256'] != manifest['manifest_sha256']
                        or not reference.loc[reference.cv_fold.eq(f), 'feature_manifest_sha256'].eq(manifest['manifest_sha256']).all()):
                    raise ValueError('historical OOF feature lineage differs')
            else:
                features = validate_new_manifest(manifest, fold, allowed, sources[str(FEATURES_JSON.resolve())])
                if manifest['manifest_sha256'] != EXPECTED_NEW_MANIFESTS[f]:
                    raise ValueError('existing full-mature fold recipe changed')
            if len(features) != 512:
                raise ValueError('expected exactly512 frozen columns')
            dtypes = {feature: str(schema.field(feature).type) for feature in features}
            if set(dtypes.values()) - {'int8', 'float'}:
                raise ValueError('expected compact int8/float32 numeric inputs')
            ranking = Path(manifest['ranking_path'])
            if sha256_file(ranking) != manifest['ranking_sha256']:
                raise ValueError('frozen feature ranking changed')
            sources[str(path.resolve())], sources[str(ranking.resolve())] = sha256_file(path), manifest['ranking_sha256']
            recipes[stage] = {'features': features, 'feature_manifest_sha256': manifest['manifest_sha256'],
                              'feature_order_sha256': ordered_ids_hash(features), 'feature_dtypes': dtypes,
                              'selection_era_min': manifest['selection_era_min'],
                              'selection_era_max': manifest['selection_era_max'],
                              'selection_era_count': manifest['selection_era_count']}
            manifests_to_copy[f'{stage}_fold{f}_manifest.json'] = path
        frozen_folds.append({**fold, 'train_rows': len(train), 'validation_rows': len(valid),
                             'training_ids_sha256': ordered_ids_hash(train.id),
                             'validation_ids_sha256': ordered_ids_hash(valid.id), 'recipes': recipes})
        train_support[f], valid_support[f] = train, valid
    if len(frozen_folds) != 2:
        raise ValueError('expected exactly two consumed folds')
    support = pd.concat(valid_support.values(), ignore_index=True)
    exact_support(reference, support)
    bridge = BRIDGE / 'predictions/original_hash256.parquet'
    bridge_summary = BRIDGE / 'summary.json'
    bridge_frame = pd.read_parquet(bridge)
    exact_support(bridge_frame, support)
    bridge_metrics = json.loads(bridge_summary.read_text())
    for fold in frozen_folds:
        f = fold['fold']
        saved = BRIDGE / 'predictions' / f'original_hash256_fold{f}.parquet'
        fit = next(item for item in bridge_metrics['fits'] if item['fold'] == f)
        if sha256_file(saved) != fit['prediction_sha256']:
            raise ValueError('completed hash256 bridge provenance changed')
        saved_frame = pd.read_parquet(saved).set_index('id')
        actual = bridge_frame.loc[bridge_frame.cv_fold.eq(f)].set_index('id').loc[saved_frame.index]
        pd.testing.assert_series_equal(actual.prediction, saved_frame.prediction, check_dtype=False, check_exact=True)
        sources[str(saved.resolve())] = fit['prediction_sha256']
    sources[str(bridge.resolve())], sources[str(bridge_summary.resolve())] = sha256_file(bridge), sha256_file(bridge_summary)
    output.mkdir(parents=True, exist_ok=True)
    for name in ('configs', 'frozen', 'models', 'predictions', 'attempts', 'results', 'plots', 'logs'):
        (output / name).mkdir(exist_ok=True)
    frozen = {}
    for f in train_support:
        for label, frame in [('train', train_support[f]), ('validation', valid_support[f])]:
            path = output / 'frozen' / f'fold{f}_{label}_keys.parquet'
            frame.to_parquet(path, index=False)
            frozen[str(path)] = sha256_file(path)
    support_path = output / 'frozen/validation_support.parquet'
    support.to_parquet(support_path, index=False)
    frozen[str(support_path)] = sha256_file(support_path)
    for name, path in manifests_to_copy.items():
        copy = output / 'frozen' / name
        shutil.copyfile(path, copy)
        frozen[str(copy)] = sha256_file(copy)
    for name, path in [(REFERENCE_NAME, REFERENCE), ('original_hash256', bridge)]:
        copy = output / 'predictions' / f'{name}.parquet'
        shutil.copyfile(path, copy)
        frozen[str(copy)] = sha256_file(copy)
    for stage, cell in CELLS.items():
        path = output / 'configs' / f'{cell}.json'
        write_json(path, {'stage': stage, 'params': PARAMS, 'sampling': 'all original source rows, original physical order', **FLAGS}, exclusive=True)
        frozen[str(path)] = sha256_file(path)
    registration = {
        'version': 'full-support-recipe-v1', 'created_utc': now(), 'status': 'PREPARED_NO_FITS', **FLAGS,
        'params': PARAMS, 'cells': CELLS, 'folds': frozen_folds,
        'source_data': str(DATA_PATH.resolve()), 'sources_sha256': sources, 'frozen_files_sha256': frozen,
        'runtime': runtime(), 'resource_snapshot': resources(),
        'p0_gate': {'atol': ATOL, 'rtol': RTOL, 'reference_dtype': 'float64',
                    'prediction_dtype': 'float64', 'rule': 'all finite raw predictions close on exact support in both folds'},
        'primary_contrast': {'candidate': CELLS['p1'], 'baseline': CELLS['p0'], 'metric': 'raw_bmc_proxy',
                             'block_length': 13, 'n_resamples': 4000, 'seed': 20261112, 'confidence': .95},
        'secondary_neutralized': {'plan': str(secondary), 'status': 'SECONDARY_EXPLORATORY',
                                 'cells': [CELLS['p0'], CELLS['p1']], 'block_length': 13,
                                 'n_resamples': 4000, 'seed': 20261112, 'confidence': .95,
                                 'official_nmmc': None},
        'stopping_rule': 'At most four single fitting attempts, P0 x2 then P1 x2 only if P0 reproduces. Any fit/integrity failure stops; no retries or tolerance relaxation.',
        'limits': {'fit_timeout_seconds': 3600, 'predict_timeout_seconds': 900, 'predict_batch_rows': BATCH_SIZE},
        'limitations': LIMITATIONS,
    }
    plan_path = output / 'PREREGISTRATION.md'
    plan_path.write_text(_plan_text(registration))
    registration['frozen_files_sha256'][str(plan_path)] = sha256_file(plan_path)
    registration['registration_sha256'] = canonical_hash(registration)
    write_json(output / 'PREREGISTRATION.json', registration, exclusive=True)
    print(json.dumps({'event': 'prepared_no_fits', 'output': str(output),
                      'registration_sha256': registration['registration_sha256']}), flush=True)
    return registration


def load_registration(output):
    output = Path(output).resolve()
    data = json.loads((output / 'PREREGISTRATION.json').read_text())
    unsigned = dict(data)
    digest = unsigned.pop('registration_sha256')
    if (canonical_hash(unsigned) != digest or data['params'] != PARAMS
            or data['p0_gate']['atol'] != ATOL or data['p0_gate']['rtol'] != RTOL
            or data['cells'] != CELLS):
        raise ValueError('preregistration, parameters or tolerance changed')
    if data['runtime'] != runtime():
        raise ValueError('prepared runtime changed')
    for name, digest in {**data['sources_sha256'], **data['frozen_files_sha256']}.items():
        if sha256_file(name) != digest:
            raise ValueError(f'frozen file changed: {name}')
    if [fold['fold'] for fold in data['folds']] != [0, 1]:
        raise ValueError('only frozen fold0/1 are permitted')
    return data


def _paths(output, stage, fold):
    stem = CELLS[stage] + f'_fold{fold}'
    return {name: Path(output) / folder / (stem + suffix) for name, folder, suffix in (
        ('model', 'models', '.txt'), ('golden', 'models', '_raw_golden.npz'),
        ('fit', 'results', '_fit.json'), ('prediction', 'predictions', '.parquet'),
        ('predict', 'results', '_predict.json'),
        ('fit_attempt', 'attempts', '_fit.json'), ('predict_attempt', 'attempts', '_predict.json'))}


def begin_attempt(path, *, stage, fold, kind, registration):
    if stage not in CELLS or fold not in (0, 1) or kind not in ('fit', 'predict'):
        raise ValueError('undeclared fitting/prediction cell')
    write_json(path, {'stage': stage, 'fold': fold, 'kind': kind, 'created_utc': now(),
                     'pid': os.getpid(), 'registration_sha256': registration['registration_sha256']}, exclusive=True)


def float32_matrix(frame, features):
    """One lossless F-contiguous allocation; preserve native NaNs exactly."""
    if any(frame[feature].dtype not in (np.dtype('int8'), np.dtype('float32')) for feature in features):
        raise ValueError('training feature dtype drift: expected int8/float32')
    matrix = np.empty((len(frame), len(features)), dtype=np.float32, order='F')
    for column, feature in enumerate(features):
        matrix[:, column] = frame[feature].to_numpy(copy=False)
    if np.isinf(matrix).any():
        raise ValueError('unexpected infinite feature values')
    return matrix


def selected_row_groups(path, eras):
    parquet = pq.ParquetFile(path)
    era_column = parquet.schema.names.index('era')
    groups = []
    for index in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(index).column(era_column).statistics
        if stats is None or any(int(stats.min) <= era <= int(stats.max) for era in eras):
            groups.append(index)
    return groups


def feature_batches(path, eras, features, *, batch_size=BATCH_SIZE):
    """Project only eligible row groups; filter exact eras without sorting rows."""
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(row_groups=selected_row_groups(path, eras),
            columns=[*KEY_COLUMNS, *features], batch_size=batch_size, use_threads=False):
        frame = batch.to_pandas()
        selected = frame.loc[frame.era.isin(eras)]
        if not selected.empty:
            yield selected


def fit_worker(output, stage, fold_number):
    import lightgbm as lgb
    output = Path(output).resolve()
    registration = load_registration(output)
    if stage == 'p1':
        require_p0_pass(output, registration)
    fold = next(f for f in registration['folds'] if f['fold'] == fold_number)
    paths = _paths(output, stage, fold_number)
    if any(paths[key].exists() for key in ('model', 'golden', 'fit', 'prediction', 'predict', 'fit_attempt')):
        raise FileExistsError('fitting cell already attempted; no automatic retries or overwrites')
    begin_attempt(paths['fit_attempt'], stage=stage, fold=fold_number, kind='fit', registration=registration)
    started = time.monotonic()
    before = resources()
    features = fold['recipes'][stage]['features']
    expected = pd.read_parquet(output / 'frozen' / f'fold{fold_number}_train_keys.parquet')
    # Match the historical era filter and source physical order. This reads no
    # validation feature matrix; native NaNs and compact Parquet dtypes survive.
    train = pd.read_parquet(registration['source_data'], columns=[*KEY_COLUMNS, *features],
                            filters=[('era', 'in', fold['train_eras'])], use_threads=False)
    exact_support(train, expected, ordered=True, include_fold=False)
    if ordered_ids_hash(train.id) != fold['training_ids_sha256']:
        raise ValueError('training source row order changed')
    matrix = float32_matrix(train, features)
    labels = train[TARGET].to_numpy(dtype=np.float32, copy=True)
    del train, expected
    gc.collect()
    feature_frame = pd.DataFrame(matrix, columns=features, copy=False)
    if not np.shares_memory(feature_frame.to_numpy(copy=False), matrix):
        raise ValueError('DataFrame unexpectedly copied training matrix')
    model = lgb.LGBMRegressor(**PARAMS)
    if model.get_params()['subsample_for_bin'] != 200000 or model.get_params()['subsample_freq'] != 0:
        raise ValueError('LightGBM binning/bagging defaults changed')
    print(json.dumps({'event': 'fit_start', 'stage': stage, 'fold': fold_number,
                      'train_rows': len(matrix), 'feature_count': len(features)}), flush=True)
    fit_started = time.monotonic()
    model.fit(feature_frame, labels)
    fit_seconds = time.monotonic() - fit_started
    if model.n_estimators_ != 300:
        raise ValueError('fit did not produce exactly300 frozen trees')
    # This is a raw technical serialization fixture from already resident train
    # rows, not validation scoring and not an extra fitting run.
    golden_x = matrix[:64].copy()
    golden_prediction = np.asarray(model.predict(pd.DataFrame(golden_x, columns=features)), dtype=np.float64)
    np.savez(paths['golden'], features=np.asarray(features), x=golden_x, prediction=golden_prediction)
    model.booster_.save_model(str(paths['model']))
    restored = lgb.Booster(model_file=str(paths['model']))
    restored_prediction = np.asarray(restored.predict(golden_x, num_threads=1), dtype=np.float64)
    if not np.isfinite(restored_prediction).all() or not np.allclose(
            restored_prediction, golden_prediction, atol=ATOL, rtol=RTOL):
        raise ValueError('saved model raw training Golden prediction differs')
    golden_error = float(np.max(np.abs(restored_prediction - golden_prediction)))
    del restored
    if '[max_bin: 255]' not in paths['model'].read_text():
        raise ValueError('saved booster max_bin differs')
    record = {'stage': stage, 'cell': CELLS[stage], 'fold': fold_number,
              'registration_sha256': registration['registration_sha256'], 'train_rows': fold['train_rows'],
              'training_ids_sha256': fold['training_ids_sha256'],
              'feature_manifest_sha256': fold['recipes'][stage]['feature_manifest_sha256'],
              'feature_order_sha256': fold['recipes'][stage]['feature_order_sha256'],
              'model_sha256': sha256_file(paths['model']), 'golden_sha256': sha256_file(paths['golden']),
              'params': PARAMS, 'estimator_params': model.get_params(), 'booster_params': model.booster_.params,
              'actual_trees': model.n_estimators_, 'runtime': runtime(), 'resources_before': before,
              'raw_golden_rows': len(golden_x), 'raw_golden_reload_max_abs_error': golden_error,
              'resources_after': resources(), 'fit_seconds': fit_seconds,
              'seconds_excluding_input_hash_verification': time.monotonic() - started,
              'prediction_dtype': 'float64', 'preprocessing': 'native NaNs; raw Jupiter60 regression; no row sampling'}
    write_json(paths['fit'], record, exclusive=True)
    print(json.dumps({'event': 'fit_done', 'stage': stage, 'fold': fold_number,
                      'seconds': record['seconds_excluding_input_hash_verification'],
                      'peak_rss_bytes': record['resources_after']['process_peak_rss_bytes']}), flush=True)


def verify_fit(output, registration, stage, fold_number):
    paths = _paths(output, stage, fold_number)
    record = json.loads(paths['fit'].read_text())
    fold = next(f for f in registration['folds'] if f['fold'] == fold_number)
    attempt = json.loads(paths['fit_attempt'].read_text())
    if (record['registration_sha256'] != registration['registration_sha256']
            or record['stage'] != stage or record['fold'] != fold_number
            or record['params'] != PARAMS or record['actual_trees'] != 300
            or record['training_ids_sha256'] != fold['training_ids_sha256']
            or record['feature_manifest_sha256'] != fold['recipes'][stage]['feature_manifest_sha256']
            or record['feature_order_sha256'] != fold['recipes'][stage]['feature_order_sha256']
            or record['train_rows'] != fold['train_rows'] or record['runtime'] != registration['runtime']
            or attempt['registration_sha256'] != registration['registration_sha256']
            or attempt['stage'] != stage or attempt['fold'] != fold_number or attempt['kind'] != 'fit'
            or sha256_file(paths['model']) != record['model_sha256']
            or sha256_file(paths['golden']) != record['golden_sha256']):
        raise ValueError('saved fit provenance differs')
    return record


def predict_worker(output, stage, fold_number):
    import lightgbm as lgb
    output = Path(output).resolve()
    registration = load_registration(output)
    if stage == 'p1':
        require_p0_pass(output, registration)
    fit = verify_fit(output, registration, stage, fold_number)
    paths = _paths(output, stage, fold_number)
    if any(paths[key].exists() for key in ('prediction', 'predict', 'predict_attempt')):
        raise FileExistsError('prediction cell already attempted')
    begin_attempt(paths['predict_attempt'], stage=stage, fold=fold_number, kind='predict', registration=registration)
    started = time.monotonic()
    fold = next(f for f in registration['folds'] if f['fold'] == fold_number)
    features = fold['recipes'][stage]['features']
    model = lgb.Booster(model_file=str(paths['model']))
    if model.feature_name() != features or model.num_trees() != 300:
        raise ValueError('saved model feature order/tree count differs')
    with np.load(paths['golden'], allow_pickle=False) as fixture:
        if fixture['features'].tolist() != features:
            raise ValueError('Golden fixture feature order differs')
        golden = np.asarray(model.predict(fixture['x'], num_threads=1), dtype=np.float64)
        golden_reference = fixture['prediction']
        if not np.isfinite(golden).all() or not np.allclose(golden, golden_reference, atol=ATOL, rtol=RTOL):
            raise ValueError('raw model serialization Golden prediction differs')
        golden_error = float(np.max(np.abs(golden - golden_reference)))
    expected = pd.read_parquet(output / 'frozen' / f'fold{fold_number}_validation_keys.parquet')
    writer, offset = None, 0
    try:
        for frame in feature_batches(registration['source_data'], fold['validation_eras'], features):
            frame = frame.copy()
            frame['cv_fold'] = fold_number
            exact_support(frame, expected.iloc[offset:offset + len(frame)], ordered=True)
            predictions = np.asarray(model.predict(frame[features], num_threads=1), dtype=np.float64)
            if len(predictions) != len(frame) or not np.isfinite(predictions).all():
                raise ValueError('invalid raw prediction batch')
            result = frame[[*KEY_COLUMNS, 'cv_fold']].copy()
            result['prediction'] = predictions
            result['feature_manifest_sha256'] = fold['recipes'][stage]['feature_manifest_sha256']
            result['model_sha256'] = fit['model_sha256']
            table = pa.Table.from_pandas(result, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(paths['prediction'], table.schema, compression='zstd')
            writer.write_table(table)
            offset += len(frame)
    finally:
        if writer is not None:
            writer.close()
    if offset != fold['validation_rows']:
        raise ValueError('incomplete validation prediction support')
    record = {'stage': stage, 'cell': CELLS[stage], 'fold': fold_number,
              'registration_sha256': registration['registration_sha256'],
              'model_sha256': fit['model_sha256'], 'fit_record_sha256': sha256_file(paths['fit']),
              'prediction_sha256': sha256_file(paths['prediction']), 'prediction_dtype': 'float64',
              'validation_rows': offset, 'validation_ids_sha256': fold['validation_ids_sha256'],
              'raw_golden_max_abs_error': golden_error, 'batch_size': BATCH_SIZE,
              'seconds_excluding_input_hash_verification': time.monotonic() - started,
              'runtime': runtime(), 'resources_after': resources()}
    write_json(paths['predict'], record, exclusive=True)
    print(json.dumps({'event': 'predict_done', 'stage': stage, 'fold': fold_number,
                      'rows': offset, 'seconds': record['seconds_excluding_input_hash_verification'],
                      'peak_rss_bytes': record['resources_after']['process_peak_rss_bytes']}), flush=True)


def collect_stage(output, registration, stage):
    pieces, fits, predicts = [], [], []
    for fold in registration['folds']:
        f = fold['fold']
        fit = verify_fit(output, registration, stage, f)
        paths = _paths(output, stage, f)
        pred = json.loads(paths['predict'].read_text())
        attempt = json.loads(paths['predict_attempt'].read_text())
        if (pred['registration_sha256'] != registration['registration_sha256']
                or pred['stage'] != stage or pred['fold'] != f
                or pred['model_sha256'] != fit['model_sha256']
                or pred['fit_record_sha256'] != sha256_file(paths['fit'])
                or pred['prediction_sha256'] != sha256_file(paths['prediction'])
                or pred['validation_rows'] != fold['validation_rows']
                or pred['validation_ids_sha256'] != fold['validation_ids_sha256']
                or pred['runtime'] != registration['runtime']
                or pred['batch_size'] != BATCH_SIZE or pred['prediction_dtype'] != 'float64'
                or attempt['registration_sha256'] != registration['registration_sha256']
                or attempt['stage'] != stage or attempt['fold'] != f or attempt['kind'] != 'predict'
                or pq.ParquetFile(paths['prediction']).schema_arrow.field('prediction').type != pa.float64()):
            raise ValueError('saved prediction provenance differs')
        frame = pd.read_parquet(paths['prediction'])
        expected = pd.read_parquet(Path(output) / 'frozen' / f'fold{f}_validation_keys.parquet')
        exact_support(frame, expected, ordered=True)
        if (not frame.model_sha256.eq(fit['model_sha256']).all()
                or not frame.feature_manifest_sha256.eq(fold['recipes'][stage]['feature_manifest_sha256']).all()):
            raise ValueError('OOF model/feature lineage differs')
        pieces.append(frame)
        fits.append(fit)
        predicts.append(pred)
    return pd.concat(pieces, ignore_index=True), fits, predicts


def prediction_comparison(candidate, reference):
    exact_support(candidate, reference)
    a = candidate.set_index('id').sort_index()
    b = reference.set_index('id').loc[a.index]
    av, bv = a.prediction.to_numpy(dtype=np.float64), b.prediction.to_numpy(dtype=np.float64)
    if not np.isfinite(av).all() or not np.isfinite(bv).all():
        raise ValueError('nonfinite reproduction predictions')
    close = np.isclose(av, bv, atol=ATOL, rtol=RTOL, equal_nan=False)
    error = np.abs(av - bv)
    per_era = []
    for era, rows in a.groupby('era', sort=True):
        p, q = rows.prediction, b.loc[rows.index, 'prediction']
        difference = np.abs(p.to_numpy() - q.to_numpy())
        corr = p.corr(q, method='pearson')
        spearman = p.corr(q, method='spearman')
        per_era.append({'era': int(era), 'cv_fold': int(rows.cv_fold.iloc[0]),
                        'rows': len(rows), 'max_abs_error': float(difference.max()),
                        'mean_abs_error': float(difference.mean()),
                        'rows_outside_tolerance': int((~np.isclose(p, q, atol=ATOL, rtol=RTOL)).sum()),
                        'prediction_pearson': float(corr) if np.isfinite(corr) else None,
                        'prediction_spearman': float(spearman) if np.isfinite(spearman) else None})
    pearson = a.prediction.corr(b.prediction)
    spearman = a.prediction.corr(b.prediction, method='spearman')
    report = {'passed': bool(close.all()), 'atol': ATOL, 'rtol': RTOL,
              'rows': len(av), 'rows_outside_tolerance': int((~close).sum()),
              'max_abs_error': float(error.max()), 'mean_abs_error': float(error.mean()),
              'root_mean_square_error': float(np.sqrt(np.mean((av - bv) ** 2))),
              'prediction_pearson': float(pearson) if np.isfinite(pearson) else None,
              'prediction_spearman': float(spearman) if np.isfinite(spearman) else None}
    return report, pd.DataFrame(per_era).set_index('era')


def prediction_comparison_rows(candidate, reference):
    """Lossless row-level evidence, kept even when the strict gate fails."""
    exact_support(candidate, reference)
    rows = with_date(candidate).sort_values('id').reset_index(drop=True)
    comparison = rows[KEY_COLUMNS + ['cv_fold']].copy()
    comparison['reproduced_prediction'] = rows.prediction.to_numpy(dtype=np.float64)
    comparison['historical_prediction'] = reference.set_index('id').loc[rows.id, 'prediction'].to_numpy(dtype=np.float64)
    comparison['error'] = comparison.reproduced_prediction - comparison.historical_prediction
    comparison['absolute_error'] = comparison.error.abs()
    comparison['within_tolerance'] = np.isclose(comparison.reproduced_prediction,
        comparison.historical_prediction, atol=ATOL, rtol=RTOL, equal_nan=False)
    return comparison


def require_p0_pass(output, registration):
    """Recompute against actual immutable OOF; a forged passed flag cannot open P1."""
    frame, _, _ = collect_stage(output, registration, 'p0')
    reference = pd.read_parquet(Path(output) / 'predictions' / f'{REFERENCE_NAME}.parquet')
    gate, _ = prediction_comparison(frame, reference)
    if not gate['passed']:
        raise ValueError('P0 reproduction failed: P1 is prohibited; tolerance is fixed at1e-12')
    return gate


def _write_combined(output, cell, frame):
    path = Path(output) / 'predictions' / f'{cell}.parquet'
    if path.exists():
        previous = pd.read_parquet(path)
        try:
            pd.testing.assert_frame_equal(previous, frame, check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError('combined OOF differs from immutable fold predictions') from error
    else:
        frame.to_parquet(path, index=False, compression='zstd')
    return sha256_file(path)


def summarize(output):
    output = Path(output).resolve()
    registration = load_registration(output)
    p0, fits, predicts = collect_stage(output, registration, 'p0')
    reference = pd.read_parquet(output / 'predictions' / f'{REFERENCE_NAME}.parquet')
    gate, differences = prediction_comparison(p0, reference)
    hashes = {CELLS['p0']: _write_combined(output, CELLS['p0'], p0)}
    prediction_comparison_rows(p0, reference).to_parquet(
        output / 'results/p0_prediction_comparison.parquet', index=False, compression='zstd')
    differences.to_csv(output / 'results/p0_prediction_comparison_by_era.csv')
    gate.update({'registration_sha256': registration['registration_sha256'],
                 'prediction_sha256': hashes[CELLS['p0']], 'reference_sha256': REFERENCE_SHA})
    write_json(output / 'P0_REPRODUCTION.json', gate)
    frames = {REFERENCE_NAME: reference, CELLS['p0']: p0,
              'original_hash256': pd.read_parquet(output / 'predictions/original_hash256.parquet')}
    p1_complete = all(_paths(output, 'p1', f)['predict'].is_file() for f in (0, 1))
    if p1_complete:
        if not gate['passed']:
            raise ValueError('P1 outputs exist despite failed P0 reproduction')
        p1, fit1, pred1 = collect_stage(output, registration, 'p1')
        hashes[CELLS['p1']] = _write_combined(output, CELLS['p1'], p1)
        frames[CELLS['p1']] = p1
        fits.extend(fit1)
        predicts.extend(pred1)
    benchmark = pd.read_parquet(BENCHMARK_PATH, columns=['id', 'era', BENCHMARK])
    scores, metrics = {}, {}
    for cell, frame in frames.items():
        exact_support(frame, reference)
        scores[cell] = per_era_scores(frame, benchmark)
        metrics[cell] = evaluate_predictions(frame, benchmark)
        hashes[cell] = sha256_file(output / 'predictions' / f'{cell}.parquet')
        scores[cell].to_csv(output / 'results' / f'{cell}_per_era.csv')
        write_json(output / 'results' / f'{cell}.json', metrics[cell])
    for metric in ('corr', 'bmc'):
        differences['reproduced_' + metric] = scores[CELLS['p0']][metric]
        differences['historical_' + metric] = scores[REFERENCE_NAME][metric]
        differences[metric + '_delta'] = scores[CELLS['p0']][metric] - scores[REFERENCE_NAME][metric]
    differences.to_csv(output / 'results/p0_prediction_comparison_by_era.csv')
    gate.update({'registration_sha256': registration['registration_sha256'],
                 'prediction_sha256': hashes[CELLS['p0']], 'reference_sha256': REFERENCE_SHA,
                 'corr_mean_delta': metrics[CELLS['p0']]['corr_mean'] - metrics[REFERENCE_NAME]['corr_mean'],
                 'bmc_mean_delta': metrics[CELLS['p0']]['bmc_mean'] - metrics[REFERENCE_NAME]['bmc_mean']})
    write_json(output / 'P0_REPRODUCTION.json', gate)
    contrasts = {}
    if p1_complete:
        a, b = scores[CELLS['p1']], scores[CELLS['p0']]
        delta = a.bmc - b.bmc
        dates = with_date(p0).groupby('era').date.first().reindex(delta.index)
        years = pd.to_datetime(dates).dt.year
        fold_deltas = {str(f): float(delta.loc[g.index].mean()) for f, g in a.groupby('cv_fold')}
        year_deltas = {str(year): float(delta.loc[years.eq(year)].mean()) for year in sorted(years.unique())}
        interval = moving_block_bootstrap_delta(a.bmc, b.bmc, block_length=13, n_resamples=4000, seed=20261112, confidence=.95)
        correlation, correlation_era = prediction_comparison(frames[CELLS['p1']], p0)
        correlation_era.to_csv(output / 'results/p1_vs_p0_predictions_by_era.csv')
        contrasts[CELLS['p1'] + '_minus_' + CELLS['p0']] = {
            'bmc_delta': interval, 'fold_deltas': fold_deltas, 'year_deltas': year_deltas,
            'corr_mean_delta': float((a['corr'] - b['corr']).mean()),
            'last_200_bmc_delta': float(delta.tail(200).mean()),
            'prediction_pearson': correlation['prediction_pearson'],
            'prediction_spearman': correlation['prediction_spearman'],
            'diagnostic_interpretation': ('SUPPORTED_ON_CONSUMED_SUPPORT_ONLY' if interval['interval'][0] > 0
                and all(value > 0 for value in [*fold_deltas.values(), *year_deltas.values()]) else 'UNCONFIRMED'),
        }
    summary = {'status': ('P0_REPRODUCTION_FAILED_P1_BLOCKED' if not gate['passed'] else
                          'P1_COMPLETE_CONSUMED_DIAGNOSTIC' if p1_complete else 'P0_PASSED_P1_READY'),
               **FLAGS, 'registration_sha256': registration['registration_sha256'],
               'p0_reproduction': gate, 'scores': metrics, 'contrasts': contrasts,
               'fits': fits, 'prediction_workers': predicts, 'predictions_sha256': hashes,
               'support_rows': len(reference), 'support_eras': int(reference.era.nunique()),
               'limitations': LIMITATIONS}
    write_json(output / 'summary.json', summary)
    _report(output, summary, scores)
    print(json.dumps({'event': 'summarized', 'status': summary['status'], 'p0_passed': gate['passed']}), flush=True)
    return summary


def _report(output, summary, scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for name, table in scores.items():
        for ax, metric in zip(axes, ('corr', 'bmc')):
            ax.plot(table.index.astype(int), table[metric].cumsum(), label=name, linewidth=1.1)
            ax.set_ylabel('Cumulative ' + metric.upper() + (' proxy' if metric == 'bmc' else ''))
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel('Era (consumed development)')
    fig.tight_layout()
    fig.savefig(output / 'plots/cumulative_corr_bmc.png', dpi=150)
    plt.close(fig)
    gate = summary['p0_reproduction']
    lines = ['# Full-support reproduction and recipe comparison', '',
             'Status: ' + summary['status'], '',
             f"P0: passed={gate['passed']}; max absolute error={gate['max_abs_error']:.16g}; rows outside frozen1e-12 tolerance={gate['rows_outside_tolerance']}.", '',
             '| Cell | CORR | BMC proxy | Last200 BMC | Benchmark Spearman | BMC drawdown |',
             '|---|---:|---:|---:|---:|---:|']
    for name, m in summary['scores'].items():
        lines.append(f"| {name} | {m['corr_mean']:.9f} | {m['bmc_mean']:.9f} | {m['bmc_last_200_eras']['mean']:.9f} | {m['spearman_with_benchmark_mean']:.6f} | {m['bmc']['max_drawdown']:.6f} |")
    for name, c in summary['contrasts'].items():
        lines += ['', name, '', f"BMC delta={c['bmc_delta']['mean_delta']:+.9f}; registered95% interval={c['bmc_delta']['interval']}",
                  f"Fold deltas: {c['fold_deltas']}; calendar-year deltas: {c['year_deltas']}", c['diagnostic_interpretation']]
    lines += ['', '![Cumulative scores](plots/cumulative_corr_bmc.png)', '', *LIMITATIONS, '',
              'The hash256 score is a frozen descriptive bridge; no additional inferential contrast was registered for it.',
              'If P0 failed, preserve and investigate these artifacts. Do not rerun a fit or relax the tolerance under this registration.', '']
    (output / 'experiment.md').write_text('\n'.join(lines))


def run_stage(output, stage):
    output = Path(output).resolve()
    registration = load_registration(output)
    if stage == 'p1':
        require_p0_pass(output, registration)
    for f in (0, 1):
        if any(path.exists() for path in _paths(output, stage, f).values()):
            raise FileExistsError('stage has existing attempts/artifacts; fitting cannot be repeated')
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}
    for f in (0, 1):
        for command, timeout in [('fit-fold', registration['limits']['fit_timeout_seconds']),
                                 ('predict-fold', registration['limits']['predict_timeout_seconds'])]:
            worker_command = [sys.executable, '-m', 'competition.full_support_recipe_diagnostic', command,
                              '--output-dir', str(output), '--stage', stage, '--fold', str(f)]
            log_path = output / 'logs' / f'{CELLS[stage]}_fold{f}_{command}.log'
            failure_path = output / 'logs' / f'{CELLS[stage]}_fold{f}_{command}_failure.json'
            if log_path.exists() or failure_path.exists():
                raise FileExistsError('worker log already exists; stage cannot be retried')
            try:
                with log_path.open('x') as log:
                    subprocess.run(worker_command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, text=True, check=True,
                                   timeout=timeout)
            except subprocess.TimeoutExpired as error:
                write_json(failure_path, {
                    'stage': stage, 'fold': f, 'command': command, 'timeout_seconds': timeout,
                    'failure': 'timeout', 'details': str(error), 'log_sha256': sha256_file(log_path),
                }, exclusive=True)
                raise
            except subprocess.CalledProcessError as error:
                write_json(failure_path, {
                    'stage': stage, 'fold': f, 'command': command, 'timeout_seconds': timeout,
                    'failure': 'worker_exit', 'returncode': error.returncode,
                    'log_sha256': sha256_file(log_path),
                }, exclusive=True)
                raise
    summary = summarize(output)
    if not summary['p0_reproduction']['passed']:
        raise RuntimeError('P0 failed its frozen prediction tolerance; evidence saved and P1 blocked')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'p0', 'p1', 'summarize', 'fit-fold', 'predict-fold'))
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--stage', choices=tuple(CELLS))
    parser.add_argument('--fold', type=int, choices=(0, 1))
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        prepare(args.output_dir)
    elif args.command in ('p0', 'p1'):
        run_stage(args.output_dir, args.command)
    elif args.command == 'summarize':
        summarize(args.output_dir)
    elif args.stage is None or args.fold is None:
        parser.error('worker commands require --stage and --fold')
    elif args.command == 'fit-fold':
        fit_worker(args.output_dir, args.stage, args.fold)
    else:
        predict_worker(args.output_dir, args.stage, args.fold)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
