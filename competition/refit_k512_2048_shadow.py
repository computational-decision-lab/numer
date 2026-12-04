"""Extend the reproduced 2,048-stock K512 support to the frozen maturity cutoff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from competition import full_support_recipe_diagnostic as p0
from competition.fold_local_residual_ic_selection import validate_selection_manifest
from competition.portable_predict import export_lgbm, load_bundle, make_predict, predict_component, save_bundle
from competition.refit_old_k512_shadow import (
    CUTOFF, DEFAULT_FEATURES, DEFAULT_VALIDATION, FLAGS, LEGACY_FILE_SHA256, LEGACY_MANIFEST,
    P0_REGISTRATION_SHA256, feature_hash, parity,
)

CANDIDATE = 'legacy_k512_mature_2048'
TARGET = p0.TARGET
PER_DATE = 2048
VALIDATION_KEYS = ['date', 'numerai_ticker', 'data_type', TARGET]
RULE = 'Keep original sampled keys through 2023; extend with the lowest pandas hash of (ticker, date), using mature rows and preserving source order.'
PRIOR_REGISTRATION = p0.DEFAULT_OUTPUT / 'PREREGISTRATION.json'
PRIOR_REPLAY = p0.DEFAULT_OUTPUT / 'P0_REPRODUCTION.json'
PRIOR_PREDICTIONS = p0.DEFAULT_OUTPUT / 'predictions/original_full_reproduced.parquet'


def extend_dates(source: Path, after: str, cutoff: str, features: list[str]):
    """Read features only for date-complete row groups with eligible sample keys."""
    parquet = pq.ParquetFile(source)
    date_column = parquet.schema.names.index('date')
    last_date = None
    for number in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(number).column(date_column).statistics
        if stats is None or not stats.has_min_max or (last_date and stats.min <= last_date):
            raise ValueError('validation row groups must have strictly separated dates')
        last_date = stats.max
        if stats.max <= after or stats.min > cutoff:
            continue
        keys = parquet.read_row_group(number, columns=VALIDATION_KEYS, use_threads=False).to_pandas()
        eligible = keys.loc[keys.date.gt(after) & keys.date.le(cutoff) & keys.data_type.eq('validation')
                            & keys[TARGET].between(0, 1)].copy()
        if eligible.empty:
            continue
        if (eligible[['date', 'numerai_ticker']].isna().any().any()
                or eligible.duplicated(['date', 'numerai_ticker']).any()):
            raise ValueError('invalid input security/date keys')
        eligible['_hash'] = pd.util.hash_pandas_object(eligible[['numerai_ticker', 'date']], index=False)
        selected = eligible.sort_values(['date', '_hash', 'numerai_ticker']).groupby('date', sort=False).head(PER_DATE).sort_index()
        if not selected.groupby('date').size().eq(PER_DATE).all():
            raise ValueError('fewer than 2,048 mature rows are available for a selected date')
        selected['id'] = selected.date + ':' + selected.numerai_ticker
        projected = parquet.read_row_group(number, columns=features, use_threads=False).take(selected.index.to_numpy()).to_pandas() if features else None
        selected = selected[['id', 'date', TARGET]].reset_index(drop=True)
        yield selected if projected is None else pd.concat([selected, projected], axis=1)


def prepare(output: Path) -> dict:
    paths = [Path(__file__), Path(p0.__file__), p0.DATA_PATH, p0.BENCHMARK_PATH, DEFAULT_VALIDATION,
             DEFAULT_FEATURES, LEGACY_MANIFEST, PRIOR_REGISTRATION, PRIOR_REPLAY, PRIOR_PREDICTIONS,
             p0.ROOT / 'competition/portable_predict.py', p0.ROOT / 'competition/refit_old_k512_shadow.py']
    sources = {str(path): p0.sha256_file(path) for path in paths}
    prior = json.loads(PRIOR_REGISTRATION.read_text())
    prior_digest = prior.pop('registration_sha256')
    replay = json.loads(PRIOR_REPLAY.read_text())
    if (prior_digest != P0_REGISTRATION_SHA256 or p0.canonical_hash(prior) != prior_digest
            or prior['params'] != p0.PARAMS or replay['registration_sha256'] != prior_digest
            or replay['passed'] is not True or replay['max_abs_error'] != 0
            or replay['prediction_sha256'] != sources[str(PRIOR_PREDICTIONS)]
            or sources[str(LEGACY_MANIFEST)] != LEGACY_FILE_SHA256):
        raise ValueError('historical recipe or reproduction lineage differs')
    allowed = set(json.loads(DEFAULT_FEATURES.read_text())['feature_sets']['all']) - {'feature_country'}
    manifest = json.loads(LEGACY_MANIFEST.read_text())
    features = validate_selection_manifest(manifest, allowed_features=allowed,
        data_sha256=sources[str(p0.DATA_PATH)], benchmark_sha256=sources[str(p0.BENCHMARK_PATH)])
    if features != prior['folds'][1]['recipes']['p0']['features'] or len(features) != 512:
        raise ValueError('historical feature count or ordering differs')
    history = pd.read_parquet(p0.DATA_PATH, columns=p0.KEY_COLUMNS)
    if (history.isna().any().any() or history.id.duplicated().any()
            or not history[TARGET].between(0, 1).all() or not history.groupby('date').size().eq(PER_DATE).all()):
        raise ValueError('historical training panel coverage changed')
    last_history = history.date.max()
    if last_history != '2023-12-29':
        raise ValueError('historical panel end changed')
    additional = pd.concat(extend_dates(DEFAULT_VALIDATION, last_history, CUTOFF, []), ignore_index=True)
    expected_dates = pd.date_range(last_history, CUTOFF, freq='W-FRI').strftime('%Y-%m-%d').tolist()[1:]
    if sorted(additional.date.unique()) != expected_dates:
        raise ValueError('extension is missing expected mature weeks')
    keys = pd.concat([history[['id', 'date', TARGET]], additional], ignore_index=True)
    if keys.id.duplicated().any() or not keys.date.is_monotonic_increasing:
        raise ValueError('mature sample duplicates or reordered dates')
    output.mkdir(parents=True, exist_ok=False)
    keys_path = output / 'training_keys.parquet'
    keys.to_parquet(keys_path, index=False)
    config = {'created_utc': p0.now(), 'candidate': CANDIDATE, 'data_version': 'v6.0', 'target': TARGET,
              'status': 'SHADOW_ONLY', 'training_rule': RULE, 'maturity_cutoff': CUTOFF, 'rows_per_date': PER_DATE,
              'dates': int(keys.date.nunique()), 'training_rows': len(keys), 'historical_rows': len(history),
              'historical_eras': sorted(history.era.unique().astype(int).tolist()), 'extension_rows': len(additional),
              'first_date': keys.date.min(), 'last_history_date': last_history,
              'params': p0.PARAMS, 'runtime': p0.runtime(), 'features': features, 'source_sha256': sources,
              'training_keys_sha256': p0.sha256_file(keys_path), 'historical_recipe_registration': prior_digest,
              **FLAGS}
    config['registration_sha256'] = p0.canonical_hash(config)
    p0.write_json(output / 'registration.json', config, exclusive=True)
    print(json.dumps({key: config[key] for key in ('candidate', 'training_rows', 'dates', 'extension_rows', 'registration_sha256')}), flush=True)
    return config


def fit(output: Path) -> None:
    config = json.loads((output / 'registration.json').read_text())
    digest = config['registration_sha256']
    unsigned = {key: value for key, value in config.items() if key != 'registration_sha256'}
    if (p0.canonical_hash(unsigned) != digest or config['runtime'] != p0.runtime()
            or config['params'] != p0.PARAMS or config['training_rule'] != RULE):
        raise ValueError('shadow registration differs')
    for path, expected in config['source_sha256'].items():
        if p0.sha256_file(path) != expected:
            raise ValueError(f'shadow source changed: {path}')
    keys_path = output / 'training_keys.parquet'
    if p0.sha256_file(keys_path) != config['training_keys_sha256']:
        raise ValueError('shadow training keys changed')
    keys = pd.read_parquet(keys_path)
    work = output / 'fit_working'
    model_dir = output / 'fit'
    if model_dir.exists():
        raise FileExistsError(model_dir)
    work.mkdir()
    features = config['features']
    started = time.monotonic()
    matrix = np.empty((len(keys), len(features)), dtype=np.float32, order='F')
    offset = 0

    def add(batch):
        nonlocal offset
        count = len(batch)
        expected = keys.iloc[offset:offset + count]
        for column in ('id', 'date', TARGET):
            if not np.array_equal(batch[column].to_numpy(), expected[column].to_numpy()):
                raise ValueError(f'refetched training rows or order differ: {column} at {offset}')
        matrix[offset:offset + count] = p0.float32_matrix(batch, features)
        offset += count

    for batch in p0.feature_batches(p0.DATA_PATH, config['historical_eras'], features):
        add(batch)
    if offset != config['historical_rows']:
        raise ValueError('historical training rows incomplete')
    for batch in extend_dates(DEFAULT_VALIDATION, config['last_history_date'], CUTOFF, features):
        add(batch)
    if offset != len(keys):
        raise ValueError('mature training rows incomplete')
    training = pd.DataFrame(matrix, columns=features, copy=False)
    fit_started = time.monotonic()
    print(json.dumps({'event': 'shadow_fit_start', 'rows': offset, 'materialize_seconds': fit_started - started}), flush=True)
    model = lgb.LGBMRegressor(**p0.PARAMS).fit(training, keys[TARGET].to_numpy(dtype=np.float32))
    booster = model.booster_
    fit_seconds = time.monotonic() - fit_started
    if booster.num_trees() != p0.PARAMS['n_estimators'] or booster.feature_name() != features:
        raise ValueError('shadow trees or ordered feature names differ')
    tree = work / 'model.txt'
    booster.save_model(str(tree))
    fixture = training.tail(PER_DATE * 2).copy()
    fixture.index = pd.MultiIndex.from_arrays([keys.date.tail(len(fixture)), keys.id.tail(len(fixture)).str.split(':', n=1).str[1]],
                                              names=['date', 'numerai_ticker'])
    del training, matrix, model
    component = export_lgbm(booster, features)
    native = booster.predict(fixture, num_threads=1, validate_features=True)
    reloaded = lgb.Booster(model_file=str(tree)).predict(fixture, num_threads=1, validate_features=True)
    model_hash = p0.sha256_file(tree)
    expected_rank = pd.Series(native, index=fixture.index).groupby(level='date').rank(method='average', pct=True)
    fixture.to_parquet(work / 'golden_features.parquet')
    pd.DataFrame({'raw': native, 'prediction': expected_rank}, index=fixture.index).to_parquet(work / 'golden_predictions.parquet')
    metadata = {'status': 'SHADOW_ONLY', 'candidate': CANDIDATE, 'target': TARGET, 'data_version': 'v6.0',
                'input_contract': 'raw_feature_subset_v1', 'feature_names': features, 'feature_names_sha256': feature_hash(features),
                'training_rows': offset, 'training_dates': config['dates'], 'rows_per_date': PER_DATE,
                'maturity_cutoff': CUTOFF, 'registration_sha256': digest, 'actual_trees': booster.num_trees(),
                'model_sha256': model_hash, 'fit_seconds': fit_seconds, **FLAGS}
    save_bundle([component], [1.0], work / 'inference_bundle', metadata=metadata)
    bundle = load_bundle(work / 'inference_bundle')
    rank = make_predict(bundle['components'], bundle['weights'])(fixture)
    pd.testing.assert_index_equal(rank.index, fixture.index)
    result = {**metadata, 'finished_utc': p0.now(), 'golden_rows': len(fixture),
              'native_reload_error': parity(native, reloaded, 'reload'),
              'portable_raw_error': parity(native, predict_component(bundle['components'][0], fixture), 'portable raw'),
              'portable_rank_error': parity(expected_rank.to_numpy(), rank.prediction.to_numpy(), 'portable rank'),
              'bundle_sha256': p0.sha256_file(work / 'inference_bundle/bundle.json'),
              'golden_features_sha256': p0.sha256_file(work / 'golden_features.parquet'),
              'golden_predictions_sha256': p0.sha256_file(work / 'golden_predictions.parquet'),
              'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'official_nmmc': None}
    p0.write_json(work / 'summary.json', result, exclusive=True)
    work.rename(model_dir)
    print(json.dumps({key: result[key] for key in ('candidate', 'training_rows', 'fit_seconds', 'peak_rss_bytes', 'portable_raw_error', 'portable_rank_error')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'fit'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.command == 'prepare' else fit)(args.output.resolve())


if __name__ == '__main__':
    main()
