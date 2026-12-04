"""Two-fit original-capacity sampling diagnostic on consumed development data.

``prepare`` verifies and freezes the experiment without fitting. ``run`` fits
one canonical hash256 model per fold in separate processes, then scores them
against immutable original-full and low-capacity hash256/300-tree OOF controls.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from competition.deterministic_sampling import (
    DEFAULT_SAMPLING_SEED, HASH_SAMPLING_VERSION,
    select_per_date_hash_keys, selected_ids_sha256,
)
from competition.fold_local_residual_ic_selection import (
    BASE_PARAMS, DATA_PATH, BENCHMARK_PATH, FEATURES_JSON, TARGET, BENCHMARK,
    chronological_folds, sha256_file, validate_selection_manifest,
)
from competition.sampling_bridge_diagnostic import (
    MANIFESTS, REFERENCE_PATH, REFERENCE_NAME, read_selected, require_same_support,
)
from competition.scoring import evaluate_predictions, per_era_scores, moving_block_bootstrap_delta

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'local_research/improvement_review_20261111/original_capacity_sampling'
BRIDGE = ROOT / 'local_research/improvement_review_20261111/sampling_bridge'
REFERENCE_RESULT = MANIFESTS.parent / 'results/residual_ic_k512.json'
REFERENCE_SHA = 'feed5dae9e636442c8a61ef2bd999fc6a1f96f89e74edb27e9241379da2e36ee'
CANDIDATE = 'original_hash256'
LOW_CAPACITY = 'hash256_t300'
PARAMS = {
    'n_estimators': 300, 'learning_rate': 0.04, 'num_leaves': 31,
    'max_depth': 6, 'min_child_samples': 500, 'colsample_bytree': 0.5,
    'subsample': 1.0, 'reg_alpha': 0.0, 'reg_lambda': 1.0,
    'random_state': 20261104, 'n_jobs': 1, 'verbosity': -1,
    'deterministic': True, 'force_col_wise': True, 'max_bin': 255,
}
CONTRASTS = [(CANDIDATE, REFERENCE_NAME), (CANDIDATE, LOW_CAPACITY)]
STATUS = {'selection_eligible': False, 'production_promotion': False,
          'submission_performed': False, 'stake_performed': False,
          'official_nmmc': None}


def json_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')


def _same_keys(actual, expected):
    """Require the same keys, hashes AND row order as the previous bridge fit."""
    cols = ['id', 'date', 'sampling_hash']
    try:
        pd.testing.assert_frame_equal(actual[cols].reset_index(drop=True),
                                      expected[cols].reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError('canonical hash256 keys or row order differ from previous bridge') from error


def prepare(output):
    """Freeze only small metadata/keys and existing OOF; never read feature matrices."""
    import lightgbm as lgb

    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('refusing to overwrite prepared experiment')
    if {**BASE_PARAMS, 'max_bin': 255} != PARAMS:
        raise ValueError('historical BASE_PARAMS changed')
    sources = {str(path): sha256_file(path) for path in [
        DATA_PATH, BENCHMARK_PATH, FEATURES_JSON, REFERENCE_PATH, REFERENCE_RESULT,
        BRIDGE / 'predictions' / f'{LOW_CAPACITY}.parquet',
        BRIDGE / 'configs' / f'{LOW_CAPACITY}.json', BRIDGE / 'fit_progress.json',
        Path(__file__).resolve(), ROOT / 'competition/fold_local_residual_ic_selection.py',
        ROOT / 'competition/deterministic_sampling.py',
        ROOT / 'competition/sampling_bridge_diagnostic.py', ROOT / 'competition/scoring.py',
    ]}
    original = json.loads(REFERENCE_RESULT.read_text())
    if sources[str(REFERENCE_PATH)] != REFERENCE_SHA or original['prediction_sha256'] != REFERENCE_SHA:
        raise ValueError('original full OOF hash differs from recorded K512 result')
    if (original['feature_count'] != 512 or original['target'] != TARGET
            or original['benchmark_column'] != BENCHMARK
            or original['selection_eligible'] is not False
            or original['production_promotion'] is not False):
        raise ValueError('original K512 result contract differs')
    low_config = json.loads((BRIDGE / 'configs' / f'{LOW_CAPACITY}.json').read_text())
    expected_low = {**PARAMS, 'num_leaves': 15, 'max_depth': 5,
                    'min_child_samples': 250, 'max_bin': 63}
    if (low_config['params'] != expected_low or low_config['cap'] != 256
            or low_config['sampler'] != 'sha256'
            or low_config['sampling_seed'] != DEFAULT_SAMPLING_SEED):
        raise ValueError('previous hash256_t300 config differs')
    keys = pd.read_parquet(DATA_PATH, columns=['id', 'date', 'era', TARGET])
    if keys[['id', 'date', 'era', TARGET]].isna().any().any() or keys.id.duplicated().any():
        raise ValueError('invalid source keys/targets')
    if keys.groupby('era').date.nunique().ne(1).any() or keys.groupby('date').era.nunique().ne(1).any():
        raise ValueError('date and era are not bijective')
    if not keys.groupby('era').size().eq(2048).all():
        raise ValueError('frozen source must contain exactly 2048 rows per available era')
    reference = pd.read_parquet(REFERENCE_PATH)
    low = pd.read_parquet(BRIDGE / 'predictions' / f'{LOW_CAPACITY}.parquet')
    require_same_support(reference, low)
    progress = json.loads((BRIDGE / 'fit_progress.json').read_text())
    allowed = set(json.loads(FEATURES_JSON.read_text())['feature_sets']['all']) - {'feature_country'}
    frozen_folds, samples, supports = [], {}, []
    for fold in chronological_folds(keys.era.unique()):
        f = fold['fold']
        path = MANIFESTS / f'fold_{f}_k512.json'
        manifest = json.loads(path.read_text())
        features = validate_selection_manifest(manifest, allowed_features=allowed,
            data_sha256=sources[str(DATA_PATH)], benchmark_sha256=sources[str(BENCHMARK_PATH)])
        if (len(features) != 512 or manifest['train_eras'] != fold['train_eras']
                or manifest['validation_eras'] != fold['validation_eras']
                or manifest['inputs']['features_json_sha256'] != sources[str(FEATURES_JSON)]):
            raise ValueError('fold-local feature/fold contract changed')
        ranking = Path(manifest['ranking_path'])
        if sha256_file(ranking) != manifest['ranking_sha256']:
            raise ValueError('fold-local ranking changed')
        sources[str(path)] = sha256_file(path)
        sources[str(ranking)] = manifest['ranking_sha256']
        train_keys = keys.loc[keys.era.isin(fold['train_eras']), ['id', 'date']]
        selected = select_per_date_hash_keys(train_keys, 256, seed=DEFAULT_SAMPLING_SEED)
        prior_keys_path = BRIDGE / 'models' / f'{LOW_CAPACITY}_fold{f}_training_keys.parquet'
        _same_keys(selected, pd.read_parquet(prior_keys_path))
        sources[str(prior_keys_path)] = sha256_file(prior_keys_path)
        prior_records = [r for r in progress if r['candidate'] == LOW_CAPACITY and r['fold'] == f]
        if len(prior_records) != 1:
            raise ValueError('missing or duplicate previous fit record')
        prior = prior_records[0]
        if selected_ids_sha256(selected) != prior['training_ids_sha256']:
            raise ValueError('previous fit training-ID hash differs')
        prior_model = BRIDGE / 'models' / f'{LOW_CAPACITY}_fold{f}.txt'
        if sha256_file(prior_model) != prior['model_sha256']:
            raise ValueError('previous fitted model changed')
        sources[str(prior_model)] = prior['model_sha256']
        support = keys.loc[keys.era.isin(fold['validation_eras']), ['id', 'era', TARGET]].copy()
        support['cv_fold'] = f
        require_same_support(reference.loc[reference.cv_fold.eq(f)], support)
        for frame in (reference, low):
            rows = frame.loc[frame.cv_fold.eq(f)]
            if not rows.feature_manifest_sha256.eq(manifest['manifest_sha256']).all():
                raise ValueError('OOF feature manifest differs from frozen fold')
        if not low.loc[low.cv_fold.eq(f), 'model_sha256'].eq(prior['model_sha256']).all():
            raise ValueError('previous OOF model hash differs from saved model')
        source_fold = [item for item in original['folds'] if item['fold'] == f]
        if len(source_fold) != 1 or source_fold[0]['manifest_sha256'] != manifest['manifest_sha256']:
            raise ValueError('original result fold manifest differs')
        if set(selected.id).intersection(support.id):
            raise ValueError('training and validation IDs overlap')
        samples[f], supports = selected, [*supports, support]
        frozen_folds.append({**fold, 'features': features,
            'feature_manifest_sha256': manifest['manifest_sha256'],
            'full_train_rows': len(train_keys), 'train_rows': len(selected),
            'validation_rows': len(support),
            'training_ids_sha256': selected_ids_sha256(selected)})
    support = pd.concat(supports, ignore_index=True)
    require_same_support(reference, support)
    for sub in ('configs', 'models', 'predictions', 'results', 'plots', 'frozen', 'logs'):
        (output / sub).mkdir(parents=True, exist_ok=True)
    frozen_files = {}
    for f, selected in samples.items():
        p = output / 'frozen' / f'fold_{f}_training_keys.parquet'
        selected.to_parquet(p, index=False)
        frozen_files[str(p)] = sha256_file(p)
    support_path = output / 'frozen/validation_support.parquet'
    support.to_parquet(support_path, index=False)
    frozen_files[str(support_path)] = sha256_file(support_path)
    for name, path in [(REFERENCE_NAME, REFERENCE_PATH),
                       (LOW_CAPACITY, BRIDGE / 'predictions' / f'{LOW_CAPACITY}.parquet')]:
        copy = output / 'predictions' / f'{name}.parquet'
        shutil.copyfile(path, copy)
        frozen_files[str(copy)] = sha256_file(copy)
    registration = {
        'version': 'original-capacity-sampling-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'PREREGISTERED_NOT_FITTED', **STATUS,
        'candidate': CANDIDATE, 'params': PARAMS,
        'max_bin_note': 'Original BASE_PARAMS omitted max_bin: LightGBM default 255; explicitly pinned here. Uploaded low-memory config uses 63.',
        'lightgbm_version': lgb.__version__, 'numpy_version': np.__version__, 'pandas_version': pd.__version__,
        'sampling_version': HASH_SAMPLING_VERSION, 'sampling_seed': DEFAULT_SAMPLING_SEED,
        'folds': frozen_folds, 'sources_sha256': sources, 'frozen_files_sha256': frozen_files,
        'contrasts': [{'candidate': c, 'control': b} for c, b in CONTRASTS],
        'bootstrap': {'block_length': 13, 'n_resamples': 4000, 'seed': 20261111,
                      'confidence': 0.95, 'bonferroni_confidence': 0.975},
        'secondary_exploratory': 'Score these fixed OOF on the same 534528 IDs using the previously verified 300-column neutralizer cache; sampled-support neutralized diagnostics are not official NCORR/NMMC.',
        'stopping_rule': 'Exactly one new fit per fold (two total); no seed/parameter sweep, no full-data refit, no production action.',
        'limitations': [
            'All 2019-2023 validation evidence was previously consumed; intervals do not establish fresh confirmation.',
            'Full means every row of the historical 2048-per-era development source, not the complete tournament population or 1024-per-date production panel.',
            'First contrast estimates the canonical sampling procedure including count, membership and row order; it is not an isolated count-only effect.',
            'Second contrast is the joint leaves/depth/min-child/max-bin parameter-group effect, not any single-parameter effect.',
            'Historical full OOF is reused rather than refitted; source hash/manifest checks cannot re-establish the original unrecorded runtime.',
        ],
        'expected_resource_budget': {'new_fits': 2, 'n_jobs': 1,
                                     'wall_minutes_estimate': [3, 8], 'peak_rss_gib_estimate': [2, 3.5],
                                     'per_fold_timeout_seconds': 900},
    }
    registration['registration_sha256'] = json_hash(registration)
    write_json(output / 'PREREGISTRATION.json', registration)
    write_json(output / 'configs' / f'{CANDIDATE}.json',
               {'params': PARAMS, 'sampling_seed': DEFAULT_SAMPLING_SEED, 'rows_per_date': 256, **STATUS})
    print(json.dumps({'event': 'prepared_no_training', 'output': str(output),
                      'registration_sha256': registration['registration_sha256'],
                      'folds': [{k: f[k] for k in ('fold', 'full_train_rows', 'train_rows', 'validation_rows')} for f in frozen_folds]}), flush=True)
    return registration


def load_registration(output):
    import lightgbm as lgb
    output = Path(output).resolve()
    data = json.loads((output / 'PREREGISTRATION.json').read_text())
    unsigned = dict(data)
    declared = unsigned.pop('registration_sha256')
    if json_hash(unsigned) != declared or data['params'] != PARAMS:
        raise ValueError('preregistration or parameters changed')
    if lgb.__version__ != data['lightgbm_version'] or np.__version__ != data['numpy_version'] or pd.__version__ != data['pandas_version']:
        raise ValueError('prepared numerical runtime changed')
    for path, digest in {**data['sources_sha256'], **data['frozen_files_sha256']}.items():
        if sha256_file(path) != digest:
            raise ValueError(f'frozen input changed: {path}')
    return data


def fit_fold(output, fold_number):
    import lightgbm as lgb
    output = Path(output).resolve()
    registration = load_registration(output)
    fold = next(f for f in registration['folds'] if f['fold'] == fold_number)
    model_path = output / 'models' / f'{CANDIDATE}_fold{fold_number}.txt'
    pred_path = output / 'predictions' / f'{CANDIDATE}_fold{fold_number}.parquet'
    record_path = output / 'results' / f'fit_fold{fold_number}.json'
    if any(p.exists() for p in (model_path, pred_path, record_path)):
        raise FileExistsError('refusing to overwrite an attempted fold fit')
    started = time.monotonic()
    selected = pd.read_parquet(output / 'frozen' / f'fold_{fold_number}_training_keys.parquet')
    if selected_ids_sha256(selected) != fold['training_ids_sha256']:
        raise ValueError('frozen training ID order differs')
    support = pd.read_parquet(output / 'frozen/validation_support.parquet')
    support = support.loc[support.cv_fold.eq(fold_number)].copy()
    features = fold['features']
    train = read_selected(selected.id.tolist(), features)
    valid = read_selected(support.id.tolist(), features)
    valid['cv_fold'] = fold_number
    require_same_support(valid, support)
    if (len(train) != fold['train_rows'] or set(train.era.unique()) != set(fold['train_eras'])
            or int(train.era.max()) + 13 >= int(valid.era.min())
            or set(train.id).intersection(valid.id)):
        raise ValueError('training support or embargo differs')
    print(json.dumps({'event': 'fit_start', 'candidate': CANDIDATE,
                      'fold': fold_number, 'train_rows': len(train), 'validation_rows': len(valid)}), flush=True)
    # Match historical fit_selected_models' pandas input path. Both it and the
    # bridge NumPy path resolve int8 + float32 features to float32 in LightGBM.
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(train[features], train[TARGET])
    if model.n_estimators_ != 300:
        raise ValueError('fit did not produce the frozen 300 trees')
    del train
    gc.collect()
    prediction = model.predict(valid[features])
    if not np.isfinite(prediction).all():
        raise ValueError('nonfinite predictions')
    model.booster_.save_model(str(model_path))
    if '[max_bin: 255]' not in model_path.read_text():
        raise ValueError('saved booster did not use max_bin=255')
    frame = valid[['id', 'era', TARGET, 'cv_fold']].copy()
    frame['prediction'] = prediction
    frame['model_sha256'] = sha256_file(model_path)
    frame['feature_manifest_sha256'] = fold['feature_manifest_sha256']
    frame.to_parquet(pred_path, index=False)
    record = {'candidate': CANDIDATE, 'fold': fold_number,
              'train_rows': fold['train_rows'], 'valid_rows': len(valid),
              'seconds': time.monotonic() - started,
              'process_peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
              'training_ids_sha256': fold['training_ids_sha256'],
              'feature_manifest_sha256': fold['feature_manifest_sha256'],
              'model_sha256': sha256_file(model_path), 'prediction_sha256': sha256_file(pred_path),
              'effective_max_bin': 255, 'effective_num_trees': model.n_estimators_,
              'registration_sha256': registration['registration_sha256']}
    write_json(record_path, record)
    print(json.dumps({'event': 'fit_done', **record}), flush=True)


def summarize(output):
    output = Path(output).resolve()
    registration = load_registration(output)
    pieces, records = [], []
    for fold in registration['folds']:
        f = fold['fold']
        record = json.loads((output / 'results' / f'fit_fold{f}.json').read_text())
        model_path = output / 'models' / f'{CANDIDATE}_fold{f}.txt'
        pred_path = output / 'predictions' / f'{CANDIDATE}_fold{f}.parquet'
        if (sha256_file(model_path) != record['model_sha256']
                or sha256_file(pred_path) != record['prediction_sha256']
                or record['registration_sha256'] != registration['registration_sha256']
                or record['training_ids_sha256'] != fold['training_ids_sha256']):
            raise ValueError('completed fit provenance differs')
        frame = pd.read_parquet(pred_path)
        if (not frame.cv_fold.eq(f).all() or len(frame) != fold['validation_rows']
                or not frame.feature_manifest_sha256.eq(fold['feature_manifest_sha256']).all()
                or not frame.model_sha256.eq(record['model_sha256']).all()):
            raise ValueError('completed fit OOF provenance differs')
        pieces.append(frame)
        records.append(record)
    frames = {CANDIDATE: pd.concat(pieces, ignore_index=True)}
    frames.update({name: pd.read_parquet(output / 'predictions' / f'{name}.parquet')
                   for name in (REFERENCE_NAME, LOW_CAPACITY)})
    support = pd.read_parquet(output / 'frozen/validation_support.parquet')
    for frame in frames.values():
        require_same_support(frame, support)
    frames[CANDIDATE].to_parquet(output / 'predictions' / f'{CANDIDATE}.parquet', index=False)
    benchmark = pd.read_parquet(BENCHMARK_PATH, columns=['id', 'era', BENCHMARK])
    metrics, scores = {}, {}
    for name, frame in frames.items():
        scores[name] = per_era_scores(frame, benchmark)
        metrics[name] = evaluate_predictions(frame, benchmark)
        scores[name].to_csv(output / 'results' / f'{name}_per_era.csv')
        write_json(output / 'results' / f'{name}.json', metrics[name])
    contrasts = {}
    for candidate, baseline in CONTRASTS:
        a, b = scores[candidate], scores[baseline]
        contrasts[candidate + '_minus_' + baseline] = {
            'bmc_delta': moving_block_bootstrap_delta(a.bmc, b.bmc, block_length=13, n_resamples=4000, seed=20261111),
            'bmc_bonferroni': moving_block_bootstrap_delta(a.bmc, b.bmc, block_length=13, n_resamples=4000, seed=20261111, confidence=.975),
            'fold_deltas': {str(f): float((g.bmc - b.loc[g.index, 'bmc']).mean()) for f, g in a.groupby('cv_fold')},
            'corr_mean_delta': float((a['corr'] - b['corr']).mean()),
            'last_200_bmc_delta': float((a.bmc - b.bmc).tail(200).mean()),
        }
    summary = {'status': 'CONSUMED_DEVELOPMENT_DIAGNOSTIC', **STATUS,
               'registration_sha256': registration['registration_sha256'],
               'scores': metrics, 'contrasts': contrasts, 'fits': records,
               'support_rows': len(support), 'support_eras': int(support.era.nunique()),
               'limitations': registration['limitations']}
    write_json(output / 'summary.json', summary)
    _report(output, summary, scores)
    return summary


def _report(output, summary, scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for name, frame in scores.items():
        for ax, metric in zip(axes, ('corr', 'bmc')):
            ax.plot(frame.index.astype(int), frame[metric].cumsum(), label=name, linewidth=1.2)
            ax.set_ylabel('Cumulative ' + metric.upper() + (' proxy' if metric == 'bmc' else ''))
            ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel('Era (consumed development)')
    fig.tight_layout()
    fig.savefig(output / 'plots/cumulative_corr_bmc.png', dpi=150)
    plt.close(fig)
    lines = ['# Original-capacity sampling diagnostic', '',
             'Two new fits restore original 300-tree / 31-leaf / depth-6 / min-child-500 / max-bin-255 parameters on canonical hash256.',
             'The full-sample control and low-capacity 300-tree comparator are reused frozen OOF files.', '',
             '| Model | CORR | BMC proxy | Last 200 BMC | Benchmark Spearman | BMC drawdown |',
             '|---|---:|---:|---:|---:|---:|']
    for name, m in summary['scores'].items():
        lines.append(f"| {name} | {m['corr_mean']:.6f} | {m['bmc_mean']:.6f} | {m['bmc_last_200_eras']['mean']:.6f} | {m['spearman_with_benchmark_mean']:.6f} | {m['bmc']['max_drawdown']:.6f} |")
    lines += ['', '| Contrast | Delta BMC | 95% interval | Bonferroni 97.5% interval | Fold deltas |',
              '|---|---:|---|---|---|']
    for name, c in summary['contrasts'].items():
        lines.append(f"| {name} | {c['bmc_delta']['mean_delta']:+.6f} | {c['bmc_delta']['interval']} | {c['bmc_bonferroni']['interval']} | {c['fold_deltas']} |")
    lines += ['', '![Cumulative scores](plots/cumulative_corr_bmc.png)', '', *summary['limitations'], '',
              'Secondary neutralized scoring on verified identical support is exploratory and is not official NCORR/NMMC.',
              'Stop after the two declared fits. No production promotion, upload or stake is part of this runner.', '']
    (output / 'experiment.md').write_text('\n'.join(lines))


def run(output):
    output = Path(output).resolve()
    registration = load_registration(output)
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
    for fold in registration['folds']:
        subprocess.run([sys.executable, '-m', 'competition.original_capacity_sampling_diagnostic',
                        'fit-fold', '--output-dir', str(output), '--fold', str(fold['fold'])],
                       cwd=ROOT, env=env, check=True, timeout=900)
    return summarize(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'summarize', 'fit-fold'))
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--fold', type=int, choices=(0, 1))
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        prepare(args.output_dir)
    elif args.command == 'run':
        run(args.output_dir)
    elif args.command == 'summarize':
        summarize(args.output_dir)
    elif args.fold is None:
        parser.error('fit-fold requires --fold')
    else:
        fit_fold(args.output_dir, args.fold)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
