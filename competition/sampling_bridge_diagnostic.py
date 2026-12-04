"""Bounded, preregistered sampling diagnostic on consumed Jupiter development data.

Never reads full-mature selected features into an earlier fold or mutates a
Numerai account. Run after reading the experiment PREREGISTRATION.md.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from competition.deterministic_sampling import select_per_date_hash_keys
from competition.fold_local_residual_ic_selection import (
    DATA_PATH, BENCHMARK_PATH, FEATURES_JSON, TARGET, BENCHMARK,
    chronological_folds, sha256_file, validate_selection_manifest,
)
from competition.refit_residual_ic_shadow import LOW_MEMORY_PARAMS
from competition.scoring import evaluate_predictions, per_era_scores, moving_block_bootstrap_delta

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / 'local_research/fold_local_residual_ic_selection_20261109/manifests'
DEFAULT_OUTPUT = ROOT / 'local_research/improvement_review_20261111/sampling_bridge'
REFERENCE_PATH = ROOT / 'local_research/fold_local_residual_ic_selection_20261109/predictions/residual_ic_k512.parquet'
REFERENCE_NAME = 'historical_k512_300_reference'
CONFIGS = {
    'legacy_head256': {'sampler': 'head', 'cap': 256, 'trees': 120},
    'hash256': {'sampler': 'sha256', 'cap': 256, 'trees': 120},
    'hash512': {'sampler': 'sha256', 'cap': 512, 'trees': 120},
    'hash256_t300': {'sampler': 'sha256', 'cap': 256, 'trees': 300},
}
CONTRASTS = [('hash256', 'legacy_head256'), ('hash512', 'hash256'), ('hash256_t300', 'hash256')]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def read_selected(ids, features):
    """Filter bounded batches before assembling a selected training matrix."""
    wanted = set(ids)
    frames = []
    for batch in pq.ParquetFile(DATA_PATH).iter_batches(
        columns=['id', 'era', TARGET, *features], batch_size=8192, use_threads=False
    ):
        frame = batch.to_pandas()
        mask = frame.id.isin(wanted)
        if mask.any():
            frames.append(frame.loc[mask].copy())
    if not frames:
        raise ValueError('empty sampled support')
    result = pd.concat(frames, ignore_index=True).set_index('id', verify_integrity=True)
    if set(result.index) != wanted:
        raise ValueError('sample missing from feature source')
    result = result.loc[list(ids)].reset_index()
    if not np.isfinite(result[TARGET]).all() or not result[TARGET].between(0, 1).all():
        raise ValueError('invalid mature target')
    return result


def require_same_support(a, b):
    cols = ['id', 'era', TARGET, 'cv_fold']
    for frame in (a, b):
        if not frame.columns.is_unique or not set(cols).issubset(frame.columns):
            raise ValueError('missing or duplicate OOF support columns')
        if frame.empty or frame[cols].isna().any().any():
            raise ValueError('empty or null OOF support')
        if not frame.id.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError('OOF IDs must be nonempty strings')
        if frame.id.duplicated().any():
            raise ValueError('duplicate OOF IDs')
    left = a[cols].sort_values('id').reset_index(drop=True)
    right = b[cols].sort_values('id').reset_index(drop=True)
    try:
        # Parquet can restore equivalent IDs as object or string[python], and
        # equivalent numeric values as different widths/nullable dtypes. Keep
        # exact value comparison: pandas' default floating tolerance is unsafe
        # for a target/support contract.
        pd.testing.assert_frame_equal(left, right, check_dtype=False,
                                      check_exact=True, check_categorical=False)
    except AssertionError as error:
        raise ValueError('OOF ID/era/target/fold support differs') from error


def run(output):
    import lightgbm as lgb

    if output.exists() and any(output.iterdir()):
        raise FileExistsError('refusing to overwrite experiment')
    for sub in ('configs', 'models', 'predictions', 'results', 'plots'):
        (output / sub).mkdir(parents=True, exist_ok=True)
    keys = pd.read_parquet(DATA_PATH, columns=['id', 'date', 'era'])
    if keys[['id', 'date', 'era']].isna().any().any() or keys.id.duplicated().any():
        raise ValueError('invalid source keys')
    if keys.groupby('era').date.nunique().ne(1).any() or keys.groupby('date').era.nunique().ne(1).any():
        raise ValueError('date and era are not bijective')
    folds = chronological_folds(keys.era.unique())
    data_hash, benchmark_hash = sha256_file(DATA_PATH), sha256_file(BENCHMARK_PATH)
    allowed = json.loads(FEATURES_JSON.read_text())['feature_sets']['all']
    allowed = set(allowed) - {'feature_country'}
    manifests = {}
    for fold in folds:
        f = fold['fold']
        manifest = json.loads((MANIFESTS / f'fold_{f}_k512.json').read_text())
        features = validate_selection_manifest(manifest, allowed_features=allowed,
            data_sha256=data_hash, benchmark_sha256=benchmark_hash)
        if manifest['train_eras'] != fold['train_eras'] or manifest['validation_eras'] != fold['validation_eras']:
            raise ValueError('manifest fold differs from actual data')
        if manifest['inputs']['features_json_sha256'] != sha256_file(FEATURES_JSON):
            raise ValueError('feature metadata changed')
        if sha256_file(manifest['ranking_path']) != manifest['ranking_sha256']:
            raise ValueError('ranking changed')
        manifests[f] = (manifest, features)
    for name, cfg in CONFIGS.items():
        params = {**LOW_MEMORY_PARAMS, 'n_estimators': cfg['trees']}
        write_json(output / 'configs' / f'{name}.json', {
            **cfg, 'params': params, 'sampling_seed': 1337,
            'data_sha256': data_hash, 'benchmark_sha256': benchmark_hash,
            'status': 'CONSUMED_DEVELOPMENT_DIAGNOSTIC',
            'selection_eligible': False, 'production_authorized': False,
        })
    parts = {name: [] for name in CONFIGS}
    fit_records = []
    for fold in folds:
        f = fold['fold']
        manifest, features = manifests[f]
        train_keys = keys.loc[keys.era.isin(fold['train_eras'])].copy()
        valid_ids = keys.loc[keys.era.isin(fold['validation_eras']), 'id'].tolist()
        valid = read_selected(valid_ids, features)
        valid_x = valid[features].to_numpy(dtype=np.float32)
        for name, cfg in CONFIGS.items():
            started = time.monotonic()
            if cfg['sampler'] == 'head':
                selected = train_keys.groupby('date', sort=False).head(cfg['cap'])[['id', 'date']]
            else:
                selected = select_per_date_hash_keys(train_keys[['id', 'date']], cfg['cap'], seed=1337)
            ids = selected.id.tolist()
            train = read_selected(ids, features)
            if set(ids).intersection(valid_ids) or int(train.era.max()) + 13 >= int(valid.era.min()):
                raise ValueError('train/valid leakage or embargo failure')
            print(json.dumps({'event': 'fit_start', 'candidate': name, 'fold': f,
                              'train_rows': len(train), 'valid_rows': len(valid)}), flush=True)
            model = lgb.LGBMRegressor(**LOW_MEMORY_PARAMS)
            model.set_params(n_estimators=cfg['trees'])
            model.fit(train[features].to_numpy(dtype=np.float32), train[TARGET].to_numpy(dtype=np.float32))
            pred = model.predict(valid_x)
            if not np.isfinite(pred).all():
                raise ValueError('nonfinite predictions')
            model_path = output / 'models' / f'{name}_fold{f}.txt'
            model.booster_.save_model(str(model_path))
            model_hash = sha256_file(model_path)
            record = valid[['id', 'era', TARGET]].copy()
            record['prediction'], record['cv_fold'] = pred, f
            record['model_sha256'] = model_hash
            record['feature_manifest_sha256'] = manifest['manifest_sha256']
            parts[name].append(record)
            selected.to_parquet(output / 'models' / f'{name}_fold{f}_training_keys.parquet', index=False)
            result = {'candidate': name, 'fold': f, 'train_rows': len(train), 'valid_rows': len(valid),
                      'seconds': time.monotonic() - started, 'model_sha256': model_hash,
                      'training_ids_sha256': hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest(),
                      'process_peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                      'feature_manifest_sha256': manifest['manifest_sha256']}
            fit_records.append(result)
            write_json(output / 'fit_progress.json', fit_records)
            print(json.dumps({'event': 'fit_done', **result}), flush=True)
            del train, model
            gc.collect()
        del valid, valid_x
        gc.collect()
    frames = {name: pd.concat(values, ignore_index=True) for name, values in parts.items()}
    for name, frame in frames.items():
        frame.to_parquet(output / 'predictions' / f'{name}.parquet', index=False)
    return _summarize_predictions(output, frames, fit_records)


def summarize_existing(output):
    """Recover scores/reports from saved fits without invoking training.

    Existing prediction and model files are read only. Missing or inconsistent
    fit records fail before scoring; results, plots and reports may be rebuilt
    in the original output directory.
    """
    output = Path(output)
    paths = {name: output / 'predictions' / f'{name}.parquet' for name in CONFIGS}
    progress_path = output / 'fit_progress.json'
    missing = [str(path) for path in [*paths.values(), progress_path] if not path.is_file()]
    if missing:
        raise FileNotFoundError('cannot summarize incomplete experiment: ' + ', '.join(missing))
    frames = {name: pd.read_parquet(path) for name, path in paths.items()}
    fit_records = json.loads(progress_path.read_text())
    if not isinstance(fit_records, list) or not fit_records:
        raise ValueError('fit_progress must contain completed fit records')
    expected = {(name, int(fold)) for name, frame in frames.items() for fold in frame.cv_fold.unique()}
    actual = [(record['candidate'], int(record['fold'])) for record in fit_records]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('fit_progress candidate/fold support differs from predictions')
    for record in fit_records:
        name, fold = record['candidate'], int(record['fold'])
        rows = frames[name].loc[frames[name].cv_fold.eq(fold)]
        if len(rows) != record['valid_rows']:
            raise ValueError('fit_progress validation row count differs from predictions')
        for column in ('model_sha256', 'feature_manifest_sha256'):
            if column not in rows or not rows[column].eq(record[column]).all():
                raise ValueError('fit_progress artifact hashes differ from predictions')
        model_path = output / 'models' / f'{name}_fold{fold}.txt'
        if not model_path.is_file() or sha256_file(model_path) != record['model_sha256']:
            raise ValueError('saved model file hash differs from fit_progress')
    return _summarize_predictions(output, frames, fit_records, summarized_existing=True)


def _summarize_predictions(output, frames, fit_records, *, summarized_existing=False):
    output = Path(output)
    benchmark = pd.read_parquet(BENCHMARK_PATH, columns=['id', 'era', BENCHMARK])
    reference = pd.read_parquet(REFERENCE_PATH)
    frames = {**frames, REFERENCE_NAME: reference}
    baseline = frames['legacy_head256']
    # Validate all support before overwriting any derived results.
    for frame in frames.values():
        require_same_support(frame, baseline)
    for sub in ('results', 'plots'):
        (output / sub).mkdir(parents=True, exist_ok=True)
    all_scores, results = {}, {}
    for name, frame in frames.items():
        prediction_path = output / 'predictions' / f'{name}.parquet'
        if not prediction_path.exists():
            frame.to_parquet(prediction_path, index=False)
        metrics = evaluate_predictions(frame, benchmark)
        scores = per_era_scores(frame, benchmark)
        scores.to_csv(output / 'results' / f'{name}_per_era.csv')
        write_json(output / 'results' / f'{name}.json', metrics)
        all_scores[name], results[name] = scores, metrics
    paired = {}
    for candidate, control in CONTRASTS:
        c, b = all_scores[candidate], all_scores[control]
        key = candidate + '_minus_' + control
        paired[key] = {
            'bmc_delta': moving_block_bootstrap_delta(c.bmc, b.bmc, n_resamples=4000, seed=20261111),
            'bmc_bonferroni': moving_block_bootstrap_delta(c.bmc, b.bmc, n_resamples=4000,
                                                        seed=20261111, confidence=1 - .05 / len(CONTRASTS)),
            'fold_deltas': {str(f): float((g.bmc - b.loc[g.index, 'bmc']).mean())
                            for f, g in c.groupby('cv_fold')},
        }
    summary = {'status': 'CONSUMED_DEVELOPMENT_DIAGNOSTIC', 'scores': results, 'contrasts': paired,
               'fits': fit_records, 'selection_eligible': False, 'submission_performed': False,
               'official_nmmc': None, 'support_rows': len(baseline), 'support_eras': baseline.era.nunique(),
               'summarized_existing': summarized_existing}
    summary['support_eras'] = int(summary['support_eras'])
    write_json(output / 'summary.json', summary)
    plot_and_report(output, summary, all_scores)
    return summary


def plot_and_report(output, summary, scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for name, series in scores.items():
        for ax, metric in zip(axes, ['corr', 'bmc']):
            ax.plot(series.index.astype(int), series[metric].cumsum(), label=name, linewidth=1.2)
            ax.set_ylabel('Cumulative ' + metric.upper() + (' proxy' if metric == 'bmc' else ''))
            ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel('Era (consumed 2019–2023 development)')
    fig.tight_layout()
    fig.savefig(output / 'plots' / 'cumulative_corr_bmc.png', dpi=150)
    plt.close(fig)
    lines = ['# Sampling bridge diagnostic — 2026-11-11', '',
        '## Method', '',
        'Four preregistered configurations, frozen fold-local K=512 lists, 13-era embargo, identical validation support.',
        'Training is sampled from the existing 2,048-per-era development source, not the 1,024-per-date production panel.',
        'This diagnoses training procedures; none of these scores is the submitted artifact’s historical or live score.',
        'All 2019–2023 evidence was previously consumed. BMC is raw public-benchmark contribution, not NBMC or official NMMC.', '',
        '## Results', '',
        '| Config | CORR | BMC proxy | Recent 200 BMC | Benchmark Spearman | BMC drawdown |',
        '|---|---:|---:|---:|---:|---:|']
    for name, m in summary['scores'].items():
        lines.append(f"| {name} | {m['corr_mean']:.6f} | {m['bmc_mean']:.6f} | {m['bmc_last_200_eras']['mean']:.6f} | {m['spearman_with_benchmark_mean']:.6f} | {m['bmc']['max_drawdown']:.6f} |")
    lines += ['', '## Paired contrasts', '',
              '| Contrast | Delta BMC | 95% interval | Bonferroni 98.333% interval | Fold deltas |',
              '|---|---:|---|---|---|']
    for name, c in summary['contrasts'].items():
        lines.append(f"| {name} | {c['bmc_delta']['mean_delta']:+.6f} | {c['bmc_delta']['interval']} | {c['bmc_bonferroni']['interval']} | {c['fold_deltas']} |")
    lines += ['', '## Plot', '', '![Cumulative CORR and BMC proxy](plots/cumulative_corr_bmc.png)', '',
              '## Reproduction and limits', '',
              '`example-scripts/.venv/bin/python -m competition.sampling_bridge_diagnostic --output-dir NEW_DIRECTORY`', '',
              'Recover scores/reports without retraining: '
              '`example-scripts/.venv/bin/python -m competition.sampling_bridge_diagnostic --output-dir EXISTING_DIRECTORY --summarize-existing`', '',
              'See ../PREREGISTRATION.md for the frozen hypotheses, three contrasts and stopping rule.',
              'The correction is judged first on removal of order bias. Score gains require separate future verification.',
              'No hyperparameter search, seed search, production promotion, upload or stake was performed.', '']
    (output / 'experiment.md').write_text('\n'.join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--summarize-existing', action='store_true',
                        help='Rebuild reports from saved predictions and fit_progress without training')
    args = parser.parse_args(argv)
    if args.summarize_existing:
        summarize_existing(args.output_dir)
    else:
        run(args.output_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
