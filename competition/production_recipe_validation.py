"""Validate the actual weekly 1,024/date recipe on consumed Jupiter history.

Two single-fit folds; replay saved P0 boosters on precisely the same new
validation keys. No upload, selection, production promotion or staking path.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from competition import full_support_recipe_diagnostic as p0
from competition import production_recipe_support as support
from competition.refit_old_k512_shadow import memory_preflight
from competition.scoring import evaluate_predictions, per_era_scores, moving_block_bootstrap_delta

ROOT = Path(__file__).resolve().parents[1]
P0_DIR = ROOT / 'local_research/full_support_recipe_20261112'
PANEL = ROOT / 'storage/experiments/old_k512_refit_shadow_20261112/training_panel_attempt2.parquet'
SAMPLE = ROOT / 'storage/datasets/v6.0/prepared/production_fit_sample.parquet'
BENCHMARK = ROOT / 'storage/datasets/v6.0/prepared/benchmark_models.parquet'
VERSION = 'production-recipe-validation-v2'
TARGET = p0.TARGET
PARAMS = dict(p0.PARAMS)
FLAGS = dict(p0.FLAGS)
BOOTSTRAP = {'block_length': 13, 'n_resamples': 4000, 'seed': 20261112, 'confidence': .95}
LIMITATIONS = [
    'All 2019-2023 development labels and historical feature decisions are consumed; no fresh-test claim.',
    'Raw BMC is contribution to the public benchmark, not neutralized NBMC or official NMMC.',
    'Both models are scored on the same 1024/date validation support; original 2048/date P0 scores are not transferred.',
    'Weekly training changes date density, per-date membership, row count/order and resulting binning; not an isolated causal sample-size effect.',
    'Frozen P0 fold-local feature lists were selected only using earlier training labels; selection is not re-run on the new weekly support.',
    'Fold0 expands training through era822 (valid836 minus 14); its original sparse P0 feature selection ends at821.',
    'Thirteen weekly eras implement the existing overlap embargo; exact historical publication timestamps are unavailable, so this is not a full prequential availability reconstruction.',
    'No labels from 2024 onward are selected, fit or scored; the already materialized mature panel is only filtered to registered historical keys.',
    'Bootstrap is descriptive on consumed dependent eras and does not correct earlier model-selection multiplicity or prove future competition skill.',
]


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def source_paths():
    return [Path(__file__), ROOT / 'competition/production_recipe_support.py',
            ROOT / 'competition/scoring.py', ROOT / 'competition/full_support_recipe_diagnostic.py',
            ROOT / 'competition/refit_old_k512_shadow.py', PANEL, SAMPLE, BENCHMARK,
            *[P0_DIR / 'frozen' / f'p0_fold{i}_manifest.json' for i in (0, 1)],
            *[P0_DIR / 'models' / f'original_full_reproduced_fold{i}.txt' for i in (0, 1)]]


def read_keys(output, fold, split):
    keys = pd.read_parquet(output / 'frozen' / f'fold{fold}_{split}_keys.parquet')
    if keys.id.duplicated().any() or keys[['id', 'date', 'era', TARGET]].isna().any().any():
        raise ValueError('invalid frozen production keys')
    return keys


def extract_benchmark(keys, path=BENCHMARK):
    ids = set(keys.id)
    chunks = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65536, use_threads=False):
        frame = batch.to_pandas()
        frame = frame.loc[frame.id.isin(ids)]
        if not frame.empty:
            chunks.append(frame)
    if not chunks:
        raise ValueError('no benchmark matches')
    result = pd.concat(chunks, ignore_index=True)
    if result.id.duplicated().any() or len(result) != len(keys):
        raise ValueError('benchmark must cover every production validation key exactly once')
    result = result.set_index('id').loc[keys.id].reset_index()
    for name in ('date', 'era', 'numerai_ticker'):
        if not np.array_equal(result[name].astype(str), keys[name].astype(str)):
            raise ValueError(f'benchmark metadata differs: {name}')
    if not np.isfinite(result[p0.BENCHMARK].to_numpy()).all():
        raise ValueError('nonfinite benchmark')
    return result


def prepare(output):
    if output.exists():
        raise FileExistsError(output)
    registration = p0.load_registration(P0_DIR)
    p0.require_p0_pass(P0_DIR, registration)
    if p0.runtime() != registration['runtime']:
        raise ValueError('runtime differs from exactly reproduced P0')
    folds = [support.prepare_fold_support(i) for i in (0, 1)]
    validation = pd.concat([f['validation_keys'] for f in folds], ignore_index=True)
    if validation.id.duplicated().any() or validation.date.nunique() != 261:
        raise ValueError('expected disjoint 261 weekly validation eras')
    benchmark = extract_benchmark(validation)
    output.mkdir(parents=True)
    (output / 'frozen').mkdir()
    frozen = {}
    fold_contracts = []
    for fold, item in enumerate(folds):
        for split, key in (('train', 'train_keys'), ('validation', 'validation_keys')):
            path = output / 'frozen' / f'fold{fold}_{split}_keys.parquet'
            item[key].to_parquet(path, index=False)
            frozen[str(path.resolve())] = p0.sha256_file(path)
        fold_contracts.append({'fold': fold, 'features': item['features'], 'contract': item['contract'],
                              'train_rows': len(item['train_keys']), 'valid_rows': len(item['validation_keys']),
                              'train_ids_sha256': p0.ordered_ids_hash(item['train_keys'].id),
                              'valid_ids_sha256': p0.ordered_ids_hash(item['validation_keys'].id),
                              'feature_order_sha256': p0.ordered_ids_hash(item['features'])})
    bench_path = output / 'frozen/benchmark.parquet'
    benchmark.to_parquet(bench_path, index=False)
    frozen[str(bench_path.resolve())] = p0.sha256_file(bench_path)
    payload = {'version': VERSION, 'status': 'PREREGISTERED', 'created_utc': now(), **FLAGS,
               'runtime': p0.runtime(), 'params': PARAMS, 'bootstrap': BOOTSTRAP,
               'sources_sha256': {str(p.resolve()): p0.sha256_file(p) for p in source_paths()},
               'frozen_sha256': frozen, 'folds': fold_contracts, 'limitations': LIMITATIONS,
               'primary_contrast': 'weekly1024 minus replayed sparse P0: paired raw BMC on identical production1024 validation keys',
               'acceptance': 'descriptive support only if lower95 bootstrap >0 and both fold and all year BMC deltas >0; never production promotion',
               'max_fit_attempts': 2, 'no_retry_or_parameter_fallback': True,
               'target': TARGET, 'benchmark_column': p0.BENCHMARK}
    payload['registration_sha256'] = p0.canonical_hash(payload)
    write_json(output / 'PREREGISTRATION.json', payload)
    return payload


def load_registration(output):
    reg = json.loads((output / 'PREREGISTRATION.json').read_text())
    value = dict(reg)
    digest = value.pop('registration_sha256')
    if p0.canonical_hash(value) != digest or reg['version'] != VERSION:
        raise ValueError('registration changed')
    if any(reg.get(k) != v for k, v in FLAGS.items()) or reg['params'] != PARAMS or reg['runtime'] != p0.runtime():
        raise ValueError('flags, runtime or parameters changed')
    for path, digest in {**reg['sources_sha256'], **reg['frozen_sha256']}.items():
        if p0.sha256_file(path) != digest:
            raise ValueError(f'frozen input changed: {path}')
    return reg


def materialize(output):
    reg = load_registration(output)
    result = support.materialize_missing_feature_panel(output / 'frozen/missing_features.parquet')
    write_json(output / 'MATERIALIZATION.json', {'registration_sha256': reg['registration_sha256'], 'result': result})
    return result


def extra_path(output):
    path = output / 'frozen/missing_features.parquet'
    record = json.loads((output / 'MATERIALIZATION.json').read_text())['result']
    if p0.sha256_file(path) != record['output_sha256']:
        raise ValueError('extra feature panel changed')
    return path


def fit_fold(output, fold):
    import lightgbm as lgb
    reg = load_registration(output)
    entry = reg['folds'][fold]
    folder = output / f'fold{fold}'
    folder.mkdir(exist_ok=False)
    write_json(folder / 'fit_attempt.json', {'created_utc': now(), 'registration_sha256': reg['registration_sha256'], 'fold': fold})
    keys = read_keys(output, fold, 'train')
    features = entry['features']
    before = memory_preflight(len(keys), len(features))
    matrix = support.load_feature_matrix(keys, features, extra_path=extra_path(output))
    if not matrix.flags.f_contiguous or matrix.dtype != np.float32 or np.isinf(matrix).any():
        raise ValueError('training matrix dtype/order/nonfinite contract failed')
    labels = keys[TARGET].to_numpy(dtype=np.float32, copy=True)
    frame = pd.DataFrame(matrix, columns=features, copy=False)
    if not np.shares_memory(matrix, frame.to_numpy(copy=False)):
        raise ValueError('training DataFrame copied matrix')
    model = lgb.LGBMRegressor(**PARAMS)
    started = time.monotonic()
    print(json.dumps({'event': 'fit_start', 'fold': fold, 'rows': len(matrix), 'features': len(features)}), flush=True)
    model.fit(frame, labels)
    seconds = time.monotonic() - started
    if model.n_estimators_ != 300:
        raise ValueError('tree count changed')
    model.booster_.save_model(str(folder / 'model.txt'))
    golden = matrix[:64].copy()
    pred = model.predict(pd.DataFrame(golden, columns=features), num_threads=1)
    np.savez(folder / 'golden.npz', x=golden, prediction=pred, features=np.asarray(features))
    restored = lgb.Booster(model_file=str(folder / 'model.txt'))
    actual = restored.predict(golden, num_threads=1)
    if not np.allclose(actual, pred, atol=1e-12, rtol=1e-12):
        raise ValueError('native Golden mismatch')
    result = {'version': VERSION, **FLAGS, 'fold': fold, 'registration_sha256': reg['registration_sha256'],
              'train_rows': len(keys), 'train_dates': int(keys.date.nunique()), 'params': PARAMS,
              'actual_trees': model.n_estimators_, 'fit_seconds': seconds, 'runtime': p0.runtime(),
              'resources_before': before, 'resources_after': p0.resources(),
              'feature_order_sha256': entry['feature_order_sha256'], 'training_ids_sha256': p0.ordered_ids_hash(keys.id),
              'model_sha256': p0.sha256_file(folder / 'model.txt'), 'golden_sha256': p0.sha256_file(folder / 'golden.npz'),
              'golden_max_abs_error': float(np.max(np.abs(actual - pred)))}
    write_json(folder / 'fit.json', result)
    return result


def predict_fold(output, fold):
    import lightgbm as lgb
    reg = load_registration(output)
    entry = reg['folds'][fold]
    folder = output / f'fold{fold}'
    fit = json.loads((folder / 'fit.json').read_text())
    if fit['registration_sha256'] != reg['registration_sha256'] or fit['model_sha256'] != p0.sha256_file(folder / 'model.txt'):
        raise ValueError('fit provenance changed')
    write_json(folder / 'predict_attempt.json', {'created_utc': now(), 'registration_sha256': reg['registration_sha256']})
    keys = read_keys(output, fold, 'validation')
    matrix = support.load_feature_matrix(keys, entry['features'], extra_path=extra_path(output))
    result = keys.copy()
    result['cv_fold'] = fold
    model_paths = {'prediction': folder / 'model.txt', 'p0_replayed': P0_DIR / 'models' / f'original_full_reproduced_fold{fold}.txt'}
    for name, path in model_paths.items():
        model = lgb.Booster(model_file=str(path))
        if model.feature_name() != entry['features']:
            raise ValueError('booster feature order mismatch')
        values = model.predict(matrix, num_threads=1)
        if not np.isfinite(values).all():
            raise ValueError('nonfinite raw predictions')
        result[name] = np.asarray(values, dtype=np.float64)
    result.to_parquet(folder / 'predictions.parquet', index=False)
    benchmark = pd.read_parquet(output / 'frozen/benchmark.parquet')
    metrics = {}
    for name in model_paths:
        metrics[name] = evaluate_predictions(result, benchmark, prediction_col=name)
        per_era_scores(result, benchmark, prediction_col=name).to_csv(folder / f'{name}_per_era.csv')
    payload = {'version': VERSION, **FLAGS, 'fold': fold, 'registration_sha256': reg['registration_sha256'],
               'prediction_sha256': p0.sha256_file(folder / 'predictions.parquet'), 'rows': len(result),
               'era_count': int(result.era.nunique()), 'metrics': metrics, 'runtime': p0.runtime()}
    write_json(folder / 'result.json', payload)
    return payload


def run_fold(output, fold):
    load_registration(output)
    for command in ('_fit', '_predict'):
        log = output / f'fold{fold}_{command}.log'
        with log.open('x') as stream:
            subprocess.run([sys.executable, '-m', 'competition.production_recipe_validation', command,
                            '--output', str(output), '--fold', str(fold)], cwd=ROOT,
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=3600)
    return json.loads((output / f'fold{fold}/result.json').read_text())


def summarize(output):
    reg = load_registration(output)
    frames = []
    fits = []
    for fold in (0, 1):
        path = output / f'fold{fold}/predictions.parquet'
        record = json.loads((output / f'fold{fold}/result.json').read_text())
        if record['registration_sha256'] != reg['registration_sha256'] or p0.sha256_file(path) != record['prediction_sha256']:
            raise ValueError('prediction provenance changed')
        frame = pd.read_parquet(path)
        expected = read_keys(output, fold, 'validation')
        p0.exact_support(frame, expected, ordered=True, include_fold=False)
        frames.append(frame)
        fits.append(json.loads((output / f'fold{fold}/fit.json').read_text()))
    combined = pd.concat(frames, ignore_index=True)
    benchmark = pd.read_parquet(output / 'frozen/benchmark.parquet')
    aligned = benchmark.set_index('id').loc[combined.id]
    combined['benchmark_prediction'] = aligned[p0.BENCHMARK].to_numpy()
    names = ['prediction', 'p0_replayed', 'benchmark_prediction']
    scores = {name: per_era_scores(combined, benchmark, prediction_col=name) for name in names}
    metrics = {name: evaluate_predictions(combined, benchmark, prediction_col=name) for name in names}
    delta = scores['prediction']['bmc'] - scores['p0_replayed']['bmc']
    paired = moving_block_bootstrap_delta(delta, **BOOTSTRAP)
    dates = combined.groupby('era').date.first().reindex(delta.index)
    years = {str(year): float(part.mean()) for year, part in delta.groupby(dates.astype(str).str[:4])}
    folds = {str(fold): float(part.mean()) for fold, part in delta.groupby(scores['prediction'].cv_fold)}
    supported = paired['interval'][0] > 0 and all(v > 0 for v in years.values()) and all(v > 0 for v in folds.values())
    result = {'version': VERSION, 'status': 'COMPLETED_CONSUMED_DIAGNOSTIC', **FLAGS,
              'created_utc': now(), 'registration_sha256': reg['registration_sha256'], 'metrics': metrics,
              'paired_bmc_delta': paired, 'year_bmc_delta': years, 'fold_bmc_delta': folds,
              'absolute_bmc_bootstrap': {name: moving_block_bootstrap_delta(scores[name]['bmc'], **BOOTSTRAP) for name in names[:2]},
              'prediction_spearman': float(combined.prediction.corr(combined.p0_replayed, method='spearman')),
              'historically_supported_recipe_improvement': supported, 'fits': fits, 'limitations': LIMITATIONS,
              'decision': 'HISTORICALLY_SUPPORTED_NOT_PROMOTION' if supported else 'NO_ROBUST_RECIPE_IMPROVEMENT',
              'next_step': 'bounded P0 + 52-week stock slope comparison remains a separate hypothesis; no automatic promotion'}
    write_json(output / 'summary.json', result)
    combined.to_parquet(output / 'combined_predictions.parquet', index=False)
    for name, table in scores.items():
        table.to_csv(output / f'{name}_per_era.csv')
    pd.DataFrame({'date': dates, 'bmc_delta': delta}).to_csv(output / 'paired_per_era.csv')
    report(output, result, scores)
    return result


def report(output, result, scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots = output / 'plots'
    plots.mkdir()
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for name, table in scores.items():
        for axis, metric in zip(axes, ('corr', 'bmc')):
            axis.plot(table.index, table[metric].cumsum(), label=name)
            axis.set_ylabel(f'Cumulative {metric.upper()}')
            axis.grid(alpha=.25)
    axes[0].legend()
    axes[1].set_xlabel('Era (consumed 2019–2023)')
    fig.tight_layout()
    fig.savefig(plots / 'cumulative_corr_bmc.png', dpi=160)
    plt.close(fig)
    lines = ['# Actual production recipe validation — 2026-11-12', '',
             '## Abstract', '', f"Decision: **{result['decision']}**. No production promotion or submission.", '',
             '## Hypothesis and method', '',
             'Test whether weekly 1,024/date training preserves or improves the original sparse P0 recipe. Two chronological folds, same frozen fold-local K512 and original 300-tree parameters. Replay saved P0 boosters on the exact new validation keys. All labels are consumed development evidence.', '',
             '## Results', '', '| Model | CORR | Raw BMC | Recent200 BMC | Benchmark Spearman | BMC drawdown |', '|---|---:|---:|---:|---:|---:|']
    for name, m in result['metrics'].items():
        lines.append(f"| {name} | {m['corr_mean']:.9f} | {m['bmc_mean']:.9f} | {m['bmc_last_200_eras']['mean']:.9f} | {m['spearman_with_benchmark_mean']:.6f} | {m['bmc']['max_drawdown']:.6f} |")
    interval = result['paired_bmc_delta']
    lines += ['', f"Paired BMC change: {interval['mean_delta']:+.9f}; 95% 13-era moving-block interval: {interval['interval']}. 4,000 resamples, seed 20261112.",
              '', 'Fold deltas: ' + json.dumps(result['fold_bmc_delta']), '', 'Year deltas: ' + json.dumps(result['year_bmc_delta']), '',
              '![Cumulative CORR/BMC](plots/cumulative_corr_bmc.png)', '',
              'Plot generated from canonical per-era scoring by `competition.production_recipe_validation.report`; benchmark is Jupiter60 on the exact current support, not the legacy Ender20 plot default.', '',
              '## Executed artifacts', '']
    for fold in (0, 1):
        fit = result['fits'][fold]
        lines.append(f"- Fold {fold}: {fit['train_rows']:,} training rows, {fit['train_dates']} dates; one fit, {fit['fit_seconds']:.1f}s. [Fit](fold{fold}/fit.json), [scores](fold{fold}/result.json), [predictions](fold{fold}/predictions.parquet).")
    lines += ['', '## Decisions and stopping rationale', '',
              'The pre-registered two-fold diagnostic is complete. No parameter, feature-subset or seed search. Historical score superiority alone cannot authorize promotion; this test uses previously examined labels. The next independent research hypothesis is the frozen P0 plus 52-week individual-feature slope.', '',
              '## Limitations', '', *['- ' + item for item in LIMITATIONS], '',
              '## Reproduction', '', '```bash',
              'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
              'example-scripts/.venv/bin/python -m competition.production_recipe_validation prepare --output <new-directory>',
              'example-scripts/.venv/bin/python -m competition.production_recipe_validation materialize --output <same-directory>',
              'example-scripts/.venv/bin/python -m competition.production_recipe_validation run-fold --output <same-directory> --fold 0',
              'example-scripts/.venv/bin/python -m competition.production_recipe_validation run-fold --output <same-directory> --fold 1',
              'example-scripts/.venv/bin/python -m competition.production_recipe_validation summarize --output <same-directory>',
              '```', '', 'Commands refuse overwrite. One fitting attempt per registered fold.', '']
    (output / 'experiment.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'materialize', 'run-fold', '_fit', '_predict', 'summarize'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=[0, 1])
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command in ('run-fold', '_fit', '_predict'):
        if args.fold is None:
            parser.error('--fold is required')
        fn = {'run-fold': run_fold, '_fit': fit_fold, '_predict': predict_fold}[args.command]
        result = fn(output, args.fold)
    else:
        result = {'prepare': prepare, 'materialize': materialize, 'summarize': summarize}[args.command](output)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
