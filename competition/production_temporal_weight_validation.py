"""One frozen fold1 temporal-density mechanism test; never a promotion path.

Prepare only after both prioritized diagnostics fail. Reuse weekly1024 inputs,
fit once with fixed calendar-density weights, and retain fold0 unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from competition import production_recipe_validation as base

ROOT, p0 = base.ROOT, base.p0
DEFAULT_BASE = ROOT / 'local_research/production_recipe_validation_20261112'
DEFAULT_SLOPE = ROOT / 'local_research/p0_slope_validation_20261112'
DEFAULT_OUTPUT = ROOT / 'local_research/production_temporal_weight_20261112'
VERSION = 'production-temporal-weight-validation-v1'
WEIGHT_RULE = {'boundary': '2019-01-01', 'pre_weight': 209 / 835, 'recent_weight': 1.0,
               'normalization': 'sum_weights_equals_number_of_training_rows'}
LIMITATIONS = [
    'Consumed 2019-2023 diagnostics, not fresh prospective evidence.',
    'Primary test uses only affected fold1; reused fold0 is not independent confirmation.',
    'Fixed calendar-density weights test one mechanism; no half-life, seed or feature search.',
    'Weights alter gradients/Hessians and regularization interactions; they do not reconstruct sparse P0.',
    'Raw CORR/BMC are not neutralized NCORR/NBMC or official NMMC; these were not computed.',
    'No result can authorize selection, submission, staking or production promotion.',
]


def load(path):
    return json.loads(Path(path).read_text())


def temporal_weights(dates):
    dates = pd.to_datetime(pd.Series(dates), errors='raise')
    if dates.empty or dates.isna().any() or dates.dt.tz is not None:
        raise ValueError('expected nonempty timezone-naive training dates')
    weights = np.where(dates.lt(WEIGHT_RULE['boundary']), WEIGHT_RULE['pre_weight'], 1.0)
    return np.asarray(weights * (len(weights) / weights.sum()), dtype=np.float64)


def weight_hash(weights):
    return hashlib.sha256(np.asarray(weights, dtype='<f8').tobytes()).hexdigest()


def require_failed_diagnostics(production, slope):
    for summary, field in ((production, 'historically_supported_recipe_improvement'),
                           (slope, 'historically_supported_slope_improvement')):
        if (summary.get('status') != 'COMPLETED_CONSUMED_DIAGNOSTIC'
                or summary.get(field) is not False
                or any(summary.get(k) != v for k, v in base.FLAGS.items())):
            raise ValueError('both completed local-only priority diagnostics must fail before preparation')


def prepare(output, baseline, slope):
    if output.exists():
        raise FileExistsError(output)
    require_failed_diagnostics(load(baseline / 'summary.json'), load(slope / 'summary.json'))
    upstream = base.load_registration(baseline)
    if load(baseline / 'summary.json')['registration_sha256'] != upstream['registration_sha256']:
        raise ValueError('baseline summary registration differs')
    keys = base.read_keys(baseline, 1, 'train')
    counts = keys.groupby('date', sort=False).size()
    recent = pd.to_datetime(counts.index) >= pd.Timestamp(WEIGHT_RULE['boundary'])
    if len(keys) != 948224 or len(counts) != 926 or recent.sum() != 91 or not counts.eq(1024).all():
        raise ValueError('expected registered 835 old + 91 recent dates, 1024 rows/date')
    weights = temporal_weights(keys.date)
    files = [Path(__file__), baseline / 'PREREGISTRATION.json', baseline / 'summary.json',
             slope / 'summary.json', baseline / 'MATERIALIZATION.json', base.extra_path(baseline)]
    for fold in (0, 1):
        folder = baseline / f'fold{fold}'
        record, fitted = load(folder / 'result.json'), load(folder / 'fit.json')
        if (record['registration_sha256'] != upstream['registration_sha256']
                or fitted['registration_sha256'] != upstream['registration_sha256']
                or record['prediction_sha256'] != p0.sha256_file(folder / 'predictions.parquet')
                or fitted['model_sha256'] != p0.sha256_file(folder / 'model.txt')):
            raise ValueError('saved baseline fit or prediction provenance differs')
        files += [baseline / f'fold{fold}' / name for name in
                  ('predictions.parquet', 'result.json', 'fit.json', 'model.txt')]
    entry = upstream['folds'][1]
    registration = {'version': VERSION, 'created_utc': base.now(), **base.FLAGS,
        'baseline': str(baseline), 'slope': str(slope), 'runtime': p0.runtime(),
        'upstream_registration_sha256': upstream['registration_sha256'],
        'files_sha256': {str(p.resolve()): p0.sha256_file(p) for p in files},
        'fold': 1, 'features': entry['features'], 'feature_order_sha256': entry['feature_order_sha256'],
        'train_ids_sha256': entry['train_ids_sha256'], 'params': base.PARAMS,
        'weight_rule': WEIGHT_RULE, 'weights_sha256': weight_hash(weights),
        'weight_sum': float(weights.sum()), 'recent_effective_share': float(weights[pd.to_datetime(keys.date).ge('2019-01-01')].sum() / weights.sum()),
        'primary': 'fold1 weighted minus saved weekly unweighted raw BMC, exact validation keys',
        'bootstrap': base.BOOTSTRAP, 'subblocks': 'calendar years 2021, 2022, 2023 within fold1',
        'acceptance': 'mechanism support only: lower95>0, all primary year deltas>0, CORR delta>=0; never promotion',
        'max_fit_attempts': 1, 'no_retry_or_parameter_fallback': True, 'limitations': LIMITATIONS}
    registration['registration_sha256'] = p0.canonical_hash(registration)
    output.mkdir(parents=True)
    base.write_json(output / 'PREREGISTRATION.json', registration)
    return registration


def load_registration(output):
    reg = load(output / 'PREREGISTRATION.json')
    check = dict(reg)
    digest = check.pop('registration_sha256')
    if p0.canonical_hash(check) != digest or reg['version'] != VERSION:
        raise ValueError('registration changed')
    if (reg['runtime'] != p0.runtime() or reg['params'] != base.PARAMS or reg['weight_rule'] != WEIGHT_RULE
            or reg['bootstrap'] != base.BOOTSTRAP or any(reg.get(k) != v for k, v in base.FLAGS.items())):
        raise ValueError('runtime, parameters, weights, bootstrap or safety flags changed')
    upstream = base.load_registration(Path(reg['baseline']))
    if upstream['registration_sha256'] != reg['upstream_registration_sha256']:
        raise ValueError('upstream registration changed')
    for path, digest in reg['files_sha256'].items():
        if p0.sha256_file(path) != digest:
            raise ValueError(f'frozen input changed: {path}')
    return reg


def fit(output):
    import lightgbm as lgb
    reg = load_registration(output)
    folder = output / 'fold1'
    folder.mkdir(exist_ok=False)
    base.write_json(folder / 'fit_attempt.json', {'created_utc': base.now(), 'registration_sha256': reg['registration_sha256']})
    baseline, features = Path(reg['baseline']), reg['features']
    keys = base.read_keys(baseline, 1, 'train')
    weights = temporal_weights(keys.date)
    if weight_hash(weights) != reg['weights_sha256'] or p0.ordered_ids_hash(keys.id) != reg['train_ids_sha256']:
        raise ValueError('training rows or weights changed')
    before = base.memory_preflight(len(keys), len(features))
    matrix = base.support.load_feature_matrix(keys, features, extra_path=base.extra_path(baseline))
    if matrix.dtype != np.float32 or not matrix.flags.f_contiguous or np.isinf(matrix).any():
        raise ValueError('matrix dtype/order/nonfinite contract failed')
    frame = pd.DataFrame(matrix, columns=features, copy=False)
    if not np.shares_memory(frame.to_numpy(copy=False), matrix):
        raise ValueError('training DataFrame copied matrix')
    model = lgb.LGBMRegressor(**base.PARAMS)
    started = time.monotonic()
    model.fit(frame, keys[base.TARGET].to_numpy(dtype=np.float32, copy=True), sample_weight=weights)
    seconds = time.monotonic() - started
    if model.n_estimators_ != 300:
        raise ValueError('tree count changed')
    model.booster_.save_model(str(folder / 'model.txt'))
    golden = matrix[:64].copy()
    expected = model.predict(pd.DataFrame(golden, columns=features), num_threads=1)
    restored = lgb.Booster(model_file=str(folder / 'model.txt'))
    actual = restored.predict(golden, num_threads=1)
    if not np.allclose(actual, expected, atol=1e-12, rtol=1e-12):
        raise ValueError('native Golden mismatch')
    np.savez(folder / 'golden.npz', x=golden, prediction=expected, features=np.asarray(features))
    record = {'version': VERSION, **base.FLAGS, 'registration_sha256': reg['registration_sha256'],
              'fold': 1, 'train_rows': len(keys), 'actual_trees': model.n_estimators_, 'fit_seconds': seconds,
              'runtime': p0.runtime(), 'weights_sha256': weight_hash(weights), 'weight_sum': float(weights.sum()),
              'feature_order_sha256': reg['feature_order_sha256'], 'training_ids_sha256': reg['train_ids_sha256'],
              'resources_before': before, 'resources_after': p0.resources(),
              'model_sha256': p0.sha256_file(folder / 'model.txt'), 'golden_sha256': p0.sha256_file(folder / 'golden.npz'),
              'golden_max_abs_error': float(np.max(np.abs(actual - expected)))}
    base.write_json(folder / 'fit.json', record)
    return record


def verify_prediction_support(frame, expected, fold):
    p0.exact_support(frame, expected, ordered=True, include_fold=False)
    if (frame.numerai_ticker.isna().any() or expected.numerai_ticker.isna().any()
            or not np.array_equal(frame.numerai_ticker.astype(str), expected.numerai_ticker.astype(str))):
        raise ValueError('baseline ticker metadata differs')
    if not frame.cv_fold.eq(fold).all() or not np.isfinite(frame[['prediction', 'p0_replayed']]).all().all():
        raise ValueError('baseline fold or prediction invalid')


def verify_fit_record(record, reg):
    fields = ('registration_sha256', 'runtime', 'weights_sha256', 'feature_order_sha256')
    if (any(record.get(k) != reg[k] for k in fields) or record.get('fold') != 1
            or record.get('actual_trees') != 300 or record.get('train_rows') != 948224
            or record.get('training_ids_sha256') != reg['train_ids_sha256']
            or not np.isfinite(record.get('weight_sum', float('nan')))
            or abs(record.get('weight_sum', float('inf')) - reg['weight_sum']) > 1e-8
            or any(record.get(k) != v for k, v in base.FLAGS.items())):
        raise ValueError('weighted fit metadata differs from registration')


def summarize(output):
    import lightgbm as lgb
    reg = load_registration(output)
    fit_record = load(output / 'fold1/fit.json')
    verify_fit_record(fit_record, reg)
    if (fit_record['registration_sha256'] != reg['registration_sha256']
            or fit_record['model_sha256'] != p0.sha256_file(output / 'fold1/model.txt')
            or fit_record['golden_sha256'] != p0.sha256_file(output / 'fold1/golden.npz')):
        raise ValueError('weighted fit provenance changed')
    base.write_json(output / 'evaluation_attempt.json', {'created_utc': base.now(), 'registration_sha256': reg['registration_sha256']})
    baseline = Path(reg['baseline'])
    frames = []
    for fold in (0, 1):
        frame = pd.read_parquet(baseline / f'fold{fold}/predictions.parquet')
        keys = base.read_keys(baseline, fold, 'validation')
        verify_prediction_support(frame, keys, fold)
        frame['weighted'] = frame.prediction
        if fold == 1:
            model = lgb.Booster(model_file=str(output / 'fold1/model.txt'))
            if model.feature_name() != reg['features']:
                raise ValueError('weighted feature order changed')
            matrix = base.support.load_feature_matrix(keys, reg['features'], extra_path=base.extra_path(baseline))
            frame['weighted'] = model.predict(matrix, num_threads=1)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    if not np.isfinite(combined.weighted).all():
        raise ValueError('nonfinite weighted predictions')
    benchmark = pd.read_parquet(baseline / 'frozen/benchmark.parquet')
    combined['benchmark_prediction'] = benchmark.set_index('id').loc[combined.id, p0.BENCHMARK].to_numpy()
    names = ['weighted', 'prediction', 'p0_replayed', 'benchmark_prediction']
    scores = {name: base.per_era_scores(combined, benchmark, prediction_col=name) for name in names}
    primary = combined.loc[combined.cv_fold.eq(1)]
    metrics = {name: base.evaluate_predictions(primary, benchmark, prediction_col=name) for name in names}
    delta = scores['weighted'].bmc - scores['prediction'].bmc
    affected = delta.loc[scores['weighted'].cv_fold.eq(1)]
    dates = combined.groupby('era').date.first().reindex(affected.index)
    years = {str(y): float(d.mean()) for y, d in affected.groupby(pd.to_datetime(dates).dt.year)}
    paired = base.moving_block_bootstrap_delta(affected, **base.BOOTSTRAP)
    supported = paired['interval'][0] > 0 and all(v > 0 for v in years.values()) and metrics['weighted']['corr_mean'] >= metrics['prediction']['corr_mean']
    result = {'version': VERSION, 'status': 'COMPLETED_CONSUMED_MECHANISM_DIAGNOSTIC', **base.FLAGS,
              'registration_sha256': reg['registration_sha256'], 'primary_fold1_metrics': metrics,
              'primary_paired_bmc_delta': paired, 'primary_year_bmc_delta': years,
              'mechanism_supported_on_consumed_fold1': supported,
              'secondary_fold1_vs_p0': base.moving_block_bootstrap_delta((scores['weighted'].bmc - scores['p0_replayed'].bmc).loc[affected.index], **base.BOOTSTRAP),
              'secondary_combined_metrics': {name: base.evaluate_predictions(combined, benchmark, prediction_col=name) for name in names},
              'secondary_combined_delta': base.moving_block_bootstrap_delta(delta, **base.BOOTSTRAP),
              'fold0_reused_unchanged': bool((delta.loc[scores['weighted'].cv_fold.eq(0)] == 0).all()),
              'fit': fit_record, 'limitations': LIMITATIONS, 'decision': 'MECHANISM_SUPPORTED_NO_PROMOTION' if supported else 'MECHANISM_UNCONFIRMED_NO_PROMOTION'}
    combined.to_parquet(output / 'predictions.parquet', index=False)
    result['predictions_sha256'] = p0.sha256_file(output / 'predictions.parquet')
    for name, table in scores.items():
        table.to_csv(output / f'{name}_per_era.csv')
    base.write_json(output / 'summary.json', result)
    rows = '\n'.join(f"| {name} | {m['corr_mean']:.9f} | {m['bmc_mean']:.9f} | {m['bmc_last_200_eras']['mean']:.9f} |" for name, m in metrics.items())
    (output / 'experiment.md').write_text(f"# 固定时间密度权重机制验证\n\n{result['decision']}。仅 fold1 一次拟合；fold0 复用不构成独立确认。\n\n旧期原始权重 209/835，2019 年起权重 1，总权重归一到训练行数。保持已冻结股票、日期、特征顺序、300 棵树和运行环境。\n\n| Fold1 模型 | CORR | 原始 BMC | 最近 200 eras BMC |\n|---|---:|---:|---:|\n{rows}\n\n主对照 weighted 减 weekly：{paired}。年份差值：{years}。\n\n训练 {fit_record['fit_seconds']:.1f} 秒；Golden 最大误差 {fit_record['golden_max_abs_error']}。\n\n" + '\n'.join('- ' + x for x in LIMITATIONS) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run', '_fit', 'summarize'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--baseline', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--slope', type=Path, default=DEFAULT_SLOPE)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == 'prepare':
        result = prepare(output, args.baseline.resolve(), args.slope.resolve())
    elif args.command == 'run':
        load_registration(output)
        with (output / 'fit.log').open('x') as stream:
            subprocess.run([sys.executable, '-m', 'competition.production_temporal_weight_validation', '_fit', '--output', str(output)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=3600)
        result = summarize(output)
    else:
        result = {'_fit': fit, 'summarize': summarize}[args.command](output)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
