"""Compare raw Jupiter labels with public-benchmark residual labels on matched OOF support."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numerai_tools.scoring import gaussian, tie_kept_rank

from competition import full_support_recipe_diagnostic as p0
from competition.fold_local_residual_ic_selection import chronological_folds, validate_selection_manifest
from competition.matched_neutralized_diagnostic import score_group
from competition.neutralized_diagnostic import NEUTRALIZER_COLUMNS
from competition.scoring import max_drawdown, moving_block_bootstrap_delta, per_era_scores

PANEL, BENCHMARK_PATH, TARGET, BENCHMARK = p0.DATA_PATH, p0.BENCHMARK_PATH, p0.TARGET, p0.BENCHMARK
CACHE = p0.ROOT / 'local_research/matched_neutralized_diagnostic_20261112/frozen/slope_neutralizers.parquet'
REFERENCE = p0.DEFAULT_OUTPUT / 'predictions/original_full_reproduced.parquet'
REPRODUCTION = p0.DEFAULT_OUTPUT / 'P0_REPRODUCTION.json'
ARMS = ('matched_raw', 'matched_residual')
COMPARATORS = ('matched_raw', 'full_history_k512')
METRICS = ('corr', 'bmc', 'neutral_corr', 'neutral_bmc_proxy')
JOIN_COLUMNS = p0.KEY_COLUMNS
PARAMS = p0.PARAMS
BOOTSTRAP = {'block_length': 13, 'n_resamples': 4000, 'seed': 20261118, 'confidence': 0.95}
LABEL_RULE = 'For each fit era: raw Jupiter minus its OLS projection on the centered Gaussian tie-rank of the public benchmark, preserving the raw era mean.'
PRIMARY = 'neutral_bmc_proxy'


def align_benchmark(keys: pd.DataFrame, source: pd.DataFrame) -> pd.Series:
    if source[['id', 'era']].isna().any().any() or source.id.duplicated().any():
        raise ValueError('invalid or duplicate benchmark keys')
    if not np.isfinite(source[BENCHMARK]).all():
        raise ValueError('nonfinite source benchmark')
    aligned = keys[['id', 'era']].merge(source, on=['id', 'era'], how='left', validate='one_to_one', sort=False)
    if not np.array_equal(aligned.id, keys.id):
        raise ValueError('benchmark join changed key order')
    return aligned[BENCHMARK].set_axis(keys.index)


def matched_eras(train: pd.DataFrame, benchmark: pd.Series) -> list[int]:
    counts = benchmark.notna().groupby(train.era).agg(['size', 'sum'])
    complete = counts['size'].eq(counts['sum'])
    if not (complete | counts['sum'].eq(0)).all() or not complete.any():
        raise ValueError('expected whole eras of benchmark coverage on the frozen training support')
    return counts.index[complete].astype(int).tolist()


def residual_labels(train: pd.DataFrame, benchmark: pd.Series) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute labels from the supplied fit rows, in physical row order."""
    if not train.index.is_unique or not train.index.equals(benchmark.index):
        raise ValueError('training and benchmark index must match')
    raw = train[TARGET].to_numpy(dtype=np.float64)
    if not train[TARGET].between(0, 1).all() or not np.isfinite(benchmark).all():
        raise ValueError('residual labels require finalized targets and full benchmark coverage')
    adjusted = raw.copy()
    diagnostics = []
    for era, positions in train.groupby('era', sort=True).indices.items():
        target = raw[positions]
        values = benchmark.iloc[positions]
        direction = gaussian(tie_kept_rank(values.to_frame())).to_numpy(copy=True)[:, 0]
        direction -= direction.mean()
        magnitude = float(direction @ direction)
        if magnitude <= 0 or not np.isfinite(magnitude):
            raise ValueError(f'undefined benchmark projection in era {era}')
        beta = float(direction @ (target - target.mean()) / magnitude)
        adjusted[positions] = target - beta * direction
        diagnostics.append({'era': int(era), 'rows': len(positions), 'beta': beta,
                            'raw_std': float(target.std()), 'residual_std': float(adjusted[positions].std())})
    return adjusted.astype(np.float32), pd.DataFrame(diagnostics)


def read_benchmark() -> pd.DataFrame:
    return pd.read_parquet(BENCHMARK_PATH, columns=['id', 'era', BENCHMARK])


def prepare(output: Path) -> dict:
    keys = pd.read_parquet(PANEL, columns=JOIN_COLUMNS)
    if (keys.isna().any().any() or keys.id.duplicated().any() or not keys[TARGET].between(0, 1).all()
            or not keys.groupby('era').size().eq(2048).all()
            or keys.groupby('era').date.nunique().ne(1).any() or keys.groupby('date').era.nunique().ne(1).any()):
        raise ValueError('unexpected source support')
    source = read_benchmark()
    benchmark = align_benchmark(keys, source)
    replay = json.loads(REPRODUCTION.read_text())
    if replay.get('passed') is not True or replay.get('max_abs_error') != 0:
        raise ValueError('expected exact historical reference reproduction')
    reference = pd.read_parquet(REFERENCE)
    files = [PANEL, BENCHMARK_PATH, p0.FEATURES_JSON, REFERENCE, REPRODUCTION, CACHE, Path(__file__),
             Path(p0.__file__), p0.ROOT / 'competition/scoring.py', p0.ROOT / 'competition/neutralized_scoring.py',
             p0.ROOT / 'competition/matched_neutralized_diagnostic.py', p0.ROOT / 'competition/fold_local_residual_ic_selection.py']
    hashes = {str(path): p0.sha256_file(path) for path in files}
    if hashes[str(REFERENCE)] != replay['prediction_sha256']:
        raise ValueError('reference prediction hash mismatch')
    allowed = set(json.loads(p0.FEATURES_JSON.read_text())['feature_sets']['all']) - {'feature_country'}
    folds = chronological_folds(keys.era.unique())
    for fold in folds:
        number = fold['fold']
        manifest_path = p0.DEFAULT_OUTPUT / 'frozen' / f'p0_fold{number}_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        features = validate_selection_manifest(manifest, allowed_features=allowed,
            data_sha256=hashes[str(PANEL)], benchmark_sha256=hashes[str(BENCHMARK_PATH)])
        if (len(features) != 512 or manifest['train_eras'] != fold['train_eras']
                or manifest['validation_eras'] != fold['validation_eras']
                or manifest['inputs']['features_json_sha256'] != hashes[str(p0.FEATURES_JSON)]):
            raise ValueError('feature or fold manifest mismatch')
        hashes[str(manifest_path)] = p0.sha256_file(manifest_path)
        train = keys.loc[keys.era.isin(fold['train_eras'])]
        eras = matched_eras(train, benchmark.loc[train.index])
        matched = train.loc[train.era.isin(eras)]
        valid = keys.loc[keys.era.isin(fold['validation_eras'])].assign(cv_fold=number)
        p0.exact_support(reference.loc[reference.cv_fold.eq(number)], valid, ordered=True)
        if benchmark.loc[valid.index].isna().any() or not set(matched.id).isdisjoint(valid.id):
            raise ValueError('missing validation benchmark or leakage across fold')
        fold.update({'matched_eras': eras, 'matched_rows': len(matched), 'full_rows': len(train),
                     'matched_dates': [matched.date.min(), matched.date.max()],
                     'validation_dates': [valid.date.min(), valid.date.max()], 'validation_rows': len(valid),
                     'training_ids_sha256': p0.ordered_ids_hash(matched.id.tolist()),
                     'valid_ids_sha256': p0.ordered_ids_hash(valid.id.tolist()),
                     'feature_manifest_sha256': manifest['manifest_sha256'], 'features': features})
    rules = {'paired_neutral_bmc_proxy_lower_95_above_zero_against_both': True,
             'positive_neutral_bmc_proxy_delta_in_both_folds_and_recent_200_against_both': True,
             'positive_neutral_corr_mean_in_both_folds': True}
    reg = {'issued_utc': p0.now(), 'target': TARGET, 'primary_metric': PRIMARY, 'params': PARAMS,
           'arms': ARMS, 'comparators': COMPARATORS, 'residual_label_rule': LABEL_RULE,
           'runtime': p0.runtime(), 'bootstrap': BOOTSTRAP, 'folds': folds, 'inputs_sha256': hashes,
           'shadow_research_gates': rules, 'period': 'consumed development 2019–2023', **p0.FLAGS}
    reg['registration_sha256'] = p0.canonical_hash(reg)
    output.mkdir(parents=True, exist_ok=False)
    p0.write_json(output / 'PREREGISTRATION.json', reg, exclusive=True)
    print(json.dumps({'registration': reg['registration_sha256'], 'folds': [
        {name: fold[name] for name in ('fold', 'matched_rows', 'full_rows', 'validation_rows')} for fold in folds]}), flush=True)
    return reg


def load_registration(output: Path) -> dict:
    reg = json.loads((output / 'PREREGISTRATION.json').read_text())
    unsigned = {key: value for key, value in reg.items() if key != 'registration_sha256'}
    if (p0.canonical_hash(unsigned) != reg['registration_sha256'] or reg['params'] != PARAMS
            or reg['runtime'] != p0.runtime() or reg['residual_label_rule'] != LABEL_RULE):
        raise ValueError('registered configuration or runtime differs')
    for path, digest in reg['inputs_sha256'].items():
        if p0.sha256_file(path) != digest:
            raise ValueError(f'registered input differs: {path}')
    return reg


def fit_fold(output: Path, number: int) -> None:
    reg = load_registration(output)
    fold = reg['folds'][number]
    finish = output / f'fold{number}'
    if finish.exists():
        raise FileExistsError(finish)
    work = output / f'fold{number}.working'
    work.mkdir()
    features = fold['features']
    train = pd.concat(p0.feature_batches(PANEL, fold['matched_eras'], features), ignore_index=True)
    if (len(train) != fold['matched_rows'] or p0.ordered_ids_hash(train.id.tolist()) != fold['training_ids_sha256']
            or int(train.era.max()) + fold['embargo_eras'] >= min(fold['validation_eras'])):
        raise ValueError('registered ordered training support or embargo differs')
    residual, label_diagnostics = residual_labels(train, align_benchmark(train, read_benchmark()))
    label_diagnostics.to_csv(work / 'label_projection.csv', index=False)
    raw = train[TARGET].to_numpy(dtype=np.float32, copy=True)
    matrix = p0.float32_matrix(train, features)
    del train
    gc.collect()
    training = pd.DataFrame(matrix, columns=features, copy=False)
    boosters, records = {}, {}
    for name, labels in zip(ARMS, (raw, residual), strict=True):
        started = time.monotonic()
        print(json.dumps({'event': 'fit_start', 'fold': number, 'arm': name, 'rows': len(training)}), flush=True)
        model = lgb.LGBMRegressor(**PARAMS).fit(training, labels)
        path = work / f'{name}.txt'
        model.booster_.save_model(str(path))
        if model.booster_.num_trees() != PARAMS['n_estimators'] or model.booster_.feature_name() != features:
            raise ValueError('booster capacity or feature order differs')
        boosters[name] = model.booster_
        records[name] = {'fit_seconds': time.monotonic() - started, 'model_sha256': p0.sha256_file(path),
                         'label_min': float(labels.min()), 'label_max': float(labels.max()), 'trees': model.booster_.num_trees(),
                         'label_sha256': hashlib.sha256(labels.tobytes()).hexdigest()}
        print(json.dumps({'event': 'fit_done', 'fold': number, 'arm': name, **records[name]}), flush=True)
    del training, matrix, model
    gc.collect()
    parts = []
    for batch in p0.feature_batches(PANEL, fold['validation_eras'], features):
        valid = batch[JOIN_COLUMNS].copy().assign(cv_fold=number)
        for name, booster in boosters.items():
            valid[name] = booster.predict(batch[features], num_threads=1, validate_features=True)
        parts.append(valid)
    pred = pd.concat(parts, ignore_index=True)
    if (len(pred) != fold['validation_rows'] or p0.ordered_ids_hash(pred.id.tolist()) != fold['valid_ids_sha256']
            or not np.isfinite(pred[list(ARMS)]).all().all()):
        raise ValueError('registered ordered validation support or predictions differ')
    pred.to_parquet(work / 'predictions.parquet', index=False)
    p0.write_json(work / 'fit.json', {'fold': number, 'registration_sha256': reg['registration_sha256'],
        'arms': records, 'training_ids_sha256': fold['training_ids_sha256'], 'matched_rows': len(raw),
        'prediction_sha256': p0.sha256_file(work / 'predictions.parquet'),
        'label_projection_sha256': p0.sha256_file(work / 'label_projection.csv'),
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}, exclusive=True)
    work.rename(finish)


def neutral_scores(frame: pd.DataFrame, cells: list[str]) -> dict[str, pd.DataFrame]:
    parquet = pq.ParquetFile(CACHE)
    groups = {int(key): group.set_index('id', verify_integrity=True).sort_index() for key, group in frame.groupby('era')}
    records = {cell: [] for cell in cells}
    seen = set()
    for group_number in range(parquet.num_row_groups):
        neutral = parquet.read_row_group(group_number).to_pandas()
        neutral.id = neutral.id.astype(str)
        neutral = neutral.set_index('id', verify_integrity=True).sort_index()
        era = int(neutral.era.iloc[0])
        data = groups.get(era)
        if (era in seen or data is None or not neutral.era.eq(era).all() or not neutral.index.equals(data.index)
                or not np.array_equal(neutral.date, data.date)):
            raise ValueError('unexpected neutralizer era, date, or exact ID support')
        seen.add(era)
        values = score_group(data[cells], data[TARGET], neutral[NEUTRALIZER_COLUMNS], data[BENCHMARK])
        for cell in cells:
            records[cell].append({'era': era, **values[cell]})
    if seen != set(groups):
        raise ValueError('neutralizer cache missing registered eras')
    return {cell: pd.DataFrame(rows).set_index('era').sort_index() for cell, rows in records.items()}


def metrics_summary(scores: pd.DataFrame) -> dict:
    return {metric: {'mean': float(scores[metric].mean()), 'std': float(scores[metric].std(ddof=0)),
                     'max_drawdown': max_drawdown(scores[metric]), 'recent_200': float(scores[metric].tail(200).mean()),
                     'by_fold': {str(fold): float(group[metric].mean()) for fold, group in scores.groupby('cv_fold')}}
            for metric in METRICS}


def score(output: Path) -> dict:
    if (output / 'summary.json').exists():
        raise FileExistsError(output / 'summary.json')
    reg = load_registration(output)
    parts, fits = [], []
    for fold in reg['folds']:
        folder = output / f"fold{fold['fold']}"
        fit = json.loads((folder / 'fit.json').read_text())
        if (fit['registration_sha256'] != reg['registration_sha256'] or fit['fold'] != fold['fold']
                or fit['training_ids_sha256'] != fold['training_ids_sha256']
                or p0.sha256_file(folder / 'predictions.parquet') != fit['prediction_sha256']
                or p0.sha256_file(folder / 'label_projection.csv') != fit['label_projection_sha256']
                or any(p0.sha256_file(folder / f'{arm}.txt') != fit['arms'][arm]['model_sha256'] for arm in ARMS)):
            raise ValueError('fold artifact lineage mismatch')
        parts.append(pd.read_parquet(folder / 'predictions.parquet'))
        fits.append(fit)
    reference = pd.read_parquet(REFERENCE)
    frame = pd.concat(parts, ignore_index=True)
    p0.exact_support(frame, reference, ordered=True)
    frame['id'] = frame.id.astype(str)
    frame['full_history_k512'] = reference.prediction.to_numpy()
    benchmark = read_benchmark()
    frame[BENCHMARK] = align_benchmark(frame, benchmark)
    frame['public_benchmark'] = frame[BENCHMARK]
    cells = [*ARMS, 'full_history_k512', 'public_benchmark']
    neutral = neutral_scores(frame, cells)
    scores, summaries = {}, {}
    for cell in cells:
        raw = per_era_scores(frame, benchmark, prediction_col=cell)
        scores[cell] = raw.join(neutral[cell], validate='one_to_one')
        summaries[cell] = metrics_summary(scores[cell])
        summaries[cell]['mean_spearman_with_benchmark'] = float(raw.spearman_with_benchmark.mean())
    scores_path = output / 'per_era.csv'
    pd.concat(scores, names=['arm']).reset_index().to_csv(scores_path, index=False)
    contrasts = {}
    for control in COMPARATORS:
        candidate, baseline = scores['matched_residual'], scores[control]
        contrasts[control] = {}
        for metric in METRICS:
            delta = candidate[metric] - baseline[metric]
            contrasts[control][metric] = {'full': moving_block_bootstrap_delta(delta, **BOOTSTRAP),
                'recent_200': moving_block_bootstrap_delta(delta.tail(200), **BOOTSTRAP),
                'by_fold': {str(fold): moving_block_bootstrap_delta(group[metric], **BOOTSTRAP)
                            for fold, group in candidate.assign(**{metric: delta}).groupby('cv_fold')}}
    primary = [entry[PRIMARY] for entry in contrasts.values()]
    passed = all(result['full']['interval'][0] > 0 and result['recent_200']['mean_delta'] > 0
                 and all(fold['mean_delta'] > 0 for fold in result['by_fold'].values()) for result in primary)
    passed = passed and all(value > 0 for value in summaries['matched_residual']['neutral_corr']['by_fold'].values())
    summary = {'status': 'COMPLETED_CONSUMED_DEVELOPMENT', 'registration_sha256': reg['registration_sha256'],
               'rows': len(frame), 'eras': int(frame.era.nunique()), 'predictions_coverage': 1.0,
               'fit_records': fits, 'scores': summaries, 'residual_minus': contrasts,
               'per_era_sha256': p0.sha256_file(scores_path), 'residual_passes_shadow_research_gate': passed, **p0.FLAGS}
    p0.write_json(output / 'summary.json', summary, exclusive=True)
    print(json.dumps({'scores': {cell: values[PRIMARY]['mean'] for cell, values in summaries.items()},
                      'residual_passes_shadow_research_gate': passed}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'fit', 'score'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=(0, 1))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == 'fit':
        if args.fold is None:
            parser.error('--fold is required for fit')
        fit_fold(output, args.fold)
    elif args.command == 'prepare':
        prepare(output)
    else:
        score(output)


if __name__ == '__main__':
    main()
