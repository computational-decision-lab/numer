"""Score the saved capacity-curve trees on the complete 2019–2023 cross-sections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numerai_tools.scoring import correlation_contribution, numerai_corr

from competition import full_support_recipe_diagnostic as p0
from competition.benchmark_residual_experiment import BOOTSTRAP, METRICS, metrics_summary
from competition.capacity_curve_diagnostic import DEFAULT_OUTPUT as CURVE, ORIGINAL_DIR
from competition.matched_neutralized_diagnostic import score_group
from competition.neutralized_diagnostic import NEUTRALIZER_COLUMNS, NEUTRALIZER_SOURCE
from competition.refit_residual_ic_shadow import DEFAULT_VALIDATION
from competition.scoring import moving_block_bootstrap_delta

FIRST, LAST = '2019-01-04', '2023-12-29'
ARMS = ('historical_2048', 'hash1024', 'hash256')
PUBLIC = 'public_benchmark'
TARGET, BENCHMARK = p0.TARGET, p0.BENCHMARK


def dates(path: Path, columns: list[str]):
    """Yield complete dates even when a cross-section crosses a Parquet batch boundary."""
    parquet = pq.ParquetFile(path)
    index = parquet.schema.names.index('date')
    groups = []
    for row in range(parquet.num_row_groups):
        bounds = parquet.metadata.row_group(row).column(index).statistics
        if bounds is None or bounds.max >= FIRST and bounds.min <= LAST:
            groups.append(row)
    carry = None
    for batch in parquet.iter_batches(row_groups=groups, columns=['date', 'numerai_ticker', *columns],
                                      batch_size=8192, use_threads=False):
        frame = batch.to_pandas()
        frame = frame.loc[frame.date.between(FIRST, LAST)]
        if frame.empty:
            continue
        if (frame[['date', 'numerai_ticker']].isna().any().any() or not frame.date.is_monotonic_increasing
                or carry is not None and frame.date.iloc[0] < carry.date.iloc[0]):
            raise ValueError(f'source rows are missing keys or out of date order: {path.name}')
        frame = frame.astype({'numerai_ticker': object})
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
        last = frame.date.iloc[-1]
        for day, group in frame.loc[frame.date.ne(last)].groupby('date', sort=False):
            yield day, group.set_index('numerai_ticker', verify_integrity=True).sort_index()
        carry = frame.loc[frame.date.eq(last)].copy()
    if carry is not None:
        yield carry.date.iloc[0], carry.set_index('numerai_ticker', verify_integrity=True).sort_index()


def historical_models():
    sources = (p0.DEFAULT_OUTPUT, CURVE, ORIGINAL_DIR)
    prefixes = ('original_full_reproduced', 'original_hash1024', 'original_hash256')
    models, archived, input_paths = {}, {}, []
    for arm, source, prefix in zip(ARMS, sources, prefixes, strict=True):
        summary_path = source / 'summary.json'
        predictions_path = source / 'predictions' / f'{prefix}.parquet'
        summary = json.loads(summary_path.read_text())
        records = [row for row in summary['fits'] if row.get('cell', row.get('candidate')) == prefix]
        if sorted(row['fold'] for row in records) != [0, 1]:
            raise ValueError(f'expected exactly two registered models for {arm}')
        models[arm] = {}
        for record in records:
            fold = record['fold']
            path = source / 'models' / f'{prefix}_fold{fold}.txt'
            if p0.sha256_file(path) != record['model_sha256']:
                raise ValueError(f'historical model hash differs for {arm} fold {fold}')
            booster = lgb.Booster(model_file=str(path))
            if booster.num_trees() != 300 or len(booster.feature_name()) != 512:
                raise ValueError('historical booster structure mismatch')
            models[arm][fold] = booster
            input_paths.append(path)
        frame = pd.read_parquet(predictions_path, columns=['id', 'era', TARGET, 'prediction', 'cv_fold'])
        archived[arm] = {int(era): subset.set_index('id', verify_integrity=True) for era, subset in frame.groupby('era')}
        input_paths.extend([summary_path, predictions_path])
    for fold in (0, 1):
        if any(models[arm][fold].feature_name() != models[ARMS[0]][fold].feature_name() for arm in ARMS):
            raise ValueError('capacity arms differ in ordered feature lists')
    return models, archived, input_paths


def run(output: Path):
    models, archived, inputs = historical_models()
    benchmark_path = DEFAULT_VALIDATION.with_name('validation_benchmark_models.parquet')
    inputs.extend([DEFAULT_VALIDATION, benchmark_path, NEUTRALIZER_SOURCE, Path(__file__),
                   p0.ROOT / 'competition/benchmark_residual_experiment.py',
                   p0.ROOT / 'competition/matched_neutralized_diagnostic.py',
                   p0.ROOT / 'competition/neutralized_scoring.py'])
    features = list(dict.fromkeys(name for booster in models[ARMS[0]].values() for name in booster.feature_name()))
    contract = {'created_utc': p0.now(), 'target': TARGET, 'first_date': FIRST, 'last_date': LAST,
                'arms': ARMS, 'comparator': BENCHMARK, 'runtime': p0.runtime(),
                'primary_metric': 'neutral_bmc_proxy', 'bootstrap': BOOTSTRAP,
                'input_sha256': {str(path): p0.sha256_file(path) for path in inputs}, **p0.FLAGS}
    output.mkdir(parents=True, exist_ok=False)
    p0.write_json(output / 'registration.json', contract, exclusive=True)
    streams = [dates(DEFAULT_VALIDATION, ['data_type', TARGET, *features]), dates(benchmark_path, [BENCHMARK]),
               dates(NEUTRALIZER_SOURCE, NEUTRALIZER_COLUMNS)]
    expected_days = pd.date_range(FIRST, LAST, freq='W-FRI').strftime('%Y-%m-%d').tolist()
    records, count, writer = [], 0, None
    max_error = {arm: 0.0 for arm in ARMS}
    with_path = output / 'predictions.working.parquet'
    try:
        for number, (date, raw, bench, neutral) in enumerate(zip(expected_days, *streams, strict=True)):
            if raw[0] != date or bench[0] != date or neutral[0] != date:
                raise ValueError(f'expected all inputs on date {date}')
            raw, bench, neutral = raw[1], bench[1], neutral[1]
            if (not raw.index.equals(bench.index) or not raw.index.equals(neutral.index)
                    or not raw.data_type.eq('validation').all() or not raw[TARGET].between(0, 1).all()):
                raise ValueError(f'complete eligible cross-section disagrees across inputs for {date}')
            era, fold = number + 836, int(number + 836 >= 940)
            target, benchmark = raw[TARGET], bench[BENCHMARK]
            predictions = pd.DataFrame(index=raw.index)
            model_input = raw[models[ARMS[0]][fold].feature_name()]
            for arm in ARMS:
                values = models[arm][fold].predict(model_input, num_threads=1, validate_features=True)
                predictions[arm] = values
                previous = archived[arm][era]
                check = target.to_frame().assign(prediction=values).set_axis(date + ':' + raw.index.astype(str))
                subset = check.loc[previous.index]
                if (not previous.cv_fold.eq(fold).all() or len(previous) != 2048
                        or not np.array_equal(subset[TARGET], previous[TARGET])):
                    raise ValueError(f'archived sample keys/target differ for {arm} in {era}')
                error = float(np.max(np.abs(subset.prediction - previous.prediction)))
                if error > 1e-12:
                    raise ValueError(f'archived sample replay differs for {arm} in {era}: {error}')
                max_error[arm] = max(max_error[arm], error)
            predictions[PUBLIC] = benchmark
            nt = score_group(predictions, target, neutral[NEUTRALIZER_COLUMNS], benchmark)
            corr = numerai_corr(predictions, target)
            bmc = correlation_contribution(predictions, benchmark, target)
            for arm in predictions:
                records.append({'arm': arm, 'date': date, 'era': era, 'cv_fold': fold, 'rows': len(raw),
                                'corr': float(corr[arm]), 'bmc': float(bmc[arm]),
                                'benchmark_spearman': float(predictions[arm].corr(benchmark, method='spearman')), **nt[arm]})
            table = pa.Table.from_pandas(predictions.assign(era=era, cv_fold=fold, date=date, **{TARGET: target})
                                         .reset_index(), preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(with_path, table.schema, compression='zstd')
            writer.write_table(table)
            count += len(raw)
            if number % 52 == 51:
                print(json.dumps({'scored_eras': number + 1, 'rows': count}), flush=True)
    finally:
        if writer is not None:
            writer.close()
    with_path.rename(output / 'predictions.parquet')
    per_era = pd.DataFrame(records)
    per_era.to_csv(output / 'per_era.csv', index=False)
    scores = {arm: group.set_index('era').sort_index() for arm, group in per_era.groupby('arm')}
    metrics = {arm: {**metrics_summary(table), 'benchmark_spearman_mean': float(table.benchmark_spearman.mean())}
               for arm, table in scores.items()}
    contrasts = {}
    for baseline in ARMS[1:]:
        contrasts[baseline] = {}
        for metric in METRICS:
            delta = scores[ARMS[0]][metric] - scores[baseline][metric]
            summary = moving_block_bootstrap_delta(delta, **BOOTSTRAP)
            contrasts[baseline][metric] = {**summary, 'recent_200': float(delta.tail(200).mean()),
                'by_fold': {str(fold): float(delta.loc[group.index].mean())
                            for fold, group in scores[ARMS[0]].groupby('cv_fold')}}
    result = {'status': 'COMPLETED_CONSUMED_DEVELOPMENT_REPLAY', 'rows': count, 'eras': len(expected_days),
              'rows_per_era': [int(scores[ARMS[0]].rows.min()), int(scores[ARMS[0]].rows.max())],
              'coverage_fraction': 1.0, 'max_absolute_archived_sample_prediction_error': max_error,
              'scores': metrics, 'historical_2048_minus': contrasts,
              'predictions_sha256': p0.sha256_file(output / 'predictions.parquet'),
              'per_era_sha256': p0.sha256_file(output / 'per_era.csv'), **p0.FLAGS}
    p0.write_json(output / 'summary.json', result, exclusive=True)
    print(json.dumps({'rows': count, 'neutral_bmc_proxy': {arm: x['neutral_bmc_proxy']['mean'] for arm, x in metrics.items()}}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output.resolve())
