"""Frozen, post-hoc secondary neutralized diagnostics on two distinct supports.

No training or production paths. Prepare streams neutralizers into per-date
Parquet row groups; score holds only one sampled cross-section in memory.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition import production_recipe_validation as base
from competition import neutralized_diagnostic as neutral
from competition import neutralized_scoring as formula

ROOT, p0, TARGET = base.ROOT, base.p0, base.TARGET
VERSION = 'matched-neutralized-secondary-v1'
DEFAULT_OUTPUT = ROOT / 'local_research/matched_neutralized_diagnostic_20261112'
DEFAULT_PROVENANCE = ROOT / 'local_research/neutralized_followup_evidence_20261112/OFFICIAL_SOURCE_SAMPLE.json'
WEEKLY = ROOT / 'local_research/production_recipe_validation_20261112'
WEIGHTED = ROOT / 'local_research/production_temporal_weight_20261112'
SLOPE = ROOT / 'local_research/p0_slope_validation_20261112'
P0 = base.P0_DIR
CONTRASTS = [
    {'id': 'weekly_vs_p0', 'support': 'weekly', 'candidate': 'weekly', 'control': 'p0', 'fold': None},
    {'id': 'weighted_vs_weekly_fold1', 'support': 'weekly', 'candidate': 'weighted', 'control': 'weekly', 'fold': 1},
    {'id': 'weighted_vs_p0_fold1', 'support': 'weekly', 'candidate': 'weighted', 'control': 'p0', 'fold': 1},
    {'id': 'slope_vs_p0', 'support': 'slope', 'candidate': 'slope', 'control': 'p0', 'fold': None},
]
CELLS = {'weekly': ['weekly', 'weighted', 'p0', 'benchmark'], 'slope': ['slope', 'p0', 'benchmark']}
METRICS = ('neutral_corr', 'neutral_bmc_proxy')
LIMITATIONS = [
    'Four fixed post-hoc secondary contrasts on consumed development labels; no fresh confirmation or multiplicity-adjusted claim.',
    'Weekly1024 and slope2048 supports are separate cross-sections: do not transfer scores or rank between them.',
    'Neutral correlation is sampled-support diagnostic, not official full-universe NCORR; NBMC proxy is not official NMMC.',
    'Weighted contrasts use fold1 only. Reused fold0 is never an independent confirmation.',
    'These diagnostics do not reverse the original pre-registered raw BMC decisions or authorize promotion.',
]


def load(path):
    return json.loads(Path(path).read_text())


def canonical_keys(frame):
    frame = frame.copy()
    if frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError('missing or duplicate prediction id')
    split = frame.id.astype(str).str.split(':', n=1, expand=True)
    if split.shape[1] != 2 or split.isna().any().any():
        raise ValueError('id must contain date:ticker')
    dates = pd.to_datetime(frame.date, errors='raise').dt.strftime('%Y-%m-%d')
    if not np.array_equal(split[0], dates):
        raise ValueError('id/date mismatch')
    if 'numerai_ticker' in frame and not np.array_equal(frame.numerai_ticker.astype(str), split[1]):
        raise ValueError('id/ticker mismatch')
    frame['date'], frame['numerai_ticker'] = dates, split[1].to_numpy()
    if (frame[['era', 'cv_fold', TARGET]].isna().any().any() or not frame[TARGET].between(0, 1).all()
            or frame.groupby('era').date.nunique().ne(1).any() or frame.groupby('date').era.nunique().ne(1).any()):
        raise ValueError('invalid prediction metadata or targets')
    return frame


def aligned(frame, expected):
    frame, expected = canonical_keys(frame), canonical_keys(expected)
    p0.exact_support(frame, expected)
    return frame.set_index('id').loc[expected.id].reset_index()


def sources_and_predictions():
    paths = [WEEKLY / 'summary.json', WEIGHTED / 'summary.json', SLOPE / 'summary.json', P0 / 'summary.json']
    summaries = [load(path) for path in paths]
    for summary, summary_path in zip(summaries, paths.copy()):
        if any(summary.get(k) != v for k, v in base.FLAGS.items()):
            raise ValueError('upstream safety flags differ')
        registration_path = summary_path.parent / 'PREREGISTRATION.json'
        upstream = load(registration_path)
        value = dict(upstream)
        digest = value.pop('registration_sha256')
        if p0.canonical_hash(value) != digest or summary['registration_sha256'] != digest:
            raise ValueError('upstream registration provenance differs')
        paths.append(registration_path)
    weighted_path = WEIGHTED / 'predictions.parquet'
    slope_path = SLOPE / 'predictions/candidate.parquet'
    old_path = P0 / 'predictions/original_full_reproduced.parquet'
    expected_hashes = {weighted_path: summaries[1]['predictions_sha256'], slope_path: summaries[2]['prediction_sha256'],
                       old_path: summaries[3]['predictions_sha256']['original_full_reproduced']}
    for path, expected in expected_hashes.items():
        if p0.sha256_file(path) != expected:
            raise ValueError(f'saved predictions changed: {path}')
    weekly = canonical_keys(pd.read_parquet(weighted_path)).rename(columns={'prediction': 'weekly', 'p0_replayed': 'p0'})
    slope = canonical_keys(pd.read_parquet(slope_path)).rename(columns={'prediction': 'slope'})
    old = aligned(pd.read_parquet(old_path), slope)
    slope['p0'] = old.prediction.to_numpy()
    paths += list(expected_hashes)
    for support, directory, frame, rows_per_date in (('weekly', WEEKLY, weekly, 1024), ('slope', SLOPE, slope, 2048)):
        keys = []
        for fold in (0, 1):
            path = directory / f'frozen/fold{fold}_validation_keys.parquet'
            part = pd.read_parquet(path).assign(cv_fold=fold)
            keys.append(part)
            paths.append(path)
            if support == 'weekly':
                prediction_path, result_path = directory / f'fold{fold}/predictions.parquet', directory / f'fold{fold}/result.json'
                if p0.sha256_file(prediction_path) != load(result_path)['prediction_sha256']:
                    raise ValueError('weekly saved prediction changed')
                control = aligned(pd.read_parquet(prediction_path), frame.loc[frame.cv_fold.eq(fold)])
                if (not np.array_equal(control.prediction, frame.loc[frame.cv_fold.eq(fold), 'weekly'])
                        or not np.array_equal(control.p0_replayed, frame.loc[frame.cv_fold.eq(fold), 'p0'])):
                    raise ValueError('weighted file changed its saved control columns')
                paths += [prediction_path, result_path]
        aligned(frame, pd.concat(keys, ignore_index=True))
        counts = frame.groupby('era').size().sort_index()
        if (not np.array_equal(counts.index.astype(int), np.arange(836, 1097)) or not counts.eq(rows_per_date).all()
                or not np.array_equal(frame.cv_fold, np.where(frame.era.astype(int).lt(940), 0, 1))):
            raise ValueError('registered sampled support differs')
    if not np.array_equal(weekly.loc[weekly.cv_fold.eq(0), 'weighted'], weekly.loc[weekly.cv_fold.eq(0), 'weekly']):
        raise ValueError('weighted fold0 changed')
    return {'weekly': weekly, 'slope': slope}, paths


def stream_neutralizers(source, supports, output, columns=neutral.NEUTRALIZER_COLUMNS, batch_size=8192):
    """One source pass, separate caches, one row group per date; retain failures."""
    writers, seen, counts = {}, {s: set() for s in supports}, {s: 0 for s in supports}
    wanted = {s: frame.set_index('id')[['date', 'era']] for s, frame in supports.items()}
    pending, previous = None, None

    def write_date(group):
        ids = group.date.astype(str) + ':' + group.numerai_ticker.astype(str)
        for name, keys in wanted.items():
            chosen = group.loc[ids.isin(keys.index), ['date', *columns]].copy()
            chosen['id'] = ids.loc[chosen.index]
            if chosen.empty:
                continue
            if chosen.id.duplicated().any() or set(chosen.id).intersection(seen[name]):
                raise ValueError('duplicate matched neutralizer id')
            if not np.isfinite(chosen[columns].to_numpy(dtype=float)).all():
                raise ValueError('nonfinite matched neutralizer values')
            if not np.array_equal(chosen.date.astype(str), keys.loc[chosen.id, 'date'].astype(str)):
                raise ValueError('neutralizer date mismatch')
            chosen['era'] = keys.loc[chosen.id, 'era'].to_numpy()
            chosen = chosen.sort_values('id').reset_index(drop=True)
            table = pa.Table.from_pandas(chosen, preserve_index=False)
            if name not in writers:
                writers[name] = pq.ParquetWriter(output / f'{name}_neutralizers.parquet', table.schema, compression='zstd')
            writers[name].write_table(table, row_group_size=len(table))
            seen[name].update(chosen.id)
            counts[name] += len(chosen)

    try:
        for batch in pq.ParquetFile(source).iter_batches(columns=['date', 'numerai_ticker', *columns], batch_size=batch_size, use_threads=False):
            frame = batch.to_pandas()
            if frame[['date', 'numerai_ticker']].isna().any().any():
                raise ValueError('missing neutralizer date or ticker')
            frame['date'] = pd.to_datetime(frame.date, errors='raise').dt.strftime('%Y-%m-%d')
            if not frame.date.is_monotonic_increasing or (previous is not None and frame.date.iloc[0] < previous):
                raise ValueError('neutralizer dates are not ordered')
            combined = pd.concat([pending, frame], ignore_index=True) if pending is not None else frame
            last = combined.date.iloc[-1]
            for _, group in combined.loc[combined.date.ne(last)].groupby('date', sort=False):
                write_date(group)
            pending, previous = combined.loc[combined.date.eq(last)].copy(), frame.date.iloc[-1]
        if pending is not None:
            write_date(pending)
        for name in supports:
            if seen[name] != set(wanted[name].index) or counts[name] != len(wanted[name]):
                raise ValueError(f'incomplete neutralizer support: {name} {counts[name]}/{len(wanted[name])}')
    finally:
        for writer in writers.values():
            writer.close()
    return counts


def prepare(output, neutralizer_source, upstream_source=None, provenance_receipt=None):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    base.write_json(output / 'prepare_attempt.json', {'created_utc': base.now(), **base.FLAGS})
    started = time.monotonic()
    try:
        frozen = output / 'frozen'
        frozen.mkdir()
        supports, inputs = sources_and_predictions()
        inputs += [neutralizer_source, base.BENCHMARK, Path(__file__), Path(base.__file__), Path(p0.__file__),
                   Path(neutral.__file__), Path(formula.__file__), ROOT / 'competition/scoring.py',
                   Path(inspect.getsourcefile(neutral.neutralize))]
        hashes = {str(p.resolve()): p0.sha256_file(p) for p in inputs}
        provenance = {'upstream_commit_claim': neutral.UPSTREAM_COMMIT, 'upstream_sha256_claim': neutral.UPSTREAM_SCORING_SHA256,
                      'upstream_source_verified': False, 'upstream_commit_receipt_status': 'NOT_FOUND_NOT_INDEPENDENTLY_VERIFIED',
                      'original_neutralizer_receipt_status': 'NOT_FOUND_NOT_VERIFIED', 'full_file_provenance_verified': False}
        if upstream_source is not None:
            if p0.sha256_file(upstream_source) != neutral.UPSTREAM_SCORING_SHA256:
                raise ValueError('upstream scoring source differs from recorded formula hash')
            shutil.copyfile(upstream_source, frozen / 'upstream_scoring.py')
            provenance['upstream_source_verified'] = True
            provenance['upstream_source_original_path'] = str(upstream_source)
        if provenance_receipt is not None:
            receipt = load(provenance_receipt)
            verifier = provenance_receipt.parent / 'verify_neutralizer_source.py'
            if (receipt.get('status') != 'SAMPLE_MATCH' or receipt.get('full_file_provenance_verified') is not False
                    or Path(receipt['local_source']).resolve() != neutralizer_source.resolve()
                    or not receipt.get('rows') or not receipt.get('scope')
                    or not all(row.get('keys_equal') is True and row.get('selected_values_exact_equal') is True
                               for row in receipt['rows'])):
                raise ValueError('official source sample evidence is not an exact limited match')
            for source in (provenance_receipt, verifier):
                hashes[str(source.resolve())] = p0.sha256_file(source)
                shutil.copyfile(source, frozen / source.name)
            provenance['current_official_source_sample_status'] = 'SAMPLE_MATCH_ONLY_NOT_FULL_FILE_PROVENANCE'
            provenance['sample_scope'] = receipt['scope']
        for name, frame in supports.items():
            benchmark = base.extract_benchmark(frame)
            frame['benchmark'] = benchmark[p0.BENCHMARK].to_numpy()
            columns = ['id', 'date', 'era', 'cv_fold', 'numerai_ticker', TARGET, *CELLS[name]]
            if not np.isfinite(frame[[TARGET, *CELLS[name]]].to_numpy(dtype=float)).all():
                raise ValueError('nonfinite frozen predictions')
            frame[columns].to_parquet(frozen / f'{name}_predictions.parquet', index=False)
            benchmark.to_parquet(frozen / f'{name}_benchmark.parquet', index=False)
        registration = {'version': VERSION, 'created_utc': base.now(), **base.FLAGS, 'runtime': p0.runtime(),
                        'contrasts': CONTRASTS, 'cells': CELLS, 'bootstrap': base.BOOTSTRAP,
                        'target': TARGET, 'neutralizer_columns': neutral.NEUTRALIZER_COLUMNS,
                        'formula_options': {'top_bottom': None, 'degenerate_residual_norm_floor': '64*float64_eps*sqrt(n)'},
                        'formula': formula.SCORING_FORMULA, 'formula_provenance': provenance,
                        'sources_sha256': hashes, 'limitations': LIMITATIONS,
                        'frozen_before_cache_sha256': {str(p.resolve()): p0.sha256_file(p) for p in frozen.iterdir()}}
        registration['registration_sha256'] = p0.canonical_hash(registration)
        base.write_json(output / 'PREREGISTRATION.json', registration)
        counts = stream_neutralizers(neutralizer_source, supports, frozen)
        if any(p0.sha256_file(path) != digest for path, digest in
               list(hashes.items()) + list(registration['frozen_before_cache_sha256'].items())):
            raise ValueError('input changed during preparation')
        result = {'registration_sha256': registration['registration_sha256'], 'status': 'PREPARED_SECONDARY_NO_SCORES',
                  'rows': counts, 'seconds': time.monotonic() - started, 'resources': p0.resources(),
                  'frozen_sha256': {str(p.resolve()): p0.sha256_file(p) for p in frozen.iterdir()}}
        base.write_json(output / 'PREPARATION.json', result)
        return result
    except Exception as error:
        base.write_json(output / 'prepare_failure.json', {'type': type(error).__name__, 'message': str(error), 'seconds': time.monotonic() - started})
        raise


def load_registration(output):
    reg, prepared = load(output / 'PREREGISTRATION.json'), load(output / 'PREPARATION.json')
    value = dict(reg)
    digest = value.pop('registration_sha256')
    if (p0.canonical_hash(value) != digest or prepared['registration_sha256'] != digest
            or reg['version'] != VERSION or reg['runtime'] != p0.runtime() or reg['contrasts'] != CONTRASTS
            or reg['bootstrap'] != base.BOOTSTRAP or reg['cells'] != CELLS or reg['target'] != TARGET
            or reg['neutralizer_columns'] != neutral.NEUTRALIZER_COLUMNS or reg['formula'] != formula.SCORING_FORMULA
            or any(reg.get(k) != v for k, v in base.FLAGS.items())):
        raise ValueError('registration or runtime differs')
    checked = {}
    for hashes in (reg['sources_sha256'], reg['frozen_before_cache_sha256'], prepared['frozen_sha256']):
        for path, digest in hashes.items():
            if path in checked and checked[path] != digest:
                raise ValueError(f'overlapping frozen hashes disagree: {path}')
            if path not in checked and p0.sha256_file(path) != digest:
                raise ValueError(f'frozen input differs: {path}')
            checked[path] = digest
    return reg


def score_group(predictions, target, neutralizers, benchmark):
    if (not predictions.columns.is_unique or '__benchmark' in predictions.columns
            or not neutralizers.columns.is_unique or not predictions.index.is_monotonic_increasing):
        raise ValueError('duplicate/reserved columns or unordered indices')
    formula._validate_group(predictions, target, neutralizers)
    if (not benchmark.index.equals(predictions.index) or not np.isfinite(benchmark.to_numpy(dtype=float)).all()
            or benchmark.nunique() < 2 or target.nunique() < 2 or predictions.nunique().lt(2).any()):
        raise ValueError('benchmark mismatch')
    predictions, target, neutralizers, benchmark = predictions.astype(float), target.astype(float), neutralizers.astype(float), benchmark.astype(float)
    combined = pd.concat([predictions, benchmark.rename('__benchmark')], axis=1)
    residual = neutral.neutralize(neutral.gaussian(neutral.tie_kept_rank(combined)), neutralizers)
    if np.any(np.linalg.norm(residual.to_numpy(), axis=0) <= 64 * np.finfo(np.float64).eps * np.sqrt(len(target))):
        raise ValueError('undefined neutralized prediction or benchmark: zero numerical residual')
    nc = residual[predictions.columns].apply(lambda col: neutral.pearson_correlation(target - target.mean(), col))
    orthogonal = neutral.orthogonalize(residual[predictions.columns].to_numpy(), residual['__benchmark'].to_numpy())
    centered = 4 * (target.to_numpy() - target.mean())
    nbmc = centered @ orthogonal / len(target)
    if not np.isfinite(np.r_[nc.to_numpy(), nbmc]).all():
        raise ValueError('undefined neutralized score')
    return {cell: {'neutral_corr': float(nc[cell]), 'neutral_bmc_proxy': float(nbmc[i])} for i, cell in enumerate(predictions.columns)}


def summarize_contrasts(scores):
    results = {}
    for contrast in CONTRASTS:
        frame = scores.loc[scores.support.eq(contrast['support'])]
        if contrast['fold'] is not None:
            frame = frame.loc[frame.cv_fold.eq(contrast['fold'])]
        candidate = frame.loc[frame.cell.eq(contrast['candidate'])].set_index('era').sort_index()
        control = frame.loc[frame.cell.eq(contrast['control'])].set_index('era').sort_index()
        if not candidate.index.is_unique or not candidate[['date', 'cv_fold', 'rows']].equals(control[['date', 'cv_fold', 'rows']]):
            raise ValueError('contrast era support differs')
        entry = {'definition': contrast, 'coverage': {'rows': int(candidate.rows.sum()), 'eras': len(candidate), 'fraction': 1.0}, 'metrics': {}}
        for metric in METRICS:
            delta = candidate[metric] - control[metric]
            entry['metrics'][metric] = {'candidate': neutral._summary(candidate[metric]), 'control': neutral._summary(control[metric]),
                'candidate_recent200': neutral._summary(candidate[metric].tail(200)), 'control_recent200': neutral._summary(control[metric].tail(200)),
                'paired': base.moving_block_bootstrap_delta(delta, **base.BOOTSTRAP), 'recent200_delta': float(delta.tail(200).mean()),
                'year_deltas': {str(y): float(x.mean()) for y, x in delta.groupby(pd.to_datetime(candidate.date).dt.year)},
                'fold_deltas': {str(f): float(x.mean()) for f, x in delta.groupby(candidate.cv_fold)}}
        results[contrast['id']] = entry
    return results


def score(output):
    reg = load_registration(output)
    base.write_json(output / 'score_attempt.json', {'created_utc': base.now(), 'registration_sha256': reg['registration_sha256'], **base.FLAGS})
    started, records = time.monotonic(), []
    try:
        for support, cells in CELLS.items():
            frame = canonical_keys(pd.read_parquet(output / f'frozen/{support}_predictions.parquet')).set_index('id')
            cache = pq.ParquetFile(output / f'frozen/{support}_neutralizers.parquet')
            seen = set()
            for index in range(cache.num_row_groups):
                neutralizers = cache.read_row_group(index).to_pandas().set_index('id', verify_integrity=True)
                if neutralizers.date.nunique() != 1 or neutralizers.era.nunique() != 1:
                    raise ValueError('cache rowgroup must contain exactly one date/era')
                date = neutralizers.date.iloc[0]
                ordered = frame.loc[frame.date.eq(date)].sort_index()
                if date in seen or set(neutralizers.index) != set(ordered.index) or ordered.empty:
                    raise ValueError('cache support mismatch or duplicate date')
                seen.add(date)
                neutralizers = neutralizers.loc[ordered.index]
                if not np.array_equal(neutralizers.era.astype(str), ordered.era.astype(str)):
                    raise ValueError('cache era mismatch')
                values = score_group(ordered[cells].astype(float), ordered[TARGET].astype(float),
                                     neutralizers[neutral.NEUTRALIZER_COLUMNS].astype(float), ordered.benchmark.astype(float))
                for cell, metrics in values.items():
                    records.append({'support': support, 'era': int(ordered.era.iloc[0]), 'date': date,
                                    'cv_fold': int(ordered.cv_fold.iloc[0]), 'cell': cell, 'rows': len(ordered), **metrics})
            if seen != set(frame.date):
                raise ValueError('neutralizer cache lacks prediction dates')
        scores = pd.DataFrame(records).sort_values(['support', 'era', 'cell'])
        scores.to_csv(output / 'neutralized_per_era.csv', index=False)
        result = {'version': VERSION, 'status': 'COMPLETED_POSTHOC_SECONDARY_CONSUMED_DIAGNOSTIC', **base.FLAGS,
                  'registration_sha256': reg['registration_sha256'], 'contrasts': summarize_contrasts(scores),
                  'seconds': time.monotonic() - started, 'resources': p0.resources(), 'formula_provenance': reg['formula_provenance'],
                  'per_era_sha256': p0.sha256_file(output / 'neutralized_per_era.csv'), 'limitations': LIMITATIONS,
                  'raw_primary_decisions_unchanged': True, 'decision': 'SECONDARY_DIAGNOSTICS_ONLY_NO_PROMOTION'}
        base.write_json(output / 'summary.json', result)
        return result
    except Exception as error:
        base.write_json(output / 'score_failure.json', {'type': type(error).__name__, 'message': str(error), 'seconds': time.monotonic() - started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'score'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--neutralizer-source', type=Path, default=neutral.NEUTRALIZER_SOURCE)
    parser.add_argument('--upstream-source', type=Path)
    parser.add_argument('--provenance-receipt', type=Path, default=DEFAULT_PROVENANCE)
    args = parser.parse_args()
    result = (prepare(args.output.resolve(), args.neutralizer_source.resolve(), args.upstream_source, args.provenance_receipt)
              if args.command == 'prepare' else score(args.output.resolve()))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
