#!/usr/bin/env python3
"""Memory-bounded residual-IC feature selection on mature Unity v6 data.

This selector reads official all-feature train/validation row groups, joins
the public benchmark on the exact ``date:ticker`` key, and emits chronological
fold manifests plus a full mature-history K=512 shadow-only recipe. It does
not fit a model, upload predictions, or claim fresh independent evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "example-scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO / "numerai") not in sys.path:
    sys.path.insert(0, str(REPO / "numerai"))

from competition.fold_local_residual_ic_selection import (  # noqa: E402
    _canonical_sha256,
    _feature_columns,
    chronological_folds,
    per_era_feature_rank_ic,
    rank_training_features,
    residualized_rank_target,
    sha256_file,
)


def _fast_per_era_feature_rank_ic(features: Any, residual_target: Any) -> np.ndarray:
    """Compute the same Spearman IC as the shared helper with categorical fast paths.

    Unity's anonymous fields are predominantly integer categories in ``0..4``.
    Their average ranks can be obtained from five column-wise counts, avoiding a
    separate sort for every feature and era. Continuous columns retain the
    reference ``scipy.stats.rankdata`` implementation.
    """
    from scipy.stats import rankdata

    values = np.asarray(features)
    residual = np.asarray(residual_target, dtype=np.float64)
    if values.ndim != 2 or residual.ndim != 1 or len(values) != len(residual):
        raise ValueError("features must be a 2D matrix aligned to residual target")
    if len(residual) < 3 or not np.isfinite(residual).all():
        raise ValueError("residual target must contain at least three finite observations")
    numeric = values.astype(np.float64, copy=False)
    valid = np.isfinite(numeric)
    finite_all = valid.all(axis=0)
    integer = np.equal(numeric, np.floor(numeric)).all(axis=0)
    bounded = (np.nanmin(numeric, axis=0) >= 0.0) & (np.nanmax(numeric, axis=0) <= 4.0)
    categorical = finite_all & integer & bounded
    ranks = np.full(numeric.shape, np.nan, dtype=np.float64)
    if categorical.any():
        cat_values = numeric[:, categorical]
        cat_ranks = np.empty(cat_values.shape, dtype=np.float64)
        counts = np.stack([(cat_values == category).sum(axis=0) for category in range(5)], axis=0)
        cumulative = np.cumsum(counts, axis=0)
        for category in range(5):
            mask = cat_values == category
            # Average rank of a tied block under ascending rankdata.
            rank_value = cumulative[category] - (counts[category] - 1.0) / 2.0
            cat_ranks[mask] = np.broadcast_to(rank_value, cat_values.shape)[mask]
        ranks[:, categorical] = cat_ranks
    if (~categorical).any():
        continuous = numeric[:, ~categorical].copy()
        continuous[~np.isfinite(continuous)] = np.nan
        ranks[:, ~categorical] = rankdata(continuous, axis=0, method="average", nan_policy="omit")
    residual_rank = rankdata(residual, method="average")
    pairwise = np.isfinite(ranks)
    counts = pairwise.sum(axis=0)
    safe = np.maximum(counts, 1)
    y = np.broadcast_to(residual_rank[:, None], ranks.shape).copy()
    y[~pairwise] = np.nan
    x_mean = np.nansum(ranks, axis=0) / safe
    y_mean = np.nansum(y, axis=0) / safe
    x_centered = np.where(pairwise, ranks - x_mean, 0.0)
    y_centered = np.where(pairwise, y - y_mean, 0.0)
    covariance = np.sum(x_centered * y_centered, axis=0)
    denominator = np.sqrt(np.sum(x_centered * x_centered, axis=0) * np.sum(y_centered * y_centered, axis=0))
    result = np.full(values.shape[1], np.nan, dtype=np.float64)
    defined = (counts >= 3) & (denominator > 0)
    result[defined] = covariance[defined] / denominator[defined]
    # A feature with missing observations needs the target reranked on that
    # feature's own support; the shared reference implementation enforces
    # that exact pairwise-complete Spearman definition.
    missing_columns = ~finite_all
    if missing_columns.any():
        result[missing_columns] = per_era_feature_rank_ic(
            numeric[:, missing_columns], residual
        )
    return result

FEATURES_JSON = REPO / "numerai/v6.0/features.json"
SOURCE_DIR = ROOT / "storage/datasets/v6.0/all_development"
TRAIN_PATH = SOURCE_DIR / "train.parquet"
VALIDATION_PATH = SOURCE_DIR / "validation.parquet"
BENCHMARK_PATH = ROOT / "storage/datasets/v6.0/prepared/benchmark_models.parquet"
DEFAULT_OUTPUT = ROOT / "local_research/full_mature_residual_ic_selection_20261109"
TARGET = "target_jupiter_60"
BENCHMARK = "lgbm_jupiter_60"
ID_COL = "id"
ERA_COL = "era"
DATE_COL = "date"
TICKER_COL = "numerai_ticker"
ANCHOR_DATE = np.datetime64("2003-01-03", "D")
MATURE_CUTOFF = "2026-07-31"
EMBARGO_ERAS = 13
FOLD_DEFINITIONS = (
    {"validation_start": 836, "validation_end": 939},
    {"validation_start": 940, "validation_end": 1096},
    {"validation_start": 1100, "validation_end": 1231},
)
K_VALUES = (128, 256, 512, 768)
FINAL_K = 512


def _json_default(value: Any) -> Any:
    """Convert NumPy scalar values emitted by Parquet/pandas into JSON types."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def feature_sha256(features: list[str]) -> str:
    payload = json.dumps(features, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _input_hashes(
    train_path: Path,
    validation_path: Path,
    benchmark_path: Path,
    features_json: Path,
) -> dict[str, Any]:
    return {
        "raw_inputs": [
            {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for path in (train_path, validation_path)
        ],
        "benchmark_path": str(benchmark_path.resolve()),
        "benchmark_sha256": sha256_file(benchmark_path),
        "features_json_path": str(features_json.resolve()),
        "features_json_sha256": sha256_file(features_json),
    }


def _read_benchmark(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=[ID_COL, ERA_COL, BENCHMARK])
    frame[ID_COL] = frame[ID_COL].astype("string")
    frame[ERA_COL] = pd.to_numeric(frame[ERA_COL], errors="raise").astype("int32")
    frame[BENCHMARK] = pd.to_numeric(frame[BENCHMARK], errors="coerce")
    if frame.empty or frame[ID_COL].isna().any() or frame[ID_COL].duplicated().any():
        raise ValueError("full benchmark contains empty, null, or duplicate IDs")
    if not np.isfinite(frame[BENCHMARK].to_numpy(dtype=np.float64)).all():
        raise ValueError("full benchmark contains nonfinite values")
    return frame.set_index(ID_COL, verify_integrity=True)


def _era_from_dates(dates: pd.Series) -> np.ndarray:
    parsed = pd.to_datetime(dates, format="%Y-%m-%d", errors="raise").to_numpy(dtype="datetime64[D]")
    offsets = (parsed - ANCHOR_DATE).astype("timedelta64[D]").astype(np.int64)
    if (offsets < 0).any() or (offsets % 7 != 0).any():
        raise ValueError("source dates do not map to the expected Friday weekly era grid")
    return (offsets // 7 + 1).astype(np.int32)


def _source_group_layout(source_paths: list[Path]) -> list[tuple[Path, int, list[int]]]:
    """Discover row-group era ownership without trusting physical group order."""
    import pyarrow.parquet as pq

    layout: list[tuple[Path, int, list[int]]] = []
    owners: dict[int, tuple[str, int]] = {}
    for path in source_paths:
        parquet = pq.ParquetFile(path)
        for row_group_index in range(parquet.num_row_groups):
            dates = parquet.read_row_group(row_group_index, columns=[DATE_COL]).to_pandas()[DATE_COL]
            eras = sorted(set(map(int, _era_from_dates(dates))))
            if not eras:
                continue
            for era in eras:
                owner = owners.setdefault(era, (str(path.resolve()), row_group_index))
                if owner != (str(path.resolve()), row_group_index):
                    raise ValueError(f"source era {era} is split across row groups or source files")
            layout.append((path, row_group_index, eras))
    return sorted(layout, key=lambda item: (item[2][0], item[2][-1], str(item[0]), item[1]))


def compute_mature_support_summary(
    *,
    source_paths: list[Path],
    benchmark_path: Path,
    mature_cutoff: str = MATURE_CUTOFF,
) -> dict[str, Any]:
    """Audit mature source rows and exact benchmark support without features."""
    import pyarrow.parquet as pq

    cutoff = pd.Timestamp(mature_cutoff)
    benchmark = _read_benchmark(benchmark_path)
    benchmark_eras = {int(value) for value in benchmark[ERA_COL].unique()}
    benchmark_counts = {
        int(era): int(count)
        for era, count in benchmark.groupby(ERA_COL, sort=False).size().items()
    }
    cutoff_days = int(
        (np.datetime64(cutoff.date(), "D") - ANCHOR_DATE)
        .astype("timedelta64[D]")
        .astype(np.int64)
    )
    cutoff_era = cutoff_days // 7 + 1
    support: dict[int, dict[str, int]] = {}
    group_layout = _source_group_layout(source_paths)
    for source_path, row_group_index, group_eras in group_layout:
        parquet = pq.ParquetFile(source_path)
        table = parquet.read_row_group(
            row_group_index, columns=[DATE_COL, TICKER_COL, TARGET]
        )
        frame = table.to_pandas()
        source_eras = _era_from_dates(frame[DATE_COL])
        dates = pd.to_datetime(frame[DATE_COL], format="%Y-%m-%d", errors="raise")
        target = pd.to_numeric(frame[TARGET], errors="coerce").to_numpy(dtype=np.float64)
        for era in group_eras:
            positions = np.flatnonzero(source_eras == era)
            mature = (
                (dates.iloc[positions] <= cutoff).to_numpy()
                & np.isfinite(target[positions])
                & (target[positions] >= 0.0)
                & (target[positions] <= 1.0)
            )
            if not mature.any():
                continue
            mature_positions = positions[mature]
            keys = frame.iloc[mature_positions]
            ids = keys[DATE_COL].astype(str) + ":" + keys[TICKER_COL].astype(str)
            if ids.duplicated().any():
                raise ValueError(f"duplicate source (date,ticker) key in era {era}")
            aligned = benchmark.reindex(ids.astype("string").array)
            matched = aligned[BENCHMARK].notna().to_numpy()
            counts = support.setdefault(
                int(era), {"mature_rows": 0, "benchmark_matched_rows": 0}
            )
            counts["mature_rows"] += int(len(mature_positions))
            counts["benchmark_matched_rows"] += int(matched.sum())
            if int(era) in benchmark_eras:
                if not matched.all():
                    raise ValueError(
                        f"benchmark misses {int((~matched).sum())} mature source IDs in era {era}"
                    )
                if int(matched.sum()) != benchmark_counts[int(era)]:
                    raise ValueError(
                        f"exact support row-count mismatch in era {era}: "
                        f"source={int(matched.sum())}, benchmark={benchmark_counts[int(era)]}"
                    )
    missing_source_eras = sorted(
        era for era in benchmark_eras if era <= cutoff_era and era not in support
    )
    if missing_source_eras:
        raise ValueError(
            f"benchmark eras through cutoff have no mature raw source support: {missing_source_eras[:10]}"
        )
    benchmark_min, benchmark_max = min(benchmark_eras), max(benchmark_eras)
    selected_eras = sorted(era for era in support if era in benchmark_eras)
    if not selected_eras:
        raise ValueError("no mature benchmark-supported eras were found")
    return {
        "mature_cutoff": mature_cutoff,
        "benchmark_era_min": int(benchmark_min),
        "benchmark_era_max": int(benchmark_max),
        "benchmark_era_count": int(len(benchmark_eras)),
        "selected_era_min": int(min(selected_eras)),
        "selected_era_max": int(max(selected_eras)),
        "selected_era_count": int(len(selected_eras)),
        "mature_source_rows": int(sum(value["mature_rows"] for value in support.values())),
        "benchmark_matched_rows": int(sum(value["benchmark_matched_rows"] for value in support.values())),
        "benchmark_supported_era_count": int(len(selected_eras)),
        "support_by_era": {
            str(era): {
                "mature_rows": int(counts["mature_rows"]),
                "benchmark_matched_rows": int(counts["benchmark_matched_rows"]),
                "benchmark_match_rate": float(
                    counts["benchmark_matched_rows"] / counts["mature_rows"]
                ),
            }
            for era, counts in sorted(support.items())
        },
    }


def compute_mature_era_ics(
    *,
    source_paths: list[Path],
    benchmark_path: Path,
    feature_columns: list[str],
    mature_cutoff: str = MATURE_CUTOFF,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream mature rows by Parquet row group and calculate one IC vector/era."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    cutoff = pd.Timestamp(mature_cutoff)
    benchmark = _read_benchmark(benchmark_path)
    benchmark_eras = set(benchmark[ERA_COL].astype(int).unique())
    benchmark_counts = benchmark.groupby(ERA_COL, sort=False).size().astype(int).to_dict()
    benchmark_min, benchmark_max = min(benchmark_eras), max(benchmark_eras)
    cutoff_days = int((np.datetime64(cutoff.date(), "D") - ANCHOR_DATE).astype("timedelta64[D]").astype(np.int64))
    cutoff_era = cutoff_days // 7 + 1
    rows: list[np.ndarray] = []
    eras: list[int] = []
    support: dict[int, dict[str, int]] = {}
    columns = [DATE_COL, TICKER_COL, TARGET, *feature_columns]

    group_layout = _source_group_layout(source_paths)
    for group_index, (source_path, row_group_index, group_eras) in enumerate(group_layout):
        parquet = pq.ParquetFile(source_path)
        missing = sorted(set(columns) - set(parquet.schema.names))
        if missing:
            raise ValueError(f"{source_path} missing required columns: {missing[:10]}")
        table = parquet.read_row_group(row_group_index, columns=columns)
        key_frame = table.select([DATE_COL, TICKER_COL, TARGET]).to_pandas()
        source_eras = _era_from_dates(key_frame[DATE_COL])
        dates = pd.to_datetime(key_frame[DATE_COL], format="%Y-%m-%d", errors="raise")
        target = pd.to_numeric(key_frame[TARGET], errors="coerce").to_numpy(dtype=np.float64)
        for era in group_eras:
            positions = np.flatnonzero(source_eras == era)
            era_dates = dates.iloc[positions]
            era_target = target[positions]
            mature = (era_dates <= cutoff).to_numpy() & np.isfinite(era_target) & (era_target >= 0.0) & (era_target <= 1.0)
            if not mature.any():
                continue
            mature_positions = positions[mature]
            keys = key_frame.iloc[mature_positions]
            ids = keys[DATE_COL].astype(str) + ":" + keys[TICKER_COL].astype(str)
            if ids.duplicated().any():
                raise ValueError(f"duplicate source (date,ticker) key in era {era}")
            aligned = benchmark.reindex(ids.astype("string").array)
            matched = aligned[BENCHMARK].notna().to_numpy()
            stats = support.setdefault(era, {"mature_rows": 0, "benchmark_matched_rows": 0})
            stats["mature_rows"] += int(len(mature_positions))
            stats["benchmark_matched_rows"] += int(matched.sum())
            # The official benchmark starts at era 158. Mature pre-benchmark
            # rows remain valid raw training support, but cannot contribute to
            # a benchmark-residual feature ranking and are intentionally
            # excluded from this diagnostic.
            if era not in benchmark_eras:
                continue
            if not matched.all():
                missing_count = int((~matched).sum())
                raise ValueError(f"benchmark misses {missing_count} mature source IDs in era {era}")
            if int(matched.sum()) != int(benchmark_counts[era]):
                raise ValueError(
                    f"exact support row-count mismatch in era {era}: source={int(matched.sum())}, "
                    f"benchmark={int(benchmark_counts[era])}"
                )
            benchmark_era_values = aligned[ERA_COL].to_numpy(dtype=np.float64)
            if not np.array_equal(benchmark_era_values[matched].astype(np.int32), np.full(int(matched.sum()), era, dtype=np.int32)):
                raise ValueError(f"benchmark era mismatch after exact date/ticker join in era {era}")
            exact_positions = mature_positions[matched]
            exact_target = era_target[mature][matched]
            exact_benchmark = aligned.loc[matched, BENCHMARK].to_numpy(dtype=np.float64)
            residual = residualized_rank_target(exact_target, exact_benchmark)
            feature_table = table.select(feature_columns).take(pa.array(exact_positions, type=pa.int64()))
            feature_frame = feature_table.to_pandas()
            feature_values = feature_frame.to_numpy(dtype=np.float64, copy=False)
            rows.append(_fast_per_era_feature_rank_ic(feature_values, residual))
            eras.append(era)
            del feature_frame, feature_values, feature_table, residual
        if group_index % 2 == 0 or group_index == len(group_layout) - 1:
            print(
                json.dumps({
                    "event": "full_mature_group_complete",
                    "group_index": group_index + 1,
                    "group_count": len(group_layout),
                    "source": source_path.name,
                    "row_group": row_group_index,
                    "era_min": group_eras[0],
                    "era_max": group_eras[-1],
                    "eras_scored": len(eras),
                }),
                flush=True,
            )
        del table, key_frame

    if not rows:
        raise ValueError("no mature benchmark-supported eras were found")
    missing_source_eras = sorted(
        int(era) for era in benchmark_eras if int(era) <= cutoff_era and int(era) not in support
    )
    if missing_source_eras:
        raise ValueError(f"benchmark eras through cutoff have no mature raw source support: {missing_source_eras[:10]}")
    for era in benchmark_eras:
        if int(era) <= cutoff_era:
            source_count = support[int(era)]["benchmark_matched_rows"]
            if source_count != int(benchmark_counts[era]):
                raise ValueError(f"final exact support parity failed for era {era}")
    order = np.argsort(eras)
    era_ics = pd.DataFrame(
        [rows[index] for index in order],
        index=pd.Index([eras[index] for index in order], name=ERA_COL),
        columns=feature_columns,
    )
    if era_ics.index.has_duplicates or not era_ics.index.is_monotonic_increasing:
        raise ValueError("computed mature era IC table has duplicate or unordered eras")
    summary = {
        "mature_cutoff": mature_cutoff,
        "benchmark_era_min": benchmark_min,
        "benchmark_era_max": benchmark_max,
        "benchmark_era_count": len(benchmark_eras),
        "selected_era_min": int(era_ics.index.min()),
        "selected_era_max": int(era_ics.index.max()),
        "selected_era_count": len(era_ics),
        "mature_source_rows": int(sum(value["mature_rows"] for value in support.values())),
        "benchmark_matched_rows": int(sum(value["benchmark_matched_rows"] for value in support.values())),
        "benchmark_supported_era_count": int(len(era_ics)),
        "support_by_era": {
            str(era): {
                **counts,
                "benchmark_match_rate": counts["benchmark_matched_rows"] / counts["mature_rows"],
            }
            for era, counts in sorted(support.items())
        },
    }
    return era_ics, summary


def _manifest(
    *,
    kind: str,
    fold: dict[str, Any] | None,
    selection_eras: list[int],
    selected: list[str],
    scores: pd.DataFrame,
    ranking_path: Path,
    contract: dict[str, Any],
    mature_cutoff: str,
) -> dict[str, Any]:
    scored = scores.set_index("feature")
    selected_rows = [
        {
            "feature": feature,
            "mean_ic": float(scored.loc[feature, "mean_ic"]),
            "ic_std": float(scored.loc[feature, "ic_std"]),
            "shrunk_mean_ic": float(scored.loc[feature, "shrunk_mean_ic"]),
            "selection_score": float(scored.loc[feature, "selection_score"]),
            "early_mean_ic": float(scored.loc[feature, "early_mean_ic"]),
            "late_mean_ic": float(scored.loc[feature, "late_mean_ic"]),
        }
        for feature in selected
    ]
    payload: dict[str, Any] = {
        "version": "full-mature-residual-ic-manifest-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        "status": "SHADOW_ONLY" if kind == "final_mature_recipe" else "DIAGNOSTIC_ONLY",
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
        "period_status": "consumed_historical_development_and_validation_diagnostic",
        "fresh_oof_claim": False,
        "target": TARGET,
        "benchmark_column": BENCHMARK,
        "feature_count": len(selected),
        "feature_order": selected,
        "feature_sha256": feature_sha256(selected),
        "selected_features": selected_rows,
        "selection_era_min": int(min(selection_eras)),
        "selection_era_max": int(max(selection_eras)),
        "selection_era_count": len(selection_eras),
        "selection_eras": selection_eras,
        "fit_end_date": mature_cutoff,
        "ranking_path": str(ranking_path.resolve()),
        "ranking_sha256": sha256_file(ranking_path),
        "input_contract": contract,
        "input_contract_sha256": _canonical_sha256(contract),
    }
    if fold is not None:
        payload["fold"] = int(fold["fold"])
        payload["train_era_min"] = int(min(fold["train_eras"]))
        payload["train_era_max"] = int(max(fold["train_eras"]))
        payload["train_era_count"] = len(fold["train_eras"])
        payload["validation_era_min"] = int(min(fold["validation_eras"]))
        payload["validation_era_max"] = int(max(fold["validation_eras"]))
        payload["validation_era_count"] = len(fold["validation_eras"])
        payload["embargo_eras"] = EMBARGO_ERAS
    payload["manifest_sha256"] = _canonical_sha256(payload)
    return payload


def run_selection(
    *,
    train_path: Path = TRAIN_PATH,
    validation_path: Path = VALIDATION_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
    features_json: Path = FEATURES_JSON,
    output_dir: Path = DEFAULT_OUTPUT,
    mature_cutoff: str = MATURE_CUTOFF,
    k_values: tuple[int, ...] = K_VALUES,
) -> dict[str, Any]:
    paths = [Path(path).expanduser().resolve() for path in (train_path, validation_path, benchmark_path, features_json)]
    train_path, validation_path, benchmark_path, features_json = paths
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty research output: {output_dir}")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_columns = _feature_columns(features_json)
    import pyarrow.parquet as pq

    for source_path in (train_path, validation_path):
        schema = set(pq.ParquetFile(source_path).schema.names)
        required = {DATE_COL, TICKER_COL, TARGET, *feature_columns}
        missing = sorted(required - schema)
        if missing:
            raise ValueError(f"{source_path} missing required columns: {missing[:10]}")

    input_hashes = _input_hashes(train_path, validation_path, benchmark_path, features_json)
    era_ics, scan_summary = compute_mature_era_ics(
        source_paths=[train_path, validation_path],
        benchmark_path=benchmark_path,
        feature_columns=feature_columns,
        mature_cutoff=mature_cutoff,
    )
    available_eras = [int(value) for value in era_ics.index]
    max_era = max(available_eras)
    fold_definitions = (
        FOLD_DEFINITIONS[0],
        FOLD_DEFINITIONS[1],
        {**FOLD_DEFINITIONS[2], "validation_end": max_era},
    )
    folds = chronological_folds(available_eras, folds=fold_definitions, embargo=EMBARGO_ERAS)
    manifests_dir, rankings_dir = output_dir / "manifests", output_dir / "rankings"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    rankings_dir.mkdir(parents=True, exist_ok=True)
    contract = {
        **input_hashes,
        "feature_count": len(feature_columns),
        "feature_set": "all_numeric_features_excluding_feature_country",
        "mature_cutoff": mature_cutoff,
        "benchmark_alignment": "exact date:numerai_ticker key using id=date:numerai_ticker; rows outside benchmark key support excluded",
        "selection_method": "per-era Spearman IC of each feature against target rank residualized on benchmark rank; early/late sign stability and abs(mean(IC)/(1+population_std(IC))) ranking",
        "embargo_eras": EMBARGO_ERAS,
        "embargo_convention": "train era max <= validation start - embargo - 1; the 13 era indices immediately preceding validation are excluded",
        "fold_definitions": fold_definitions,
        "selection_eligible": False,
        "production_promotion": False,
    }
    fold_summaries = []
    for fold in folds:
        selection_eras = sorted(set(fold["train_eras"]).intersection(available_eras))
        training_ics = era_ics.loc[selection_eras]
        scores, selections = rank_training_features(training_ics, k_values=k_values)
        ranking_path = rankings_dir / f"fold_{fold['fold']}_training_ic.csv"
        scores.to_csv(ranking_path, index=False, float_format="%.12g")
        manifest_rows = []
        for k, selected in selections.items():
            manifest = _manifest(
                kind="fold_training_selection",
                fold=fold,
                selection_eras=selection_eras,
                selected=selected,
                scores=scores,
                ranking_path=ranking_path,
                contract=contract,
                mature_cutoff=mature_cutoff,
            )
            manifest_path = manifests_dir / f"fold_{fold['fold']}_k{k}.json"
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            manifest_rows.append({
                "k": k,
                "status": manifest["status"] if len(selected) == k else "INSUFFICIENT_STABLE_FEATURES",
                "selected_count": len(selected),
                "manifest_path": str(manifest_path.resolve()),
                "manifest_sha256": manifest["manifest_sha256"],
            })
        fold_summaries.append({
            "fold": fold["fold"],
            "train_era_min": min(fold["train_eras"]),
            "train_era_max": max(fold["train_eras"]),
            "train_era_count": len(fold["train_eras"]),
            "selection_era_min": min(selection_eras),
            "selection_era_max": max(selection_eras),
            "selection_era_count": len(selection_eras),
            "validation_era_min": min(fold["validation_eras"]),
            "validation_era_max": max(fold["validation_eras"]),
            "validation_era_count": len(fold["validation_eras"]),
            "eligible_feature_count": int(scores["eligible"].sum()),
            "manifests": manifest_rows,
        })

    final_selection_eras = available_eras
    final_scores, final_selections = rank_training_features(era_ics, k_values=(FINAL_K,))
    final_ranking_path = rankings_dir / "final_mature_training_ic.csv"
    final_scores.to_csv(final_ranking_path, index=False, float_format="%.12g")
    final_selected = final_selections[FINAL_K]
    if len(final_selected) != FINAL_K:
        raise ValueError(f"full mature selector found only {len(final_selected)} stable features; K={FINAL_K} unavailable")
    final_manifest = _manifest(
        kind="final_mature_recipe",
        fold=None,
        selection_eras=final_selection_eras,
        selected=final_selected,
        scores=final_scores,
        ranking_path=final_ranking_path,
        contract=contract,
        mature_cutoff=mature_cutoff,
    )
    final_manifest_path = manifests_dir / f"final_mature_k{FINAL_K}.json"
    final_manifest_path.write_text(json.dumps(final_manifest, indent=2) + "\n", encoding="utf-8")
    summary = {
        "version": "full-mature-residual-ic-selection-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "selection_complete_shadow_only",
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
        "scan": scan_summary,
        "folds": fold_summaries,
        "final_mature_recipe": {
            "feature_count": len(final_selected),
            "feature_sha256": final_manifest["feature_sha256"],
            "manifest_path": str(final_manifest_path.resolve()),
            "manifest_sha256": final_manifest["manifest_sha256"],
            "fit_end_date": mature_cutoff,
            "fresh_oof_claim": False,
        },
        "input_contract": contract,
        "output_dir": str(output_dir),
    }
    (output_dir / "selection_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    return summary


def recover_selection_summary(
    *,
    output_dir: Path,
    train_path: Path = TRAIN_PATH,
    validation_path: Path = VALIDATION_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
    mature_cutoff: str = MATURE_CUTOFF,
) -> dict[str, Any]:
    """Rebuild the final summary after a post-scan serialization failure.

    The expensive feature IC scan must already have produced the manifests and
    rankings. This command only audits mature source support and reconstructs
    bookkeeping from those immutable artifacts; it never changes a recipe.
    """
    output_dir = Path(output_dir).expanduser().resolve()
    summary_path = output_dir / "selection_summary.json"
    if summary_path.exists():
        raise FileExistsError(f"refusing to overwrite existing summary: {summary_path}")
    final_manifest_path = output_dir / "manifests" / f"final_mature_k{FINAL_K}.json"
    final_manifest = json.loads(final_manifest_path.read_text(encoding="utf-8"))
    if final_manifest.get("status") != "SHADOW_ONLY" or final_manifest.get("selection_eligible") is not False:
        raise ValueError("final manifest is not a shadow-only recipe")
    final_content = dict(final_manifest)
    recorded_hash = final_content.pop("manifest_sha256", None)
    if not recorded_hash or _canonical_sha256(final_content) != recorded_hash:
        raise ValueError("final manifest hash mismatch")
    feature_count = int(final_manifest["feature_count"])
    if feature_count != FINAL_K:
        raise ValueError(f"expected final K={FINAL_K}, got {feature_count}")
    ranking_dir = output_dir / "rankings"
    folds: list[dict[str, Any]] = []
    for fold_index in range(3):
        reference_path = output_dir / "manifests" / f"fold_{fold_index}_k{K_VALUES[0]}.json"
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        ranking_path = ranking_dir / f"fold_{fold_index}_training_ic.csv"
        scores = pd.read_csv(ranking_path)
        manifests = []
        for k in K_VALUES:
            manifest_path = output_dir / "manifests" / f"fold_{fold_index}_k{k}.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifests.append({
                "k": int(k),
                "status": manifest.get("status", "DIAGNOSTIC_ONLY"),
                "selected_count": int(manifest.get("feature_count", 0)),
                "manifest_path": str(manifest_path.resolve()),
                "manifest_sha256": manifest.get("manifest_sha256"),
            })
        folds.append({
            "fold": int(fold_index),
            "train_era_min": int(reference["train_era_min"]),
            "train_era_max": int(reference["train_era_max"]),
            "train_era_count": int(reference["train_era_count"]),
            "selection_era_min": int(reference["selection_era_min"]),
            "selection_era_max": int(reference["selection_era_max"]),
            "selection_era_count": int(reference["selection_era_count"]),
            "validation_era_min": int(reference["validation_era_min"]),
            "validation_era_max": int(reference["validation_era_max"]),
            "validation_era_count": int(reference["validation_era_count"]),
            "eligible_feature_count": int(scores["eligible"].sum()),
            "manifests": manifests,
        })
    scan_summary = compute_mature_support_summary(
        source_paths=[Path(train_path), Path(validation_path)],
        benchmark_path=Path(benchmark_path),
        mature_cutoff=mature_cutoff,
    )
    summary = {
        "version": "full-mature-residual-ic-selection-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "selection_complete_shadow_only_recovered",
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
        "summary_recovered_after_serialization_failure": True,
        "scan": scan_summary,
        "folds": folds,
        "final_mature_recipe": {
            "feature_count": feature_count,
            "feature_sha256": final_manifest["feature_sha256"],
            "manifest_path": str(final_manifest_path.resolve()),
            "manifest_sha256": final_manifest["manifest_sha256"],
            "fit_end_date": mature_cutoff,
            "fresh_oof_claim": False,
        },
        "input_contract": final_manifest["input_contract"],
        "output_dir": str(output_dir),
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "recover-summary"))
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--features-json", type=Path, default=FEATURES_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mature-cutoff", default=MATURE_CUTOFF)
    args = parser.parse_args(argv)
    if args.command == "recover-summary":
        result = recover_selection_summary(
            output_dir=args.output_dir,
            train_path=args.train,
            validation_path=args.validation,
            benchmark_path=args.benchmark,
            mature_cutoff=args.mature_cutoff,
        )
        print(json.dumps(result, indent=2, default=_json_default))
        return 0
    result = run_selection(
        train_path=args.train,
        validation_path=args.validation,
        benchmark_path=args.benchmark,
        features_json=args.features_json,
        output_dir=args.output_dir,
        mature_cutoff=args.mature_cutoff,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
