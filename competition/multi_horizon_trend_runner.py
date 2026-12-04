"""Causal multi-horizon slope ablation for the complete Unity medium universe.

This runner tests one transformation family at a time. It materializes
per-security trailing slopes in bounded feature/date blocks, compares each
lookback against the frozen raw Unity LightGBM control on the existing
chronological OOF folds, and records consumed-period diagnostics only.

It cannot upload, submit, stake, promote a candidate, or change the Champion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.historical_alpha_validation import centered_block_bootstrap_pvalue, holm_adjust
from competition.multi_horizon_alpha_validation import (
    BENCHMARK,
    FEATURE_MANIFEST,
    REPO,
    ROOT,
    SAMPLE,
    SOURCE,
    TARGET,
    _raw_feature_scope,
)
from competition.multi_horizon_universe_runner import _date_filter_value
from competition.scoring import max_drawdown, moving_block_bootstrap_delta, per_era_scores


EXPERIMENT = Path(os.environ.get(
    "NUMERAI_TREND_EXPERIMENT_DIR",
    str(ROOT / "storage/experiments/multi_horizon_alpha_v3_trend_slope_350_20261108"),
)).expanduser().resolve()
HORIZONS = (4, 13, 26, 52, 104)
FEATURE_BLOCK_SIZE = 32
DATES_PER_CHUNK = 32
MODEL_CONFIG = {
    "colsample_bytree": 0.5,
    "deterministic": True,
    "force_col_wise": True,
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_samples": 250,
    "n_estimators": 600,
    "n_jobs": 1,
    "num_leaves": 31,
    "random_state": 20261104,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "subsample": 1.0,
    "verbosity": -1,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bounds(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    codes = pd.factorize(values, sort=False)[0]
    if not len(codes):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1].astype(np.int64)
    return starts, np.r_[starts[1:], len(codes)].astype(np.int64)


try:
    from numba import njit
except ImportError:  # pragma: no cover - environment-specific
    njit = None


if njit is not None:

    @njit(cache=True)
    def _slope_kernel(values, date_days, starts, ends, horizon, min_periods):
        rows, feature_count = values.shape
        output = np.full((rows, feature_count), np.nan, dtype=np.float32)
        span_days = (horizon - 1) * 7
        for group in range(starts.shape[0]):
            start = starts[group]
            end = ends[group]
            first_finite_day = np.full(feature_count, np.iinfo(np.int64).max, dtype=np.int64)
            count = np.zeros(feature_count, dtype=np.int64)
            sum_y = np.zeros(feature_count, dtype=np.float64)
            sum_x = np.zeros(feature_count, dtype=np.float64)
            sum_x2 = np.zeros(feature_count, dtype=np.float64)
            sum_xy = np.zeros(feature_count, dtype=np.float64)
            left = start
            previous_day = date_days[start]

            for index in range(start, end):
                current_day = date_days[index]
                shift = (current_day - previous_day) / 7.0
                cutoff = current_day - span_days
                new_left = left
                while new_left <= index and date_days[new_left] < cutoff:
                    new_left += 1

                for feature in range(feature_count):
                    old_sum_x = sum_x[feature]
                    sum_x[feature] = old_sum_x - shift * count[feature]
                    sum_x2[feature] = (
                        sum_x2[feature]
                        - 2.0 * shift * old_sum_x
                        + shift * shift * count[feature]
                    )
                    sum_xy[feature] -= shift * sum_y[feature]

                    for expired in range(left, new_left):
                        old_value = values[expired, feature]
                        if np.isfinite(old_value):
                            x = (date_days[expired] - current_day) / 7.0
                            count[feature] -= 1
                            sum_y[feature] -= old_value
                            sum_x[feature] -= x
                            sum_x2[feature] -= x * x
                            sum_xy[feature] -= x * old_value

                    value = values[index, feature]
                    if np.isfinite(value):
                        if first_finite_day[feature] == np.iinfo(np.int64).max:
                            first_finite_day[feature] = current_day
                        count[feature] += 1
                        sum_y[feature] += value
                        if (
                            count[feature] >= min_periods
                            and current_day - first_finite_day[feature] >= span_days
                        ):
                            n = count[feature]
                            variance_x = sum_x2[feature] - sum_x[feature] * sum_x[feature] / n
                            covariance_xy = sum_xy[feature] - sum_x[feature] * sum_y[feature] / n
                            if variance_x > 0.0:
                                output[index, feature] = covariance_xy / variance_x

                left = new_left
                previous_day = current_day
        return output

else:  # pragma: no cover
    _slope_kernel = None


def slope_features_for_block(
    frame: pd.DataFrame,
    features: Sequence[str],
    horizon_weeks: int,
    *,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Return one causal slope per feature, measured in feature bins/week."""
    if _slope_kernel is None:
        raise RuntimeError("numba is required for the bounded full-universe slope runner")
    features = list(features)
    horizon = int(horizon_weeks)
    minimum = horizon if min_periods is None else int(min_periods)
    if horizon < 2 or minimum < 2 or minimum > horizon:
        raise ValueError("horizon and min_periods must satisfy 2 <= min_periods <= horizon")
    required = {"numerai_ticker", "date", *features}
    missing = sorted(required.difference(frame.columns))
    if not features or len(set(features)) != len(features) or missing:
        raise ValueError(f"invalid feature block; missing={missing}")
    ordered = frame[["numerai_ticker", "date", *features]].copy()
    ordered["date"] = pd.to_datetime(ordered["date"], utc=True, errors="raise")
    if ordered[["numerai_ticker", "date"]].duplicated().any():
        raise ValueError("source contains duplicate ticker/date keys")
    ordered = ordered.sort_values(["numerai_ticker", "date"], kind="mergesort").reset_index(drop=True)
    starts, ends = _bounds(ordered["numerai_ticker"])
    days = ordered["date"].array.asi8 // 86_400_000_000_000
    values = ordered[features].to_numpy(dtype=np.float64)
    slopes = _slope_kernel(values, days, starts, ends, horizon, minimum)
    output = ordered[["numerai_ticker", "date"]].copy()
    for index, feature in enumerate(features):
        output[f"{feature}__slope_{horizon}w"] = slopes[:, index]
    return output


def _sample_index(sample_path: Path) -> tuple[pd.DataFrame, dict[str, set[str]], pd.DatetimeIndex]:
    sample = pd.read_parquet(sample_path, columns=["id", "date"])
    sample["date"] = pd.to_datetime(sample["date"], utc=True, errors="raise")
    sample["numerai_ticker"] = sample["id"].astype(str).str.split(":", n=1).str[-1]
    if sample[["numerai_ticker", "date"]].duplicated().any():
        raise ValueError("sample has duplicate ticker/date support")
    dates = pd.DatetimeIndex(sample["date"].unique()).sort_values()
    by_date = {date: set(group["numerai_ticker"].astype(str)) for date, group in sample.groupby("date", sort=False)}
    return sample, by_date, dates


def _tile_path(horizon: int, block: int) -> Path:
    return EXPERIMENT / "slope_tiles" / f"{horizon}w" / f"features-{block:04d}.parquet"


def materialize_slope_tiles(horizon: int, *, allow_run: bool = False) -> dict[str, Any]:
    if not allow_run:
        raise PermissionError("slope materialization requires allow_run=True")
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}")
    features = _raw_feature_scope()
    source_pf = pq.ParquetFile(SOURCE)
    source_names = set(source_pf.schema.names)
    if not set(features).issubset(source_names) or "numerai_ticker" not in source_names:
        raise ValueError("Unity historical source does not satisfy the 350-feature contract")
    source_type = source_pf.schema_arrow.field("date").type
    sample, tickers_by_date, dates = _sample_index(SAMPLE)
    output_dir = EXPERIMENT / "slope_tiles" / f"{horizon}w"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for tile in manifest["tiles"]:
            if not Path(tile["path"]).is_file() or sha256_file(tile["path"]) != tile["sha256"]:
                raise ValueError("existing slope tile failed its manifest hash")
        return manifest
    if any(output_dir.iterdir()):
        raise FileExistsError(f"unregistered files already exist under {output_dir}")

    manifest: dict[str, Any] = {
        "version": "multi-horizon-trend-slope-v1",
        "created_utc": _utc_now(),
        "horizon_weeks": horizon,
        "transform": "OLS slope of current and prior Unity feature values over trailing calendar weeks",
        "units": "Unity feature bins per week",
        "source": {"path": str(SOURCE), "sha256": sha256_file(SOURCE)},
        "sample": {"path": str(SAMPLE), "sha256": sha256_file(SAMPLE)},
        "target": TARGET,
        "feature_count": len(features),
        "feature_block_size": FEATURE_BLOCK_SIZE,
        "dates_per_chunk": DATES_PER_CHUNK,
        "point_in_time_rule": "current row and prior rows for the same ticker; calendar-window and observation-count gates apply",
        "period_status": "consumed_development_diagnostic",
        "selection_eligible": False,
        "tiles": [],
        "status": "running",
    }
    expected_rows = len(sample)
    date_chunks = [dates[i : i + DATES_PER_CHUNK] for i in range(0, len(dates), DATES_PER_CHUNK)]
    for block, start in enumerate(range(0, len(features), FEATURE_BLOCK_SIZE)):
        block_features = features[start : start + FEATURE_BLOCK_SIZE]
        path = _tile_path(horizon, block)
        partial = path.with_suffix(".parquet.partial")
        writer: pq.ParquetWriter | None = None
        rows_written = 0
        started = time.perf_counter()
        try:
            for chunk_index, date_chunk in enumerate(date_chunks):
                warmup = date_chunk[0] - pd.Timedelta(weeks=horizon - 1)
                raw = pd.read_parquet(
                    SOURCE,
                    columns=["numerai_ticker", "date", *block_features],
                    filters=[
                        ("date", ">=", _date_filter_value(warmup, source_type)),
                        ("date", "<", _date_filter_value(date_chunk[-1] + pd.Timedelta(days=1), source_type)),
                    ],
                )
                if raw.empty:
                    continue
                transformed = slope_features_for_block(raw, block_features, horizon)
                transformed["date"] = pd.to_datetime(transformed["date"], utc=True, errors="raise")
                selected = transformed[transformed["date"].isin(date_chunk)].copy()
                if not selected.empty:
                    keep = np.zeros(len(selected), dtype=bool)
                    for date, positions in selected.groupby("date", sort=False).indices.items():
                        positions = np.asarray(positions, dtype=np.int64)
                        allowed = tickers_by_date.get(date, set())
                        if allowed:
                            keep[positions] = selected.iloc[positions]["numerai_ticker"].astype(str).isin(allowed).to_numpy()
                    selected = selected.loc[keep].sort_values(["date", "numerai_ticker"], kind="mergesort")
                    selected["date"] = selected["date"].dt.strftime("%Y-%m-%d")
                    table = pa.Table.from_pandas(selected, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
                    elif not table.schema.equals(writer.schema, check_metadata=False):
                        raise RuntimeError("slope tile schema changed between date chunks")
                    writer.write_table(table)
                    rows_written += len(selected)
                print(json.dumps({"event": "slope_tile_chunk", "horizon": horizon, "feature_block": block, "date_chunk": chunk_index, "rows_written": rows_written}), flush=True)
                del raw, transformed, selected
                gc.collect()
        finally:
            if writer is not None:
                writer.close()
        if writer is None or rows_written != expected_rows:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"slope tile {block} support mismatch: {rows_written} != {expected_rows}")
        partial.replace(path)
        tile = {
            "path": str(path),
            "feature_block": block,
            "features": block_features,
            "generated_columns": [f"{feature}__slope_{horizon}w" for feature in block_features],
            "rows": rows_written,
            "sha256": sha256_file(path),
            "elapsed_seconds": time.perf_counter() - started,
        }
        manifest["tiles"].append(tile)
        manifest_path.with_suffix(".partial.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["status"] = "complete"
    manifest["total_runtime_seconds"] = float(sum(tile["elapsed_seconds"] for tile in manifest["tiles"]))
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_path.with_suffix(".partial.json").unlink(missing_ok=True)
    return manifest


def _candidate_name(horizon: int) -> str:
    return f"unity350_slope_{horizon}w"


def assemble_dataset(horizon: int, *, allow_run: bool = False) -> dict[str, Any]:
    if not allow_run:
        raise PermissionError("slope dataset assembly requires allow_run=True")
    name = _candidate_name(horizon)
    output = EXPERIMENT / "datasets" / f"{name}.parquet"
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists():
        if not manifest_path.is_file():
            raise ValueError(f"dataset exists without manifest: {output}")
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    tile_manifest_path = EXPERIMENT / "slope_tiles" / f"{horizon}w" / "manifest.json"
    if not tile_manifest_path.is_file():
        raise FileNotFoundError(f"slope tile manifest missing: {tile_manifest_path}")
    tile_manifest = json.loads(tile_manifest_path.read_text(encoding="utf-8"))
    if tile_manifest.get("status") != "complete":
        raise ValueError("slope tile manifest is incomplete")
    sample = pd.read_parquet(SAMPLE)
    sample["date"] = pd.to_datetime(sample["date"], utc=True, errors="raise").dt.strftime("%Y-%m-%d")
    sample["numerai_ticker"] = sample["id"].astype(str).str.split(":", n=1).str[-1]
    raw_features = _raw_feature_scope()
    generated = [f"{feature}__slope_{horizon}w" for feature in raw_features]
    tiles = [Path(tile["path"]) for tile in tile_manifest["tiles"]]
    dates = sorted(sample["date"].unique().tolist())
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".parquet.partial")
    if partial.exists():
        raise FileExistsError(f"refusing to reuse partial dataset: {partial}")
    writer: pq.ParquetWriter | None = None
    rows_written = 0
    try:
        for offset in range(0, len(dates), DATES_PER_CHUNK):
            date_chunk = dates[offset : offset + DATES_PER_CHUNK]
            raw = sample[sample["date"].isin(date_chunk)].copy()
            for tile_path in tiles:
                tile_columns = pq.ParquetFile(tile_path).schema.names
                selected_columns = [column for column in generated if column in tile_columns]
                tile = pd.read_parquet(
                    tile_path,
                    columns=["numerai_ticker", "date", *selected_columns],
                    filters=[("date", "in", date_chunk)],
                )
                raw = raw.merge(tile, on=["numerai_ticker", "date"], how="left", validate="one_to_one", sort=False)
            if len(raw) != int(sample["date"].isin(date_chunk).sum()):
                raise RuntimeError("slope dataset assembly changed sample support")
            dataset = raw[["id", "date", "era", TARGET, *raw_features, *generated]]
            table = pa.Table.from_pandas(dataset, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
            elif not table.schema.equals(writer.schema, check_metadata=False):
                raise RuntimeError("slope dataset schema changed between date chunks")
            writer.write_table(table)
            rows_written += len(dataset)
            print(json.dumps({"event": "slope_dataset_chunk", "horizon": horizon, "rows_written": rows_written}), flush=True)
            del raw, dataset, table
            gc.collect()
    finally:
        if writer is not None:
            writer.close()
    if writer is None or rows_written != len(sample):
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"slope dataset coverage mismatch: {rows_written} != {len(sample)}")
    partial.replace(output)
    payload = {
        "version": "multi-horizon-trend-slope-dataset-v1",
        "created_utc": _utc_now(),
        "horizon_weeks": horizon,
        "target": TARGET,
        "sample": {"path": str(SAMPLE), "sha256": sha256_file(SAMPLE), "rows": len(sample)},
        "tile_manifest": {"path": str(tile_manifest_path), "sha256": sha256_file(tile_manifest_path)},
        "output": {"path": str(output), "sha256": sha256_file(output), "rows": rows_written},
        "raw_feature_count": len(raw_features),
        "generated_feature_count": len(generated),
        "selection_status": "consumed_development_diagnostic_only",
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _training_config(horizon: int, dataset: Path) -> dict[str, Any]:
    name = _candidate_name(horizon)
    features = _raw_feature_scope()
    return {
        "data": {
            "data_version": "v6.0",
            "feature_set": name,
            "target_col": TARGET,
            "era_col": "era",
            "id_col": "id",
            "full_data_path": str(dataset),
            "benchmark_data_path": str(BENCHMARK),
            "benchmark_model": "lgbm_jupiter_60",
            "embargo_eras": 13,
        },
        "preprocessing": {"nan_missing_all_twos": False, "missing_value": 2.0},
        "model": {"type": "LGBMRegressor", "params": MODEL_CONFIG, "x_groups": ["features"], "excluded_features": []},
        "training": {
            "max_train_samples": 150000,
            "sample_seed": 20261104,
            "cv": {
                "enabled": True,
                "embargo": 13,
                "min_train_size": 100,
                "folds": [
                    {"validation_start": 836, "validation_end": 939},
                    {"validation_start": 940, "validation_end": 1096},
                ],
            },
        },
        "output": {"results_name": name, "baselines_dir": str(REPO / "numerai/agents/baselines")},
        "research_contract": {
            "target": TARGET,
            "family": "trend_momentum",
            "transform": "trailing_ols_slope",
            "input_lookback_weeks": horizon,
            "raw_feature_count": len(features),
            "generated_feature_count": len(features),
            "period_status": "consumed_development_diagnostic",
            "selection_eligible": False,
        },
    }


def run_candidate(horizon: int, *, allow_run: bool = False) -> dict[str, Any]:
    if not allow_run:
        raise PermissionError("slope model training requires allow_run=True")
    name = _candidate_name(horizon)
    dataset = assemble_dataset(horizon, allow_run=True)
    config = _training_config(horizon, Path(dataset["output"]["path"]))
    config_path = EXPERIMENT / "configs" / f"{name}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.path.insert(0, str(REPO / "numerai"))
    sys.path.insert(0, str(ROOT))
    from agents.code.modeling.utils import pipeline as pipeline_module
    from agents.code.modeling.utils.pipeline import run_training

    original = pipeline_module.load_features
    raw = _raw_feature_scope()
    feature_list = [*raw, *(f"{feature}__slope_{horizon}w" for feature in raw)]
    pipeline_module.load_features = lambda _napi, _version, feature_set: feature_list if feature_set == name else original(_napi, _version, feature_set)
    try:
        predictions, result_path = run_training(config_path, output_dir_override=EXPERIMENT)
    finally:
        pipeline_module.load_features = original
    prediction_path = EXPERIMENT / "predictions" / f"{name}.parquet"
    result_output = EXPERIMENT / "results" / f"{name}.json"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    result_output.parent.mkdir(parents=True, exist_ok=True)
    if Path(predictions).resolve() != prediction_path.resolve():
        shutil.copy2(predictions, prediction_path)
    if Path(result_path).resolve() != result_output.resolve():
        shutil.copy2(result_path, result_output)
    return {
        "candidate": name,
        "horizon_weeks": horizon,
        "feature_count": len(feature_list),
        "prediction_path": str(prediction_path),
        "prediction_sha256": sha256_file(prediction_path),
        "result_path": str(result_output),
        "config_path": str(config_path),
    }


def _keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["id", "era"]].astype({"id": "string", "era": "string"}).sort_values(["era", "id"]).reset_index(drop=True)


def _feature_coverage(horizon: int, oof_dates: Sequence[str]) -> dict[str, Any]:
    """Measure generated slope availability on full input and OOF support."""
    manifest_path = EXPERIMENT / "slope_tiles" / f"{horizon}w" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    full_rows = None
    full_finite_cells = 0
    full_total_cells = 0
    full_finite_per_row: np.ndarray | None = None
    oof_rows = None
    oof_finite_cells = 0
    oof_total_cells = 0
    oof_finite_per_row: np.ndarray | None = None
    key_reference: pd.DataFrame | None = None
    feature_count = 0
    for tile in manifest["tiles"]:
        columns = [f"{feature}__slope_{horizon}w" for feature in tile["features"]]
        frame = pd.read_parquet(tile["path"], columns=["date", "numerai_ticker", *columns])
        keys = frame[["date", "numerai_ticker"]].reset_index(drop=True)
        if key_reference is None:
            key_reference = keys
            full_rows = len(frame)
            full_finite_per_row = np.zeros(full_rows, dtype=np.int16)
        elif not keys.equals(key_reference):
            raise ValueError("slope feature tiles have different row order or support")
        mask = np.isfinite(frame[columns].to_numpy(dtype=np.float32))
        full_finite_cells += int(mask.sum())
        full_total_cells += int(mask.size)
        full_finite_per_row += mask.sum(axis=1).astype(np.int16)
        del frame, mask

        oof_frame = pd.read_parquet(
            tile["path"], columns=columns,
            filters=[("date", "in", list(oof_dates))],
        )
        oof_mask = np.isfinite(oof_frame.to_numpy(dtype=np.float32))
        if oof_finite_per_row is None:
            oof_rows = len(oof_frame)
            oof_finite_per_row = np.zeros(oof_rows, dtype=np.int16)
        elif len(oof_frame) != oof_rows:
            raise ValueError("slope feature tiles have different OOF support")
        oof_finite_cells += int(oof_mask.sum())
        oof_total_cells += int(oof_mask.size)
        oof_finite_per_row += oof_mask.sum(axis=1).astype(np.int16)
        feature_count += len(columns)
    if (
        full_rows is None or full_finite_per_row is None or full_total_cells == 0
        or oof_rows is None or oof_finite_per_row is None or oof_total_cells == 0
    ):
        raise ValueError("slope coverage cannot be measured from empty tiles")
    return {
        "full_input": {
            "rows": int(full_rows),
            "cell_coverage": float(full_finite_cells / full_total_cells),
            "rows_with_any_finite": int((full_finite_per_row > 0).sum()),
            "rows_with_any_finite_fraction": float((full_finite_per_row > 0).mean()),
            "rows_with_all_finite": int((full_finite_per_row == feature_count).sum()),
            "rows_with_all_finite_fraction": float((full_finite_per_row == feature_count).mean()),
        },
        "oof": {
            "rows": int(oof_rows),
            "cell_coverage": float(oof_finite_cells / oof_total_cells),
            "rows_with_any_finite": int((oof_finite_per_row > 0).sum()),
            "rows_with_any_finite_fraction": float((oof_finite_per_row > 0).mean()),
            "rows_with_all_finite": int((oof_finite_per_row == feature_count).sum()),
            "rows_with_all_finite_fraction": float((oof_finite_per_row == feature_count).mean()),
        },
        "feature_count": feature_count,
        "tile_manifest_sha256": sha256_file(manifest_path),
    }


def summarize(horizons: Sequence[int] = HORIZONS) -> dict[str, Any]:
    prediction_dir = EXPERIMENT / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = prediction_dir / "raw_control.parquet"
    baseline_source = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107/predictions/raw_control.parquet"
    if not baseline_path.exists():
        shutil.copy2(baseline_source, baseline_path)
    baseline = pd.read_parquet(baseline_path)
    benchmark = pd.read_parquet(BENCHMARK)
    baseline_scores = per_era_scores(baseline, benchmark)
    baseline_keys = _keys(baseline)
    oof_eras = set(baseline["era"].astype(str))
    sample_dates = pd.read_parquet(SAMPLE, columns=["date", "era"])
    sample_dates["date"] = pd.to_datetime(sample_dates["date"], utc=True).dt.strftime("%Y-%m-%d")
    oof_dates = sorted(sample_dates.loc[sample_dates["era"].astype(str).isin(oof_eras), "date"].unique().tolist())
    oof_sample_rows = int(sample_dates["era"].astype(str).isin(oof_eras).sum())
    if oof_sample_rows != len(baseline):
        raise ValueError(f"sample eras do not map one-to-one to baseline OOF rows: {oof_sample_rows} != {len(baseline)}")
    rows: list[dict[str, Any]] = []
    paired: dict[str, pd.Series] = {}
    for horizon in horizons:
        name = _candidate_name(horizon)
        prediction_path = prediction_dir / f"{name}.parquet"
        if not prediction_path.is_file():
            raise FileNotFoundError(f"missing OOF predictions for {name}")
        prediction = pd.read_parquet(prediction_path)
        if not _keys(prediction).equals(baseline_keys):
            raise ValueError(f"{name} does not have exact raw-control OOF support")
        coverage = _feature_coverage(horizon, oof_dates)
        scores = per_era_scores(prediction, benchmark)
        delta = moving_block_bootstrap_delta(scores["bmc"], baseline_scores["bmc"], block_length=13, seed=20261108 + horizon)
        interval = moving_block_bootstrap_delta(scores["bmc"], block_length=13, seed=20261200 + horizon)
        paired[name] = scores["bmc"] - baseline_scores["bmc"].reindex(scores.index)
        per_fold: dict[str, Any] = {}
        for fold, fold_scores in scores.groupby("cv_fold", sort=False):
            base_fold = baseline_scores[baseline_scores["cv_fold"] == fold]
            per_fold[str(fold)] = {
                "eras": int(len(fold_scores)),
                "corr_mean": float(fold_scores["corr"].mean()),
                "bmc_mean": float(fold_scores["bmc"].mean()),
                "delta_vs_raw": float(fold_scores["bmc"].mean() - base_fold["bmc"].mean()),
            }
        rows.append({
            "candidate": name,
            "horizon_weeks": horizon,
            "oof_rows": int(scores["rows"].sum()),
            "oof_eras": int(len(scores)),
            "corr_mean": float(scores["corr"].mean()),
            "bmc_mean": float(scores["bmc"].mean()),
            "bmc_last_200_mean": float(scores["bmc"].tail(200).mean()),
            "avg_corr_with_benchmark": float(scores["spearman_with_benchmark"].mean()),
            "prediction_corr_with_raw": float(prediction["prediction"].corr(baseline["prediction"])),
            "feature_coverage_full_input": coverage,
            "bmc_interval": interval["interval"],
            "paired_delta": delta["mean_delta"],
            "paired_delta_interval": delta["interval"],
            "paired_delta_positive_fraction": delta["bootstrap_positive_fraction"],
            "drawdown": max_drawdown(scores["bmc"]),
            "per_fold": per_fold,
            "prediction_sha256": sha256_file(prediction_path),
        })
    p_values = []
    for row in rows:
        p = centered_block_bootstrap_pvalue(paired[row["candidate"]], block_length=13, seed=20261200 + row["horizon_weeks"])
        row["bootstrap_pvalue"] = p
        p_values.append(p)
    for row, adjusted in zip(rows, holm_adjust(p_values)):
        row["holm_adjusted_pvalue"] = adjusted
    return {
        "version": "multi-horizon-trend-slope-validation-v1",
        "created_utc": _utc_now(),
        "target": TARGET,
        "family": "trend_momentum",
        "transform": "trailing_ols_slope",
        "horizons_weeks": list(HORIZONS),
        "feature_universe": {"raw_numeric_medium": 350, "generated_per_candidate": 350},
        "model": {"type": "LightGBM", "params": MODEL_CONFIG, "seed": MODEL_CONFIG["random_state"]},
        "cv": {"folds": [[836, 939], [940, 1096]], "embargo_eras": 13},
        "baseline_prediction_sha256": sha256_file(baseline_path),
        "baseline": {
            "corr_mean": float(baseline_scores["corr"].mean()),
            "bmc_mean": float(baseline_scores["bmc"].mean()),
            "bmc_last_200_mean": float(baseline_scores["bmc"].tail(200).mean()),
            "avg_corr_with_benchmark": float(baseline_scores["spearman_with_benchmark"].mean()),
            "oof_rows": int(baseline_scores["rows"].sum()),
            "oof_eras": int(len(baseline_scores)),
            "feature_coverage_full_input": None,
        },
        "rows": rows,
        "evaluated_horizons_weeks": list(horizons),
        "oof_support": {"rows": oof_sample_rows, "dates": len(oof_dates), "eras": len(oof_eras)},
        "evidence_scope": "consumed 2019-2023 development diagnostic; no fresh independent test",
        "metric_policy": "BMC is an offline benchmark proxy, never official NMMC",
        "selection_status": "diagnostic_only_no_production_promotion",
    }


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Multi-Horizon Trend Slope Ablation",
        "",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "This tests one causal transformation family across five predefined input lookbacks. Each candidate adds 350 slopes to the same 350 raw Unity numeric features and uses the same target, LightGBM parameters, chronological folds, embargo, benchmark and OOF support. All outcomes use consumed development data.",
        "",
        "| Candidate | CORR | BMC proxy | Last 200 BMC | Delta vs raw | Paired 95% block CI | Holm p | Full/OOF feature-cell; all-row coverage | Prediction corr with raw |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
        f"| raw control | {summary['baseline']['corr_mean']:.6f} | {summary['baseline']['bmc_mean']:.6f} | {summary['baseline']['bmc_last_200_mean']:.6f} | +0.000000 | [0.000000, 0.000000] | n/a | n/a | 1.000000 |",
    ]
    for row in summary["rows"]:
        ci = "[" + ", ".join(f"{x:.6f}" for x in row["paired_delta_interval"]) + "]"
        coverage = row["feature_coverage_full_input"]
        full = coverage["full_input"]
        oof = coverage["oof"]
        coverage_text = f"{full['cell_coverage']:.1%}/{oof['cell_coverage']:.1%} cells; {full['rows_with_all_finite_fraction']:.1%}/{oof['rows_with_all_finite_fraction']:.1%} all-row"
        lines.append(f"| {row['horizon_weeks']}w | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | {row['paired_delta']:+.6f} | {ci} | {row['holm_adjusted_pvalue']:.6f} | {coverage_text} | {row['prediction_corr_with_raw']:.6f} |")
    lines.extend([
        "",
        "## Fold Stability",
        "",
        "| Candidate | Fold | Eras | CORR | BMC proxy | Delta vs raw |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in summary["rows"]:
        for fold, result in row["per_fold"].items():
            lines.append(f"| {row['horizon_weeks']}w | {fold} | {result['eras']} | {result['corr_mean']:.6f} | {result['bmc_mean']:.6f} | {result['delta_vs_raw']:+.6f} |")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "BMC is a public benchmark contribution proxy and is not official NMMC. The intervals and Holm correction account for the declared five-horizon comparisons, but cannot undo prior development reuse or guarantee future performance. No candidate is validated, promoted, uploaded, submitted or staked.",
        "",
        "Slope is measured in Unity feature bins per calendar week. The current observation is included; missing or insufficient history stays missing. The official prediction label remains `target_jupiter_60`.",
    ])
    return "\n".join(lines) + "\n"


def run_all(*, horizons: Sequence[int] = HORIZONS) -> dict[str, Any]:
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    for horizon in horizons:
        tile_manifest = materialize_slope_tiles(int(horizon), allow_run=True)
        print(json.dumps({"event": "tiles_complete", "horizon": horizon, "runtime_seconds": tile_manifest.get("total_runtime_seconds")}), flush=True)
        dataset = assemble_dataset(int(horizon), allow_run=True)
        print(json.dumps({"event": "dataset_complete", "horizon": horizon, "rows": dataset["output"]["rows"], "sha256": dataset["output"]["sha256"]}), flush=True)
        prediction_path = EXPERIMENT / "predictions" / f"{_candidate_name(int(horizon))}.parquet"
        if not prediction_path.exists():
            print(json.dumps({"event": "candidate_start", "horizon": horizon}), flush=True)
            print(json.dumps(run_candidate(int(horizon), allow_run=True), ensure_ascii=False), flush=True)
    summary = summarize(horizons)
    (EXPERIMENT / "multi_horizon_trend_slope_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (EXPERIMENT / "MULTI_HORIZON_TREND_SLOPE_ABLATION.md").write_text(render_report(summary), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["materialize", "assemble", "run", "summarize", "run-all"])
    parser.add_argument("--horizon", type=int, choices=HORIZONS)
    args = parser.parse_args(argv)
    if args.command != "summarize" and args.horizon is None and args.command != "run-all":
        parser.error(f"{args.command} requires --horizon")
    if args.command == "materialize":
        result = materialize_slope_tiles(args.horizon, allow_run=True)
    elif args.command == "assemble":
        result = assemble_dataset(args.horizon, allow_run=True)
    elif args.command == "run":
        result = run_candidate(args.horizon, allow_run=True)
    elif args.command == "summarize":
        selected_horizons = (args.horizon,) if args.horizon is not None else HORIZONS
        result = summarize(selected_horizons)
        (EXPERIMENT / "multi_horizon_trend_slope_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (EXPERIMENT / "MULTI_HORIZON_TREND_SLOPE_ABLATION.md").write_text(render_report(result), encoding="utf-8")
    else:
        result = run_all()
    print(json.dumps({"experiment_dir": str(EXPERIMENT), "result": result if args.command != "run-all" else {"rows": len(result["rows"])}}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
