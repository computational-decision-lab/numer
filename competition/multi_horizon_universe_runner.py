"""Resource-bounded full-universe temporal Alpha runner.

The earlier multi-horizon validation runner intentionally used the 16-feature
temporal materialisation.  This module closes that data-path gap without
materialising the full Cartesian feature matrix in memory.  It computes
causal own-history ranks for the complete eligible Unity numeric universe in
feature blocks, retains only the exact research support, and writes immutable
rank tiles with an inspectable progress manifest.

The runner is research-only.  It does not train a model, choose an Alpha,
upload a pickle, submit predictions, stake NMR, or alter the hosted Champion.
Lookback horizons are input windows; the official target remains
``target_jupiter_60``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import re
import resource
import shutil
import tempfile
import time
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.historical_feature_factory import (
    _DAY_NS,
    _date_filter_value,
    _group_bounds,
)
from competition.multi_horizon_feature_factory import eligible_numeric_features


VERSION = "multi-horizon-universe-runner-v1"
TARGET = "target_jupiter_60"
DEFAULT_HORIZONS = (4, 13, 26, 52, 104)
DEFAULT_FEATURE_BLOCK_SIZE = 8
DEFAULT_DATES_PER_CHUNK = 32


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalize_horizons(horizons: Iterable[int]) -> tuple[int, ...]:
    values = tuple(dict.fromkeys(int(value) for value in horizons))
    if not values or any(value < 1 for value in values):
        raise ValueError("horizons must contain positive integers")
    return values


def _rank_columns(features: Sequence[str], horizons: Sequence[int]) -> list[str]:
    return [
        f"{feature}__hist_rank_{horizon}w"
        for horizon in horizons
        for feature in features
    ]


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value * 1024 if value < 10_000_000 else value


try:
    from numba import njit
except ImportError:  # pragma: no cover - optional accelerator
    njit = None


if njit is not None:

    @njit(cache=True)
    def _rank_kernel(values, date_days, starts, ends, long_window, min_periods):
        rows, feature_count = values.shape
        result = np.full((rows, feature_count), np.nan, dtype=np.float64)
        long_span_days = (long_window - 1) * 7
        for group in range(starts.shape[0]):
            start = starts[group]
            end = ends[group]
            counts = np.zeros((feature_count, 5), dtype=np.int64)
            long_counts = np.zeros(feature_count, dtype=np.int64)
            first_finite_days = np.full(feature_count, np.iinfo(np.int64).max, dtype=np.int64)
            long_start = start
            for index in range(start, end):
                cutoff = date_days[index] - long_span_days
                while long_start <= index and date_days[long_start] < cutoff:
                    for feature in range(feature_count):
                        old = values[long_start, feature]
                        if np.isfinite(old) and old >= 0 and old <= 4 and old == np.floor(old):
                            value = int(old)
                            counts[feature, value] -= 1
                            long_counts[feature] -= 1
                    long_start += 1
                for feature in range(feature_count):
                    current = values[index, feature]
                    finite = np.isfinite(current) and current >= 0 and current <= 4 and current == np.floor(current)
                    if not finite:
                        continue
                    if first_finite_days[feature] == np.iinfo(np.int64).max:
                        first_finite_days[feature] = date_days[index]
                    value = int(current)
                    counts[feature, value] += 1
                    long_counts[feature] += 1
                    if (
                        long_counts[feature] < min_periods
                        or date_days[index] - first_finite_days[feature] < long_span_days
                    ):
                        continue
                    lower = 0
                    for bin_index in range(value):
                        lower += counts[feature, bin_index]
                    result[index, feature] = (lower + 0.5 * counts[feature, value]) / long_counts[feature]
        return result

else:  # pragma: no cover - exercised only without numba
    _rank_kernel = None


def rank_features_for_block(
    frame: pd.DataFrame,
    features: Sequence[str],
    horizons: Sequence[int],
) -> pd.DataFrame:
    """Compute causal history ranks for one feature block.

    The input is sorted by ticker/date before the transform.  The current row
    is included in the trailing window, matching the existing Unity history
    contract; no later row can affect an output value.
    """
    features = list(features)
    horizons = _normalize_horizons(horizons)
    required = {"numerai_ticker", "date", *features}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"frame is missing columns: {missing}")
    ordered = frame[["numerai_ticker", "date", *features]].copy()
    ordered["date"] = pd.to_datetime(ordered["date"], utc=True, errors="raise")
    if ordered[["numerai_ticker", "date"]].duplicated().any():
        raise ValueError("frame contains duplicate ticker/date keys")
    ordered = ordered.sort_values(["numerai_ticker", "date"], kind="mergesort").reset_index(drop=True)
    starts, ends = _group_bounds(ordered["numerai_ticker"])
    date_days = ordered["date"].array.asi8 // _DAY_NS
    values = ordered[features].to_numpy(dtype=np.float64)
    finite = np.isfinite(values)
    invalid = finite & ((values < 0) | (values > 4) | (values != np.floor(values)))
    if invalid.any():
        raise ValueError("Unity history rank requires finite values to follow the 0-4 integer contract")
    output = ordered[["numerai_ticker", "date"]].copy()
    for horizon in horizons:
        if _rank_kernel is not None:
            ranks = _rank_kernel(values, date_days, starts, ends, int(horizon), int(horizon))
        else:  # reference fallback for environments without numba
            ranks = np.full(values.shape, np.nan, dtype=np.float64)
            for start, end in zip(starts, ends):
                for index in range(int(start), int(end)):
                    cutoff = date_days[index] - (horizon - 1) * 7
                    window_start = int(np.searchsorted(date_days[start : index + 1], cutoff, side="left")) + int(start)
                    window = values[window_start : index + 1]
                    current = values[index]
                    for feature in range(len(features)):
                        finite = window[:, feature][np.isfinite(window[:, feature])]
                        if len(finite) >= horizon and np.isfinite(current[feature]):
                            ranks[index, feature] = (np.sum(finite < current[feature]) + 0.5 * np.sum(finite == current[feature])) / len(finite)
        for index, feature in enumerate(features):
            output[f"{feature}__hist_rank_{horizon}w"] = ranks[:, index].astype(np.float32)
    return output


@dataclass(frozen=True)
class UniverseRunConfig:
    source_parquet: str
    sample_parquet: str
    feature_manifest: str
    output_dir: str
    feature_set: str = "medium"
    horizons_weeks: tuple[int, ...] = DEFAULT_HORIZONS
    feature_block_size: int = DEFAULT_FEATURE_BLOCK_SIZE
    dates_per_chunk: int = DEFAULT_DATES_PER_CHUNK
    feature_limit: int | None = None
    date_limit: int | None = None

    def __post_init__(self) -> None:
        if self.feature_block_size < 1 or self.dates_per_chunk < 1:
            raise ValueError("feature_block_size and dates_per_chunk must be positive")
        if self.feature_limit is not None and self.feature_limit < 1:
            raise ValueError("feature_limit must be positive")
        if self.date_limit is not None and self.date_limit < 1:
            raise ValueError("date_limit must be positive")
        object.__setattr__(self, "horizons_weeks", _normalize_horizons(self.horizons_weeks))

    def to_payload(self, features: Sequence[str]) -> dict[str, Any]:
        payload = {
            "version": VERSION,
            "source_parquet": self.source_parquet,
            "sample_parquet": self.sample_parquet,
            "feature_manifest": self.feature_manifest,
            "feature_set": self.feature_set,
            "horizons_weeks": list(self.horizons_weeks),
            "feature_block_size": self.feature_block_size,
            "dates_per_chunk": self.dates_per_chunk,
            "feature_limit": self.feature_limit,
            "date_limit": self.date_limit,
            "features": list(features),
            "target": TARGET,
            "point_in_time_rule": "current row and earlier rows for same ticker; ranks computed before sample filtering",
            "selection_status": "research_only",
        }
        return {"created_utc": _utc_now(), **payload, "config_hash": _canonical_hash(payload)}


def resolve_universe(config: UniverseRunConfig) -> dict[str, Any]:
    audit = eligible_numeric_features(
        feature_manifest=config.feature_manifest,
        input_parquet=config.source_parquet,
        feature_set=config.feature_set,
    )
    features = list(audit["eligible_features"])
    if config.feature_limit is not None:
        features = features[: config.feature_limit]
    if not features:
        raise ValueError("resolved feature universe is empty")
    return {
        "audit": audit,
        "features": features,
        "feature_count": len(features),
        "feature_blocks": int(np.ceil(len(features) / config.feature_block_size)),
        "rank_columns": len(_rank_columns(features, config.horizons_weeks)),
    }


def _sample_frame(path: Path, date_limit: int | None) -> pd.DataFrame:
    sample = pd.read_parquet(path, columns=["id", "date"])
    sample["date"] = pd.to_datetime(sample["date"], utc=True, errors="raise")
    sample["numerai_ticker"] = sample["id"].astype(str).str.split(":", n=1).str[1]
    if sample["numerai_ticker"].isna().any():
        raise ValueError("sample ids must contain a numerai_ticker after ':'")
    if sample[["numerai_ticker", "date"]].duplicated().any():
        raise ValueError("sample contains duplicate ticker/date keys")
    dates = pd.DatetimeIndex(sample["date"].unique()).sort_values()
    if date_limit is not None:
        dates = dates[:date_limit]
        sample = sample[sample["date"].isin(dates)].copy()
    return sample.sort_values(["date", "numerai_ticker"], kind="mergesort").reset_index(drop=True)


def _source_dates(path: Path) -> pd.DatetimeIndex:
    raw = pq.read_table(path, columns=["date"]).column("date").unique().to_pylist()
    return pd.DatetimeIndex(pd.to_datetime(raw, utc=True, errors="raise")).normalize().unique().sort_values()


def run_rank_tiles(config: UniverseRunConfig, *, allow_run: bool = False) -> dict[str, Any]:
    """Materialize rank tiles for the exact sample support.

    A run is opt-in because even a bounded feature block can consume material
    disk and CPU.  Existing non-empty output directories are never overwritten.
    """
    if not allow_run:
        raise PermissionError("rank tile execution requires allow_run=True")
    source = Path(config.source_parquet)
    sample_path = Path(config.sample_parquet)
    output = Path(config.output_dir)
    if not source.is_file() or not sample_path.is_file():
        raise FileNotFoundError("source and sample parquet files are required")
    estimate = estimate_rank_run(config)
    if estimate["status"] != "APPROVED_FOR_STAGED_RUN":
        raise RuntimeError(f"resource estimate blocks rank tile run: {estimate['status']}")
    output.mkdir(parents=True, exist_ok=True)
    universe = resolve_universe(config)
    features = universe["features"]
    sample = _sample_frame(sample_path, config.date_limit)
    if sample.empty:
        raise ValueError("sample support is empty")
    sample_dates = pd.DatetimeIndex(sample["date"].unique()).sort_values()
    source_file = pq.ParquetFile(source)
    source_names = set(source_file.schema.names)
    required = {"numerai_ticker", "date", *features}
    missing = sorted(required.difference(source_names))
    if missing:
        raise ValueError(f"source parquet is missing required columns: {missing}")
    source_dates = _source_dates(source)
    missing_sample_dates = sample_dates.difference(source_dates)
    if len(missing_sample_dates):
        raise ValueError(f"sample dates are absent from the history source: {list(missing_sample_dates[:5])}")
    process_dates = sample_dates
    sample_lookup = {
        date: set(group["numerai_ticker"].astype(str))
        for date, group in sample.groupby("date", sort=False)
    }
    source_date_type = source_file.schema_arrow.field("date").type
    partial_path = output / "manifest.partial.json"
    final_path = output / "manifest.json"
    if final_path.exists():
        raise FileExistsError(f"refusing to overwrite completed output manifest: {final_path}")
    source_fingerprint = {"path": str(source), "sha256": sha256_file(source)}
    sample_fingerprint = {"path": str(sample_path), "sha256": sha256_file(sample_path)}
    config_payload = config.to_payload(features)
    if partial_path.exists():
        manifest = json.loads(partial_path.read_text(encoding="utf-8"))
        if manifest.get("config_hash") != config_payload["config_hash"]:
            raise ValueError("existing partial run has a different configuration")
        if manifest.get("source") != source_fingerprint or manifest.get("sample") != sample_fingerprint:
            raise ValueError("existing partial run inputs have changed")
        if manifest.get("status") != "running":
            raise ValueError("existing partial manifest is not resumable")
    elif any(output.iterdir()):
        raise FileExistsError(f"refusing to reuse nonempty output directory without a partial manifest: {output}")
    else:
        manifest = {
            **config_payload,
            "source": source_fingerprint,
            "sample": sample_fingerprint,
            "sample_rows": int(len(sample)),
            "sample_dates": int(len(sample_dates)),
            "source_dates_processed": int(len(process_dates)),
            "tiles": [],
            "resource_estimate": estimate,
            "status": "running",
        }
    partial_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    expected_rows = len(sample)
    completed_tiles = {int(tile["feature_block"]): tile for tile in manifest["tiles"]}
    for block_index, start in enumerate(range(0, len(features), config.feature_block_size)):
        block_features = features[start : start + config.feature_block_size]
        generated = _rank_columns(block_features, config.horizons_weeks)
        tile_path = output / f"features-{block_index:04d}.parquet"
        partial_tile = tile_path.with_suffix(".parquet.partial")
        if block_index in completed_tiles:
            recorded = completed_tiles[block_index]
            if not tile_path.is_file() or sha256_file(tile_path) != recorded.get("sha256"):
                raise ValueError(f"completed feature tile failed its recorded hash: {tile_path}")
            if int(recorded.get("rows", -1)) != expected_rows:
                raise ValueError(f"completed feature tile has the wrong row count: {tile_path}")
            continue
        if tile_path.exists() or partial_tile.exists():
            existing = partial_tile if partial_tile.exists() else tile_path
            raise FileExistsError(f"unregistered tile artifact exists; inspect before continuing: {existing}")
        writer: pq.ParquetWriter | None = None
        written_rows = 0
        started = time.perf_counter()
        try:
            for offset in range(0, len(process_dates), config.dates_per_chunk):
                block_dates = process_dates[offset : offset + config.dates_per_chunk]
                warmup = block_dates[0] - pd.Timedelta(weeks=max(config.horizons_weeks) - 1)
                frame = pd.read_parquet(
                    source,
                    columns=["numerai_ticker", "date", *block_features],
                    filters=[
                        ("date", ">=", _date_filter_value(warmup, source_date_type)),
                        ("date", "<", _date_filter_value(block_dates[-1] + pd.Timedelta(days=1), source_date_type)),
                    ],
                )
                if frame.empty:
                    continue
                transformed = rank_features_for_block(frame, block_features, config.horizons_weeks)
                transformed_date = pd.to_datetime(transformed["date"], utc=True)
                selected = transformed[transformed_date.isin(block_dates)].copy()
                if not selected.empty:
                    keep = np.zeros(len(selected), dtype=bool)
                    for date, positions in selected.groupby("date", sort=False).indices.items():
                        wanted = sample_lookup.get(date, set())
                        positions = np.asarray(positions, dtype=np.int64)
                        if wanted:
                            keep[positions] = selected.iloc[positions]["numerai_ticker"].isin(wanted).to_numpy()
                    selected = selected.loc[keep].sort_values(["date", "numerai_ticker"], kind="mergesort")
                    table = pa.Table.from_pandas(selected[["numerai_ticker", "date", *generated]], preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(partial_tile, table.schema, compression="zstd")
                    elif not table.schema.equals(writer.schema, check_metadata=False):
                        raise RuntimeError("rank tile schema changed between date blocks")
                    writer.write_table(table)
                    written_rows += len(selected)
                print(json.dumps({
                    "event": "rank_tile_block",
                    "feature_block": block_index,
                    "date_block": offset // config.dates_per_chunk,
                    "rows_written": written_rows,
                }), flush=True)
                del frame, transformed, selected
                gc.collect()
        finally:
            if writer is not None:
                writer.close()
        if writer is None or written_rows != expected_rows:
            if partial_tile.exists():
                partial_tile.unlink()
            raise RuntimeError(f"tile coverage mismatch for block {block_index}: wrote {written_rows}, expected {expected_rows}")
        partial_tile.replace(tile_path)
        tile_manifest = {
            "path": str(tile_path),
            "feature_block": block_index,
            "features": block_features,
            "generated_columns": generated,
            "rows": written_rows,
            "sha256": sha256_file(tile_path),
            "elapsed_seconds": time.perf_counter() - started,
            "point_in_time_rule": manifest["point_in_time_rule"],
        }
        manifest["tiles"].append(tile_manifest)
        partial_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["status"] = "complete"
    manifest["output_hash"] = _canonical_hash(manifest["tiles"])
    final_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    return manifest


def assemble_candidate_dataset(
    *,
    sample_parquet: str | Path,
    tile_dir: str | Path,
    output_parquet: str | Path,
    horizons: Sequence[int],
    dates_per_chunk: int = DEFAULT_DATES_PER_CHUNK,
    allow_run: bool = False,
) -> dict[str, Any]:
    """Join rank tiles to the immutable raw sample in bounded date chunks."""
    if not allow_run:
        raise PermissionError("candidate assembly requires allow_run=True")
    if dates_per_chunk < 1:
        raise ValueError("dates_per_chunk must be positive")
    sample_path = Path(sample_parquet)
    tile_root = Path(tile_dir)
    output = Path(output_parquet)
    manifest_path = tile_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"complete tile manifest is missing: {manifest_path}")
    tile_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tile_manifest.get("status") != "complete":
        raise ValueError("tile manifest is not complete")
    horizons = _normalize_horizons(horizons)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite candidate dataset: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    sample = pd.read_parquet(sample_path)
    sample["date"] = pd.to_datetime(sample["date"], utc=True, errors="raise")
    sample["numerai_ticker"] = sample["id"].astype(str).str.split(":", n=1).str[1]
    if sample[["numerai_ticker", "date"]].duplicated().any():
        raise ValueError("sample contains duplicate ticker/date keys")
    raw_columns = [column for column in sample.columns if column != "numerai_ticker"]
    tile_paths = [Path(tile["path"]) for tile in tile_manifest["tiles"]]
    rank_columns: list[str] = []
    for tile in tile_manifest["tiles"]:
        rank_columns.extend(
            column
            for column in tile["generated_columns"]
            if (match := re.search(r"__hist_rank_(\d+)w$", column))
            and int(match.group(1)) in horizons
        )
    if not rank_columns:
        raise ValueError("requested horizons have no columns in tile manifest")
    dates = pd.DatetimeIndex(sample["date"].unique()).sort_values()
    writer: pq.ParquetWriter | None = None
    written_rows = 0
    partial = output.with_suffix(output.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial candidate dataset: {partial}")
    try:
        for offset in range(0, len(dates), dates_per_chunk):
            date_block = dates[offset : offset + dates_per_chunk]
            raw = sample[sample["date"].isin(date_block)].copy()
            for tile_path in tile_paths:
                schema = pq.ParquetFile(tile_path).schema.names
                needed = [column for column in rank_columns if column in schema]
                tile = pd.read_parquet(
                    tile_path,
                    columns=["numerai_ticker", "date", *needed],
                    filters=[("date", "in", list(date_block))],
                )
                tile["date"] = pd.to_datetime(tile["date"], utc=True, errors="raise")
                if tile.empty:
                    continue
                raw = raw.merge(tile, on=["numerai_ticker", "date"], how="left", validate="one_to_one", sort=False)
            if len(raw) != len(sample[sample["date"].isin(date_block)]):
                raise RuntimeError("candidate assembly changed sample row count")
            table = pa.Table.from_pandas(raw.drop(columns=["numerai_ticker"]), preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
            elif not table.schema.equals(writer.schema, check_metadata=False):
                raise RuntimeError("candidate dataset schema changed between date blocks")
            writer.write_table(table)
            written_rows += len(raw)
            del raw, table
            gc.collect()
    finally:
        if writer is not None:
            writer.close()
    if writer is None or written_rows != len(sample):
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"candidate coverage mismatch: wrote {written_rows}, expected {len(sample)}")
    partial.replace(output)
    result = {
        "version": VERSION,
        "created_utc": _utc_now(),
        "sample": {"path": str(sample_path), "sha256": sha256_file(sample_path), "rows": len(sample)},
        "tile_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "output": {"path": str(output), "sha256": sha256_file(output), "rows": written_rows},
        "horizons_weeks": list(horizons),
        "rank_columns": rank_columns,
        "target": TARGET,
        "selection_status": "research_diagnostic_only",
    }
    output.with_suffix(output.suffix + ".manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def estimate_rank_run(
    config: UniverseRunConfig,
    *,
    probe_features: int = 8,
    probe_dates: int = DEFAULT_DATES_PER_CHUNK,
    memory_budget_gb: float = 3.0,
    disk_budget_gb: float = 8.0,
    runtime_budget_hours: float = 4.0,
) -> dict[str, Any]:
    """Measure a bounded rank block and estimate the staged full run."""
    universe = resolve_universe(config)
    all_features = universe["features"]
    probe_features = max(1, min(int(probe_features), len(all_features), config.feature_block_size))
    sample_all = _sample_frame(Path(config.sample_parquet), config.date_limit)
    all_dates = pd.DatetimeIndex(sample_all["date"].unique()).sort_values()
    probe_dates = min(probe_dates, len(all_dates))
    probe_offset = max(0, (len(all_dates) - probe_dates) // 2)
    probe_support = sample_all[sample_all["date"].isin(all_dates[probe_offset : probe_offset + probe_dates])]
    dates = pd.DatetimeIndex(probe_support["date"].unique()).sort_values()
    source = Path(config.source_parquet)
    source_file = pq.ParquetFile(source)
    source_date_type = source_file.schema_arrow.field("date").type
    warmup = dates[0] - pd.Timedelta(weeks=max(config.horizons_weeks) - 1)
    frame = pd.read_parquet(
        source,
        columns=["numerai_ticker", "date", *all_features[:probe_features]],
        filters=[
            ("date", ">=", _date_filter_value(warmup, source_date_type)),
            ("date", "<", _date_filter_value(dates[-1] + pd.Timedelta(days=1), source_date_type)),
        ],
    )
    rank_features_for_block(frame, all_features[:probe_features], config.horizons_weeks)
    gc.collect()
    started = time.perf_counter()
    transformed = rank_features_for_block(frame, all_features[:probe_features], config.horizons_weeks)
    elapsed = time.perf_counter() - started
    probe_rows = len(frame)
    probe_output = transformed[transformed["date"].isin(dates)]
    with tempfile.TemporaryDirectory(prefix="numerai_rank_probe_") as temp_dir:
        probe_path = Path(temp_dir) / "probe.parquet"
        probe_output.to_parquet(probe_path, compression="zstd", index=False)
        probe_bytes = probe_path.stat().st_size
    feature_blocks = int(np.ceil(len(all_features) / config.feature_block_size))
    sample_date_count = int(len(all_dates))
    date_blocks = int(np.ceil(sample_date_count / config.dates_per_chunk))
    probe_date_blocks = max(1, int(np.ceil(len(dates) / config.dates_per_chunk)))
    block_count_scale = feature_blocks / max(1, int(np.ceil(probe_features / config.feature_block_size)))
    date_scale = date_blocks / probe_date_blocks
    estimates = {
        "feature_blocks": feature_blocks,
        "date_blocks": date_blocks,
        "probe_rows_with_warmup": int(probe_rows),
        "probe_output_rows": int(len(probe_output)),
        "probe_elapsed_seconds": elapsed,
        "probe_peak_rss_bytes": _peak_rss_bytes(),
        "probe_compressed_output_bytes": int(probe_bytes),
        "estimated_runtime_seconds": elapsed * block_count_scale * date_scale,
        "estimated_rank_tile_storage_bytes": int(probe_bytes * block_count_scale * date_scale),
        "estimated_peak_rss_bytes": _peak_rss_bytes(),
    }
    available = shutil.disk_usage(Path(config.output_dir).parent if Path(config.output_dir).parent.exists() else Path.cwd()).free
    checks = {
        "memory_within_budget": estimates["estimated_peak_rss_bytes"] <= memory_budget_gb * 1024**3,
        "disk_within_budget": estimates["estimated_rank_tile_storage_bytes"] <= min(disk_budget_gb * 1024**3, available),
        "runtime_within_budget": estimates["estimated_runtime_seconds"] <= runtime_budget_hours * 3600,
    }
    return {
        "version": VERSION,
        "created_utc": _utc_now(),
        "config": config.to_payload(all_features),
        "universe": {"feature_count": len(all_features), "feature_blocks": feature_blocks, "sample_date_count": sample_date_count},
        "probe": {"features": all_features[:probe_features], "dates": [value.date().isoformat() for value in dates]},
        "estimates": estimates,
        "budget": {
            "memory_budget_bytes": int(memory_budget_gb * 1024**3),
            "disk_budget_bytes": int(disk_budget_gb * 1024**3),
            "runtime_budget_seconds": runtime_budget_hours * 3600,
            "available_disk_bytes": int(available),
            **checks,
        },
        "status": "APPROVED_FOR_STAGED_RUN" if all(checks.values()) else "BLOCKED_RESOURCE_BUDGET",
        "decision": "Run one horizon or a bounded feature block and preserve tile manifests before scaling." if not all(checks.values()) else "Proceed with the declared staged run; review each block manifest before assembly.",
    }


def render_estimate_report(payload: dict[str, Any]) -> str:
    estimates = payload["estimates"]
    budget = payload["budget"]
    def gib(value: float) -> str:
        return f"{value / 1024**3:.2f} GiB"
    lines = [
        "# Full Unity Multi-Horizon Rank Runner Resource Estimate",
        "",
        f"Status: `{payload['status']}`",
        "",
        "This is an execution estimate only. It contains no target fitting, Alpha selection, official NMMC, upload or submission.",
        "",
        f"- Universe: `{payload['universe']['feature_count']}` eligible numeric features in `{payload['universe']['feature_blocks']}` blocks.",
        f"- Probe: `{len(payload['probe']['features'])}` features, `{len(payload['probe']['dates'])}` dates, `{estimates['probe_rows_with_warmup']:,}` rows including warmup.",
        "",
        "| Quantity | Estimate | Budget |",
        "|---|---:|---|",
        f"| Peak RSS | {gib(estimates['estimated_peak_rss_bytes'])} | {'PASS' if budget['memory_within_budget'] else 'BLOCK'} |",
        f"| Rank tile storage | {gib(estimates['estimated_rank_tile_storage_bytes'])} | {'PASS' if budget['disk_within_budget'] else 'BLOCK'} |",
        f"| Runtime | {estimates['estimated_runtime_seconds'] / 3600:.2f} hours | {'PASS' if budget['runtime_within_budget'] else 'BLOCK'} |",
        "",
        f"Decision: {payload['decision']}",
        "",
        "All output tiles are research artifacts. A positive offline metric would still require chronological OOF evidence, multiple-testing accounting and prospective shadow maturity before any production decision.",
    ]
    return "\n".join(lines) + "\n"


def _parse_csv(value: str) -> list[int]:
    values = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("value cannot be empty")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["estimate", "run", "assemble"])
    parser.add_argument("--source", type=Path, default=Path("storage/datasets/v6.0/prepared/medium_development.parquet"))
    parser.add_argument("--sample", type=Path, default=Path("example-scripts/numerai/v6.0/jupiter_cpu/scale.parquet"))
    parser.add_argument("--features", type=Path, default=Path("storage/datasets/v6.0/features.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("storage/experiments/multi_horizon_alpha_v1_20261107/full_universe_rank_tiles_v1"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--horizons", type=_parse_csv, default=list(DEFAULT_HORIZONS))
    parser.add_argument("--feature-block-size", type=int, default=DEFAULT_FEATURE_BLOCK_SIZE)
    parser.add_argument("--dates-per-chunk", type=int, default=DEFAULT_DATES_PER_CHUNK)
    parser.add_argument("--feature-limit", type=int)
    parser.add_argument("--date-limit", type=int)
    parser.add_argument("--probe-features", type=int, default=8)
    parser.add_argument("--probe-dates", type=int, default=DEFAULT_DATES_PER_CHUNK)
    parser.add_argument("--allow-run", action="store_true")
    args = parser.parse_args(argv)
    config = UniverseRunConfig(
        source_parquet=str(args.source),
        sample_parquet=str(args.sample),
        feature_manifest=str(args.features),
        output_dir=str(args.output_dir),
        horizons_weeks=tuple(args.horizons),
        feature_block_size=args.feature_block_size,
        dates_per_chunk=args.dates_per_chunk,
        feature_limit=args.feature_limit,
        date_limit=args.date_limit,
    )
    if args.command == "estimate":
        payload = estimate_rank_run(config, probe_features=args.probe_features, probe_dates=args.probe_dates)
        output = args.output or args.output_dir.parent / "FULL_UNIVERSE_RANK_RESOURCE_ESTIMATE_V1.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        output.with_suffix(".md").write_text(render_estimate_report(payload), encoding="utf-8")
        print(json.dumps({"output": str(output), "status": payload["status"]}, ensure_ascii=False))
        return 0
    if args.command == "run":
        payload = run_rank_tiles(config, allow_run=args.allow_run)
        print(json.dumps({"output_dir": str(args.output_dir), "status": payload["status"], "tiles": len(payload["tiles"])}, ensure_ascii=False))
        return 0
    if args.output is None:
        parser.error("assemble requires --output")
    payload = assemble_candidate_dataset(
        sample_parquet=args.sample,
        tile_dir=args.output_dir,
        output_parquet=args.output,
        horizons=args.horizons,
        dates_per_chunk=args.dates_per_chunk,
        allow_run=args.allow_run,
    )
    print(json.dumps(payload["output"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
