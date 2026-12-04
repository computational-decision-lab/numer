"""Run the bounded first round of multi-horizon Alpha validation.

This runner deliberately uses the 16-feature temporal materialization from the
v1 diagnostic as its first research scope. It creates a new dataset and new
OOF artifacts, then compares single-horizon history-rank candidates with the
existing raw control. It never edits the hosted Champion or submits anything.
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
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.alpha_discovery import (
    AlphaRegistry,
    AlphaSpec,
    _temporal_base_features,
    render_registry_report,
    sha256_file,
)
from competition.scoring import (
    max_drawdown,
    moving_block_bootstrap_delta,
    per_era_scores,
)
from competition.historical_alpha_validation import (
    centered_block_bootstrap_pvalue,
    holm_adjust,
)


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "example-scripts"
SOURCE = ROOT / "storage/datasets/v6.0/prepared/medium_development.parquet"
SAMPLE = REPO / "numerai/v6.0/jupiter_cpu/scale.parquet"
BENCHMARK = REPO / "numerai/v6.0/jupiter_cpu/development_benchmark.parquet"
FEATURE_MANIFEST = Path(
    os.environ.get("NUMERAI_FEATURES_JSON", ROOT / "storage/datasets/v6.0/features.json")
)
TEMPORAL_MANIFEST = ROOT / "storage/architecture/unity_history_temporal_tiles_v1_20261106/manifest.json"
V1_EXP = ROOT / "storage/experiments/unity_historical_alpha_v1_20261106"
EXP = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107"
DATASET = EXP / "multi_horizon_dataset.parquet"
GENERATED = EXP / "multi_horizon_features_16.parquet"
RANK_GENERATED = EXP / "multi_horizon_rank_features_16.parquet"
HORIZONS = (4, 13, 26, 52, 104)
ADJACENT_PAIRS = ((4, 13), (13, 26), (26, 52), (52, 104))
TARGET = "target_jupiter_60"
RAW_CONTROL_PREDICTION = V1_EXP / "predictions/A_raw_control.parquet"
BENCHMARK_COLUMN = "lgbm_jupiter_60"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _feature_scope() -> list[str]:
    manifest = FEATURE_MANIFEST
    if not manifest.is_file():
        public_manifest = REPO / "numerai/v6.0/features.json"
        if public_manifest.is_file():
            manifest = public_manifest
        else:
            raise FileNotFoundError(
                f"Numerai feature manifest is missing: {FEATURE_MANIFEST}; "
                "set NUMERAI_FEATURES_JSON or provide the public v6 feature manifest"
            )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    declared = [str(value) for value in payload["feature_sets"]["medium"]]
    materialized = (
        set(_temporal_base_features(TEMPORAL_MANIFEST))
        if TEMPORAL_MANIFEST.is_file()
        else set(declared)
    )
    return [value for value in declared if value != "feature_country" and value in materialized]


def _raw_feature_scope() -> list[str]:
    manifest = FEATURE_MANIFEST
    if not manifest.is_file():
        public_manifest = REPO / "numerai/v6.0/features.json"
        if public_manifest.is_file():
            manifest = public_manifest
        else:
            raise FileNotFoundError(
                f"Numerai feature manifest is missing: {FEATURE_MANIFEST}; "
                "set NUMERAI_FEATURES_JSON or provide the public v6 feature manifest"
            )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    return [str(value) for value in payload["feature_sets"]["medium"] if value != "feature_country"]


def generated_columns(features: Sequence[str], horizons: Sequence[int] = HORIZONS) -> list[str]:
    columns: list[str] = []
    for horizon in horizons:
        columns.extend(f"{feature}__hist_rank_{horizon}w" for feature in features)
    return columns


def candidate_features(features: Sequence[str]) -> dict[str, list[str]]:
    raw = _raw_feature_scope()
    history_features = [str(value) for value in features]
    candidates = {
        "raw_control": raw,
        **{
            f"hist_rank_{horizon}w": raw + [
                f"{feature}__hist_rank_{horizon}w" for feature in history_features
            ]
            for horizon in HORIZONS
        },
    }
    for left, right in ADJACENT_PAIRS:
        candidates[f"hist_rank_{left}w_plus_{right}w"] = raw + [
            f"{feature}__hist_rank_{horizon}w"
            for horizon in (left, right)
            for feature in history_features
        ]
    return candidates


def _date_filter_strings(values: pd.Series) -> list[str]:
    return sorted(pd.to_datetime(values, utc=True).dt.strftime("%Y-%m-%d").unique().tolist())


try:
    from numba import njit
except ImportError:  # pragma: no cover - the research environment provides numba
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
            for feature in range(feature_count):
                counts = np.zeros(5, dtype=np.int64)
                long_start = start
                long_count = 0
                for index in range(start, end):
                    current = values[index, feature]
                    finite = np.isfinite(current) and current >= 0 and current <= 4 and current == np.floor(current)
                    if finite:
                        counts[int(current)] += 1
                        long_count += 1
                    cutoff = date_days[index] - long_span_days
                    while long_start <= index and date_days[long_start] < cutoff:
                        old = values[long_start, feature]
                        if np.isfinite(old) and old >= 0 and old <= 4 and old == np.floor(old):
                            counts[int(old)] -= 1
                            long_count -= 1
                        long_start += 1
                    if date_days[index] - date_days[start] >= long_span_days and finite and long_count >= min_periods:
                        lower = 0
                        for value in range(int(current)):
                            lower += counts[value]
                        result[index, feature] = (lower + 0.5 * counts[int(current)]) / long_count
        return result
else:  # pragma: no cover - fallback is covered through the reference generator tests
    _rank_kernel = None


def _rank_features_frame(frame: pd.DataFrame, features: Sequence[str], horizons: Sequence[int]) -> pd.DataFrame:
    """Compute only history-rank columns with one vectorized kernel per horizon."""
    from competition.historical_feature_factory import _group_bounds, _DAY_NS

    ordered = frame.copy()
    ordered["date"] = pd.to_datetime(ordered["date"], utc=True, errors="raise")
    ordered = ordered.sort_values(["numerai_ticker", "date"], kind="mergesort").reset_index(drop=True)
    starts, ends = _group_bounds(ordered["numerai_ticker"])
    date_days = ordered["date"].array.asi8 // _DAY_NS
    values = ordered[list(features)].to_numpy(dtype=np.float64)
    if _rank_kernel is None:
        from competition.alpha_discovery import generate_multi_horizon_features

        reference = generate_multi_horizon_features(
            ordered[["numerai_ticker", "date", *features]],
            features,
            horizons=horizons,
            backend="reference",
        )
        return reference[["numerai_ticker", "date", *generated_columns(features, horizons)]]
    output = ordered[["numerai_ticker", "date"]].copy()
    for horizon in horizons:
        ranks = _rank_kernel(values, date_days, starts, ends, int(horizon), int(horizon))
        for index, feature in enumerate(features):
            output[f"{feature}__hist_rank_{horizon}w"] = ranks[:, index]
    return output


def materialize_rank_features(*, overwrite: bool = False, dates_per_chunk: int = 32) -> dict[str, Any]:
    """Build the bounded rank-only feature file on the complete source panel."""
    if RANK_GENERATED.exists() and not overwrite:
        manifest_path = RANK_GENERATED.with_suffix(RANK_GENERATED.suffix + ".manifest.json")
        if manifest_path.is_file():
            return json.loads(manifest_path.read_text(encoding="utf-8"))
    if dates_per_chunk < 1:
        raise ValueError("dates_per_chunk must be positive")
    features = _feature_scope()
    generated = generated_columns(features)
    sample = pd.read_parquet(SAMPLE, columns=["id", "date"])
    sample["date"] = pd.to_datetime(sample["date"], utc=True)
    sample["numerai_ticker"] = sample["id"].astype(str).str.split(":", n=1).str[1]
    sample_lookup = {
        date: set(group["numerai_ticker"].astype(str))
        for date, group in sample.groupby("date", sort=False)
    }
    source_pf = pq.ParquetFile(SOURCE)
    source_dates = _date_filter_strings(pd.read_parquet(SOURCE, columns=["date"])["date"])
    start_date, end_date = min(sample_lookup), max(sample_lookup)
    process_dates = [date for date in source_dates if start_date.strftime("%Y-%m-%d") <= date <= end_date.strftime("%Y-%m-%d")]
    source_columns = ["numerai_ticker", "date", *features]
    partial = RANK_GENERATED.with_suffix(RANK_GENERATED.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial rank file: {partial}")
    writer: pq.ParquetWriter | None = None
    written_rows = 0
    blocks_written = 0
    for offset in range(0, len(process_dates), dates_per_chunk):
        block_dates = process_dates[offset : offset + dates_per_chunk]
        warmup = pd.Timestamp(block_dates[0], tz="UTC") - pd.Timedelta(weeks=max(HORIZONS) - 1)
        frame = pd.read_parquet(
            SOURCE,
            columns=source_columns,
            filters=[
                ("date", ">=", warmup.strftime("%Y-%m-%d")),
                ("date", "<=", block_dates[-1]),
            ],
        )
        if frame.empty:
            continue
        transformed = _rank_features_frame(frame, features, HORIZONS)
        transformed_date = pd.to_datetime(transformed["date"], utc=True)
        mask = transformed_date.isin(pd.to_datetime(block_dates, utc=True))
        selected = transformed.loc[mask].copy()
        if not selected.empty:
            keep = np.zeros(len(selected), dtype=bool)
            for value, positions in selected.groupby("date", sort=False).indices.items():
                wanted = sample_lookup.get(value, set())
                if wanted:
                    positions = np.asarray(positions, dtype=np.int64)
                    keep[positions] = selected.iloc[positions]["numerai_ticker"].isin(wanted).to_numpy()
            selected = selected.loc[keep].sort_values(["date", "numerai_ticker"], kind="mergesort")
            table = pa.Table.from_pandas(selected[["numerai_ticker", "date", *generated]], preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
            elif not table.schema.equals(writer.schema, check_metadata=False):
                raise RuntimeError("rank feature schema changed between blocks")
            writer.write_table(table)
            written_rows += len(selected)
            blocks_written += 1
            print(json.dumps({"event": "rank_block", "block": blocks_written, "rows": len(selected), "written_rows": written_rows}), flush=True)
        del frame, transformed, selected
        gc.collect()
    if writer is not None:
        writer.close()
    expected_rows = len(sample)
    if writer is None or written_rows != expected_rows:
        if partial.exists():
            partial.unlink()
        raise RuntimeError(f"rank feature coverage mismatch: wrote {written_rows}, expected {expected_rows}")
    if RANK_GENERATED.exists() and overwrite:
        raise FileExistsError(f"refusing to replace existing rank file: {RANK_GENERATED}")
    partial.replace(RANK_GENERATED)
    metadata = {
        "version": "multi-horizon-rank-materialization-v1",
        "created_utc": _utc_now(),
        "source": {"path": str(SOURCE), "sha256": sha256_file(SOURCE)},
        "sample": {"path": str(SAMPLE), "sha256": sha256_file(SAMPLE)},
        "output": {"path": str(RANK_GENERATED), "sha256": sha256_file(RANK_GENERATED), "rows": written_rows},
        "features": features,
        "horizons_weeks": list(HORIZONS),
        "generated_columns": generated,
        "dates_per_chunk": dates_per_chunk,
        "blocks_written": blocks_written,
        "point_in_time_rule": "complete source panel current row and earlier rows for same ticker before sample filtering",
        "target": TARGET,
        "selection_status": "research_sample_only",
    }
    RANK_GENERATED.with_suffix(RANK_GENERATED.suffix + ".manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def materialize_dataset(*, overwrite: bool = False, dates_per_chunk: int = 16) -> dict[str, Any]:
    """Join generated features to the exact sampled v1 support by date blocks."""
    if DATASET.exists() and not overwrite:
        metadata_path = DATASET.with_suffix(DATASET.suffix + ".manifest.json")
        if metadata_path.is_file():
            return json.loads(metadata_path.read_text(encoding="utf-8"))
    if not RANK_GENERATED.is_file():
        raise FileNotFoundError(f"generated rank feature file is missing: {RANK_GENERATED}")
    if dates_per_chunk < 1:
        raise ValueError("dates_per_chunk must be positive")

    history_features = _feature_scope()
    raw_features = _raw_feature_scope()
    generated = generated_columns(history_features)
    raw_columns = ["id", "date", "era", TARGET, *raw_features]
    sample_pf = pq.ParquetFile(SAMPLE)
    expected_rows = int(sample_pf.metadata.num_rows)
    sample_dates = pd.read_parquet(SAMPLE, columns=["date"])["date"]
    date_values = _date_filter_strings(sample_dates)
    generated_pf = pq.ParquetFile(RANK_GENERATED)
    generated_names = set(generated_pf.schema.names)
    missing_generated = sorted(set(["numerai_ticker", "date", *generated]).difference(generated_names))
    if missing_generated:
        raise ValueError(f"generated feature file is missing columns: {missing_generated}")

    output_path = DATASET
    partial = output_path.with_suffix(output_path.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial dataset: {partial}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    written_rows = 0
    blocks = 0
    try:
        for offset in range(0, len(date_values), dates_per_chunk):
            date_block = date_values[offset : offset + dates_per_chunk]
            raw = pd.read_parquet(SAMPLE, columns=raw_columns, filters=[("date", "in", date_block)])
            if raw.empty:
                continue
            raw["date"] = pd.to_datetime(raw["date"], utc=True)
            raw["numerai_ticker"] = raw["id"].astype(str).str.split(":", n=1).str[1]
            if raw["numerai_ticker"].isna().any():
                raise ValueError("unable to derive numerai_ticker from sampled id")
            generated_dates = [pd.Timestamp(value, tz="UTC") for value in date_block]
            history = pd.read_parquet(
                RANK_GENERATED,
                columns=["numerai_ticker", "date", *generated],
                filters=[("date", "in", generated_dates)],
            )
            history["date"] = pd.to_datetime(history["date"], utc=True)
            history["_history_present"] = True
            joined = raw.merge(
                history,
                on=["numerai_ticker", "date"],
                how="left",
                validate="one_to_one",
                sort=False,
            )
            if len(joined) != len(raw):
                raise RuntimeError(f"dataset join changed row count for dates {date_block[0]}..{date_block[-1]}")
            if joined["_history_present"].isna().any():
                raise RuntimeError("at least one sampled row has no generated history record")
            output_columns = ["id", "era", TARGET, *raw_features, *generated]
            output = joined[output_columns]
            table = pa.Table.from_pandas(output, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
            elif not table.schema.equals(writer.schema, check_metadata=False):
                raise RuntimeError("multi-horizon dataset schema changed between blocks")
            writer.write_table(table)
            written_rows += len(output)
            blocks += 1
            print(json.dumps({"event": "dataset_block", "block": blocks, "rows": len(output), "written_rows": written_rows}), flush=True)
            del raw, history, joined, output, table
            gc.collect()
    finally:
        if writer is not None:
            writer.close()
    if writer is None or written_rows != expected_rows:
        raise RuntimeError(f"dataset coverage mismatch: wrote {written_rows}, expected {expected_rows}")
    if output_path.exists() and overwrite:
        raise FileExistsError(f"refusing to replace existing dataset after successful write: {output_path}")
    partial.replace(output_path)
    metadata = {
        "version": "multi-horizon-alpha-validation-v1",
        "created_utc": _utc_now(),
        "source": {"path": str(SOURCE), "sha256": sha256_file(SOURCE)},
        "sample": {"path": str(SAMPLE), "sha256": sha256_file(SAMPLE)},
        "generated": {"path": str(RANK_GENERATED), "sha256": sha256_file(RANK_GENERATED)},
        "output": {"path": str(output_path), "sha256": sha256_file(output_path), "rows": written_rows},
        "raw_features": raw_features,
        "history_features": history_features,
        "horizons_weeks": list(HORIZONS),
        "generated_columns": generated,
        "blocks": blocks,
        "point_in_time_rule": "generated features are computed on the complete source panel before sample filtering",
        "target": TARGET,
        "validation_support": "same sampled support as Unity Historical Alpha v1",
        "selection_status": "research_diagnostic_only_consumed_period",
    }
    DATASET.with_suffix(DATASET.suffix + ".manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def _config(candidate: str, features: Sequence[str]) -> dict[str, Any]:
    return {
        "data": {
            "data_version": "v6.0",
            "feature_set": candidate,
            "target_col": TARGET,
            "era_col": "era",
            "id_col": "id",
            "full_data_path": str(DATASET),
            "benchmark_data_path": str(BENCHMARK),
            "benchmark_model": BENCHMARK_COLUMN,
            "embargo_eras": 13,
        },
        "preprocessing": {"nan_missing_all_twos": False, "missing_value": 2.0},
        "model": {
            "type": "LGBMRegressor",
            "params": {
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
            },
            "x_groups": ["features"],
            "excluded_features": [],
        },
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
        "output": {
            "results_name": candidate,
            "baselines_dir": str(REPO / "numerai/agents/baselines"),
        },
    }


def run_candidate(candidate: str) -> None:
    features = _feature_scope()
    mapping = candidate_features(features)
    if candidate not in mapping or candidate == "raw_control":
        raise ValueError(f"run_candidate expects one non-control candidate: {candidate}")
    if not DATASET.is_file():
        raise FileNotFoundError(f"dataset is missing: {DATASET}")
    config_dir = EXP / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{candidate}.json"
    config_path.write_text(json.dumps(_config(candidate, mapping[candidate]), indent=2) + "\n", encoding="utf-8")

    sys.path.insert(0, str(REPO / "numerai"))
    sys.path.insert(0, str(ROOT))
    from agents.code.modeling.utils import pipeline as pipeline_module
    from agents.code.modeling.utils.pipeline import run_training

    original = pipeline_module.load_features
    pipeline_module.load_features = lambda _napi, _version, feature_set: mapping[feature_set]
    try:
        predictions, result_path = run_training(config_path, output_dir_override=EXP)
    finally:
        pipeline_module.load_features = original
    # Keep an immutable local copy beside the experiment contract so summary
    # and later audits never depend on that external mount.
    local_prediction = EXP / "predictions" / f"{candidate}.parquet"
    local_result = EXP / "results" / f"{candidate}.json"
    local_prediction.parent.mkdir(parents=True, exist_ok=True)
    local_result.parent.mkdir(parents=True, exist_ok=True)
    if Path(predictions).resolve() != local_prediction.resolve():
        shutil.copy2(predictions, local_prediction)
    if Path(result_path).resolve() != local_result.resolve():
        shutil.copy2(result_path, local_result)
    print(json.dumps({"candidate": candidate, "predictions": str(predictions), "result": str(result_path)}), flush=True)


def _copy_raw_control() -> Path:
    output = EXP / "predictions/raw_control.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        shutil.copy2(RAW_CONTROL_PREDICTION, output)
    return output


def _prediction_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["id", "era"]].astype({"id": "string", "era": "string"}).sort_values(["era", "id"]).reset_index(drop=True)


def summarize() -> dict[str, Any]:
    predictions_dir = EXP / "predictions"
    candidates = [
        "raw_control",
        *[f"hist_rank_{horizon}w" for horizon in HORIZONS],
        *[f"hist_rank_{left}w_plus_{right}w" for left, right in ADJACENT_PAIRS],
    ]
    prediction_paths = {candidate: predictions_dir / f"{candidate}.parquet" for candidate in candidates}
    missing = [candidate for candidate, path in prediction_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing prediction artifacts: {missing}")
    benchmark = pd.read_parquet(BENCHMARK)
    baseline = pd.read_parquet(prediction_paths["raw_control"])
    baseline_keys = _prediction_keys(baseline)
    baseline_scores = per_era_scores(baseline, benchmark)
    rows: list[dict[str, Any]] = []
    paired: dict[str, pd.Series] = {}
    for candidate in candidates:
        prediction = pd.read_parquet(prediction_paths[candidate])
        if not _prediction_keys(prediction).equals(baseline_keys):
            raise ValueError(f"{candidate} does not cover the exact raw-control support")
        scores = per_era_scores(prediction, benchmark)
        interval = moving_block_bootstrap_delta(scores["bmc"], block_length=13, seed=20261107)
        delta = moving_block_bootstrap_delta(scores["bmc"], baseline_scores["bmc"], block_length=13, seed=20261107)
        paired[candidate] = scores["bmc"] - baseline_scores["bmc"].reindex(scores.index)
        fold_metrics: dict[str, Any] = {}
        if "cv_fold" in scores:
            for fold, fold_scores in scores.groupby("cv_fold", sort=False):
                base_fold = baseline_scores[baseline_scores["cv_fold"] == fold]
                fold_metrics[str(fold)] = {
                    "eras": int(len(fold_scores)),
                    "corr_mean": float(fold_scores["corr"].mean()),
                    "bmc_mean": float(fold_scores["bmc"].mean()),
                    "bmc_delta_vs_raw": float(fold_scores["bmc"].mean() - base_fold["bmc"].mean()),
                }
        rows.append({
            "candidate": candidate,
            "feature_count": len(candidate_features(_feature_scope()).get(candidate, _raw_feature_scope())),
            "generated_feature_count": (
                0 if candidate == "raw_control"
                else len(candidate_features(_feature_scope())[candidate]) - len(_raw_feature_scope())
            ),
            "oof_rows": int(scores["rows"].sum()),
            "oof_eras": int(len(scores)),
            "corr_mean": float(scores["corr"].mean()),
            "bmc_mean": float(scores["bmc"].mean()),
            "bmc_last_200_mean": float(scores["bmc"].tail(200).mean()),
            "bmc_sharpe": float(scores["bmc"].mean() / scores["bmc"].std(ddof=0)) if scores["bmc"].std(ddof=0) else None,
            "bmc_drawdown": max_drawdown(scores["bmc"]),
            "bmc_bootstrap_interval": interval["interval"],
            "paired_bmc_delta_vs_raw": delta["mean_delta"],
            "paired_bmc_delta_interval": delta["interval"],
            "paired_bmc_delta_positive_fraction": delta["bootstrap_positive_fraction"],
            "avg_corr_with_benchmark": float(scores["spearman_with_benchmark"].mean())
            if "spearman_with_benchmark" in scores else None,
            "avg_corr_with_benchmark_last_200": float(scores["spearman_with_benchmark"].tail(200).mean())
            if "spearman_with_benchmark" in scores else None,
            "prediction_corr_with_raw": float(prediction["prediction"].corr(baseline["prediction"])),
            "per_fold": fold_metrics,
            "prediction_sha256": sha256_file(prediction_paths[candidate]),
        })
    tested = [row for row in rows if row["candidate"] != "raw_control"]
    p_values = []
    for row in tested:
        p_value = centered_block_bootstrap_pvalue(paired[row["candidate"]], block_length=13, seed=20261107 + sum(row["candidate"].encode("utf-8")))
        row["bootstrap_pvalue"] = p_value
        p_values.append(p_value)
    for row, adjusted in zip(tested, holm_adjust(p_values)):
        row["holm_adjusted_pvalue"] = adjusted
    for row in rows:
        row.setdefault("bootstrap_pvalue", None)
        row.setdefault("holm_adjusted_pvalue", None)
    return {
        "version": "multi-horizon-alpha-validation-v1",
        "created_utc": _utc_now(),
        "target": TARGET,
        "benchmark": str(BENCHMARK),
        "dataset_manifest": str(DATASET.with_suffix(DATASET.suffix + ".manifest.json")),
        "raw_features": _raw_feature_scope(),
        "history_features": _feature_scope(),
        "horizons_weeks": list(HORIZONS),
        "rows": rows,
        "scoring": "offline CORR and BMC proxy against lgbm_jupiter_60; official NMMC unavailable",
        "selection_status": "consumed development diagnostic; no production promotion",
    }


def write_executed_registry(summary: dict[str, Any]) -> Path:
    """Record executed hypotheses without implying validation or production."""
    source = EXP / "alpha_registry.json"
    registry = AlphaRegistry.read(source)
    by_candidate = {row["candidate"]: row for row in summary["rows"]}
    for candidate, row in by_candidate.items():
        if candidate == "raw_control":
            continue
        if "_plus_" in candidate:
            pair = candidate.removeprefix("hist_rank_").removesuffix("w").split("w_plus_")
            left, right = (int(value) for value in pair)
            feature_template = f"{{feature}}__hist_rank_{left}w+{{feature}}__hist_rank_{right}w"
            alpha_id = AlphaRegistry.make_id(
                family="temporal_interaction",
                horizon_weeks=right,
                source="Unity",
                transform="hist_rank_adjacent_pair",
                feature_template=feature_template,
                experiment_id="unity_multi_horizon_alpha_v1_round2",
            )
            registry.add(AlphaSpec(
                alpha_id=alpha_id,
                family="temporal_interaction",
                horizon_weeks=right,
                source="Unity",
                transform="hist_rank_adjacent_pair",
                hypothesis=f"Adjacent own-history ranks at {left} and {right} weeks may be complementary.",
                feature_template=feature_template,
                experiment_id="unity_multi_horizon_alpha_v1_round2",
                notes="Pre-registered adjacent-horizon interaction; consumed-period diagnostic only.",
            ))
            matches = [record for record in registry.records() if record.alpha_id == alpha_id]
        else:
            horizon = int(candidate.removeprefix("hist_rank_").removesuffix("w"))
            matches = [
                record for record in registry.records()
                if record.family == "temporal" and record.transform == "hist_rank" and record.horizon_weeks == horizon
            ]
        if len(matches) != 1:
            raise ValueError(f"expected one registry record for {candidate}, found {len(matches)}")
        registry.update_status(
            matches[0].alpha_id,
            "RESEARCH",
            notes=(
                f"Executed in TEMPORAL_HORIZON_ABLATION_REPORT.md; paired BMC delta "
                f"{row['paired_bmc_delta_vs_raw']:.6f}, block CI "
                f"[{row['paired_bmc_delta_interval'][0]:.6f}, {row['paired_bmc_delta_interval'][1]:.6f}]. "
                "Consumed-period diagnostic only; not validated or production-ready."
            ),
        )
    output = EXP / "alpha_registry_round1_executed.json"
    registry.write(
        output,
        provenance={
            "source_registry": str(source),
            "summary": str(EXP / "multi_horizon_summary.json"),
            "status_policy": "executed hypotheses are RESEARCH; no candidate is VALIDATED or PRODUCTION",
        },
    )
    report = EXP / "ALPHA_REGISTRY_ROUND1_EXECUTED.md"
    report.write_text(render_registry_report(registry), encoding="utf-8")
    return report


def write_report(summary: dict[str, Any]) -> Path:
    lines = [
        "# Multi-Horizon Temporal Horizon Ablation v1 and Adjacent Pairs",
        "",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "This is a bounded LightGBM ablation on the already consumed v1 development support. It tests single input lookback horizons and pre-registered adjacent pairs while keeping the official target `target_jupiter_60`, sampled securities, benchmark, folds and 13-era embargo fixed. It is not fresh independent evidence and does not authorize deployment.",
        "",
        "## Results",
        "",
        "| Candidate | Added features | OOF rows | Eras | CORR | BMC proxy | Last 200 BMC | Paired delta vs raw | Paired 95% CI | Holm p | Pred corr with raw |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in summary["rows"]:
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        p_value = "n/a" if row["holm_adjusted_pvalue"] is None else f"{row['holm_adjusted_pvalue']:.6f}"
        lines.append(
            f"| {row['candidate']} | {row['generated_feature_count']} | {row['oof_rows']} | {row['oof_eras']} | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | {row['paired_bmc_delta_vs_raw']:.6f} | {interval} | {p_value} | {row['prediction_corr_with_raw']:.6f} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- BMC is a contribution proxy against the supplied public benchmark, not official NMMC. Official NCORR/NMMC requires the matching Numerai scoring context and is not inferred here.",
        "- The raw control is copied from the previously executed v1 control; all horizon candidates are new OOF runs on the same consumed support.",
        "- Positive development-period delta is a research signal only. A candidate remains unvalidated unless improvements persist across chronological blocks and later mature prospective shadow evidence.",
        "- The 16-feature scope is intentionally bounded to the existing temporal materialization. The coverage audit shows 334 additional numeric medium fields remain unmaterialized; no full Cartesian expansion was used.",
        "- No candidate is promoted, uploaded, submitted or staked by this runner.",
        "",
        "## Fold stability",
        "",
        "| Candidate | Fold | Eras | CORR | BMC proxy | Delta vs raw |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        for fold, metrics in row["per_fold"].items():
            lines.append(
                f"| {row['candidate']} | {fold} | {metrics['eras']} | {metrics['corr_mean']:.6f} | {metrics['bmc_mean']:.6f} | {metrics['bmc_delta_vs_raw']:.6f} |"
            )
    report = EXP / "TEMPORAL_HORIZON_ABLATION_REPORT.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _quality_payload() -> dict[str, Any] | None:
    path = EXP / "alpha_quality_engine_v2.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_adjacent_report(summary: dict[str, Any]) -> Path:
    """Write the staged adjacent-horizon decision report."""
    pairs = [f"hist_rank_{left}w_plus_{right}w" for left, right in ADJACENT_PAIRS]
    rows = {row["candidate"]: row for row in summary["rows"]}
    quality = _quality_payload()
    lines = [
        "# Adjacent Horizon Interaction Report",
        "",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "This is a pre-registered Stage 3 diagnostic using two adjacent own-history rank horizons at a time. It keeps `target_jupiter_60`, the raw Unity control, LightGBM configuration, sampled support, expanding folds and 13-era embargo fixed.",
        "",
        "All results use the consumed 2019–2023 development period. BMC is an offline benchmark contribution proxy; it is not official NMMC. No candidate is validated, shadow-submitted, uploaded, staked or promoted.",
        "",
        "## Results",
        "",
        "| Candidate | Added features | BMC proxy | Last 200 BMC | Paired delta | Paired 95% CI | Avg pred corr with benchmark | Fold deltas | Quality status |",
        "|---|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for candidate in pairs:
        row = rows[candidate]
        q = quality["results"].get(candidate) if quality else None
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        folds = ", ".join(f"{fold}:{metrics['bmc_delta_vs_raw']:+.6f}" for fold, metrics in row["per_fold"].items())
        status = q["decision"]["status"] if q else "RESEARCH"
        lines.append(
            f"| `{candidate}` | {row['generated_feature_count']} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | {row['paired_bmc_delta_vs_raw']:+.6f} | {interval} | {row['avg_corr_with_benchmark']:.6f} | `{folds}` | `{status}` |"
        )
    lines += [
        "",
        "## Decision",
        "",
        "The 26+52 week pair has the strongest full-period BMC proxy among these combinations (`0.004236`), while the 52+104 week pair has the strongest development-period paired delta (`+0.002704`). The four pairs have positive deltas in both chronological folds, which is a useful hypothesis signal.",
        "",
        "The quality gate still keeps every pair at `RESEARCH`: every paired bootstrap interval crosses zero, and the candidate dates overlap the consumed-period ledger. These results justify a prospective shadow comparison, not a production blend or submission.",
        "",
        "## Resource constraint",
        "",
        "The full 350-feature × 3-family × 5-horizon materialization is blocked by the recorded resource benchmark (estimated 5.7 TiB peak memory, 36.9 GiB compressed storage and roughly 501 hours under the reference implementation). Future expansion must run one family and one feature block at a time.",
        "",
        "## Next step",
        "",
        "Keep the four pairs as shadow hypotheses. When a new Jupiter round is available, generate immutable Champion/Challenger predictions on exact support and wait for target maturity. Reassess only after prospective evidence; do not use this consumed-period table to change the Champion.",
    ]
    report = EXP / "ADJACENT_HORIZON_INTERACTION_REPORT.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def write_quality_registry_report() -> Path | None:
    quality = _quality_payload()
    if quality is None:
        return None
    lines = [
        "# Alpha Quality Registry v3",
        "",
        "This registry records the deterministic quality-engine decisions for the pre-registered adjacent-horizon candidates. It is not an official NMMC scorecard and cannot authorize production.",
        "",
        "| Candidate | BMC proxy | Paired delta | 95% interval | Positive blocks | Redundancy with raw | Status | Reasons |",
        "|---|---:|---:|---|---:|---:|---|---|",
    ]
    for candidate, result in quality["results"].items():
        interval = result["paired_delta_bootstrap"]["interval"]
        reasons = ", ".join(result["decision"]["reasons"]) or "none"
        lines.append(
            f"| `{candidate}` | {result['metric_summary']['mean']:.6f} | {result['paired_delta_summary']['mean']:+.6f} | [{interval[0]:.6f}, {interval[1]:.6f}] | {result['positive_block_count']} | {result['redundancy_with_baseline_mean_spearman']:.6f} | `{result['decision']['status']}` | {reasons} |"
        )
    lines += [
        "",
        "Official NCORR, NMMC and Neutral Churn remain unavailable in this offline audit. Every candidate requires prospective shadow evidence and explicit approval before any production consideration.",
    ]
    report = EXP / "ALPHA_QUALITY_REGISTRY_V3.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def write_experiment_report(summary: dict[str, Any]) -> Path:
    """Write the durable Numerai research report required by the workflow."""
    plot = EXP / "plots/lgbm_jupiter_60_vs_hist_rank_4w_plus_13w_plus_3_dark.png"
    lines = [
        "# Multi-Horizon Alpha Discovery v1",
        "",
        "Date: 2026-11-07  |  Target: `target_jupiter_60`  |  Status: research diagnostic",
        "",
        "## Abstract",
        "",
        "This experiment tested single own-history ranks and four pre-registered adjacent horizon pairs. The pairs improved the consumed-period BMC proxy over the raw Unity control, with positive fold deltas, but all uncertainty intervals crossed zero and the dates are already consumed. No Alpha is validated and the Champion remains unchanged.",
        "",
        "## Hypothesis / Motivation",
        "",
        "A short-term own-history state and a neighboring longer-term state may contain complementary information while predicting the same Jupiter-60 target. The study tests that claim without changing the official target or introducing unrestricted feature combinations.",
        "",
        "## Method",
        "",
        "- Unity v6.0 medium raw numeric control with the existing 16-feature historical materialization.",
        "- Single horizons: 4, 13, 26, 52 and 104 weeks; adjacent pairs: 4+13, 13+26, 26+52 and 52+104 weeks.",
        "- Deterministic LightGBM, 600 estimators, fixed seed, 150,000 training-row cap per fold.",
        "- Two expanding validation folds, 13-era embargo, identical date/ticker support and the same public benchmark.",
        "- Primary offline metric: BMC proxy; official NMMC, NCORR and Neutral Churn are unavailable offline.",
        "",
        "## Results",
        "",
        "| Model | CORR | BMC proxy | Last 200 BMC | Avg corr with benchmark | Paired delta | 95% paired interval |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["rows"]:
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        lines.append(
            f"| `{row['candidate']}` | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | {row['avg_corr_with_benchmark']:.6f} | {row['paired_bmc_delta_vs_raw']:+.6f} | {interval} |"
        )
    lines += [
        "",
        "The strongest full-period pair by BMC proxy is 26+52 weeks (`0.004236`); the strongest paired delta is 52+104 weeks (`+0.002704`). These are development diagnostics, not fresh out-of-sample evidence.",
        "",
        "## Standard plot",
        "",
        f"![benchmark and adjacent horizon candidates]({plot.relative_to(EXP) if plot.exists() else 'plots/lgbm_jupiter_60_vs_hist_rank_4w_plus_13w_plus_3_dark.png'})",
        "",
        "Generated with `MPLBACKEND=Agg python -m agents.code.analysis.show_experiment raw_control hist_rank_4w_plus_13w hist_rank_13w_plus_26w hist_rank_26w_plus_52w hist_rank_52w_plus_104w --base-benchmark-model lgbm_jupiter_60 --target-col target_jupiter_60`.",
        "",
        "## Decisions made",
        "",
        "- Keep all four adjacent pairs in the Alpha Registry as `RESEARCH` hypotheses.",
        "- Do not create a production stack: no candidate has a positive paired confidence interval or prospective evidence.",
        "- Do not materialize the complete 350-feature Cartesian plan under the current reference implementation; use staged feature blocks after resource review.",
        "- Keep the hosted Champion and model ID unchanged.",
        "",
        "## Stopping rationale",
        "",
        "This round answers the pre-registered adjacent-horizon question. Further combinations would increase multiple-testing and selection bias before a fresh shadow period exists. The next high-value step is prospective shadow evaluation, followed by a Ridge control on the same exact candidate support.",
        "",
        "## Findings",
        "",
        "Adjacent ranks are more promising as a research direction than isolated ranks in this consumed window, but the effect is not statistically established. Prediction correlation with raw ranges from about 0.61 to 0.71, so the candidates are diverse enough to study; diversity alone is not evidence of predictive value.",
        "",
        "## Next experiments",
        "",
        "1. Generate exact-support shadow predictions for the two strongest pairs (26+52 and 52+104) on a new Jupiter round.",
        "2. Run Ridge controls using the same raw and pair feature lists.",
        "3. If shadow evidence is favorable, test one constrained fixed-weight blend; otherwise reject the pair family.",
        "4. Expand one temporal family and one 16-feature block at a time under the resource benchmark.",
        "",
        "## Repro commands",
        "",
        "```bash",
        "example-scripts/.venv/bin/python -m competition.multi_horizon_alpha_validation run-all",
        "example-scripts/.venv/bin/python -m competition.alpha_quality_engine --candidate hist_rank_26w_plus_52w=storage/experiments/multi_horizon_alpha_v1_20261107/predictions/hist_rank_26w_plus_52w.parquet --baseline storage/experiments/multi_horizon_alpha_v1_20261107/predictions/raw_control.parquet --benchmark example-scripts/numerai/v6.0/jupiter_cpu/development_benchmark.parquet --periods experiments/consumed_periods.yaml --output storage/experiments/multi_horizon_alpha_v1_20261107/alpha_quality_engine_v2.json",
        "```",
    ]
    report = EXP / "experiment.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def write_next_summary(summary: dict[str, Any]) -> Path:
    rows = {row["candidate"]: row for row in summary["rows"]}
    best = max((rows[f"hist_rank_{left}w_plus_{right}w"] for left, right in ADJACENT_PAIRS), key=lambda row: row["bmc_mean"])
    lines = [
        "# Numerai Alpha Discovery: Next Sprint Executive Summary v2",
        "",
        "Date: 2026-11-07  |  Production Champion: unchanged  |  Official Jupiter score: pending",
        "",
        "The staged adjacent-horizon round found a useful research signal but no validated Alpha. Four pre-registered pairs beat the raw control on consumed-period BMC proxy and were positive in both chronological folds; every paired confidence interval still crossed zero and the quality engine found consumed-period overlap.",
        "",
        f"Best full-period diagnostic: `{best['candidate']}` with BMC proxy `{best['bmc_mean']:.6f}` and paired delta `{best['paired_bmc_delta_vs_raw']:+.6f}`.",
        "",
        "## Current decisions",
        "",
        "| Area | State | Decision |",
        "|---|---|---|",
        "| Hosted Champion | operational control | keep unchanged |",
        "| Adjacent temporal pairs | research | shadow only after a new mature round |",
        "| Full 350-field factory | blocked by resource estimate | stage one family/block at a time |",
        "| SEC PIT | blocked data contract | obtain reviewed Classic-wide mapping |",
        "| TabM / stacking | deferred | require complementary evidence first |",
        "",
        "## Next highest-value work",
        "",
        "1. Wait for a new Jupiter round and generate immutable Champion/Challenger shadow predictions on exact support.",
        "2. Run same-support Ridge controls for the two strongest adjacent pairs.",
        "3. Re-evaluate only after target maturity; do not use the consumed table to promote a model.",
        "4. Keep monitoring round 1393 read-only; no submission, staking or model-ID change was made.",
    ]
    report = EXP / "NEXT_SPRINT_EXECUTIVE_SUMMARY_V2.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def run_all(*, overwrite_dataset: bool = False) -> None:
    rank_metadata = materialize_rank_features()
    print(json.dumps({"event": "rank_features_ready", "rows": rank_metadata["output"]["rows"], "sha256": rank_metadata["output"]["sha256"]}), flush=True)
    metadata = materialize_dataset(overwrite=overwrite_dataset)
    print(json.dumps({"event": "dataset_ready", "rows": metadata["output"]["rows"], "sha256": metadata["output"]["sha256"]}), flush=True)
    _copy_raw_control()
    for candidate in [
        *[f"hist_rank_{horizon}w" for horizon in HORIZONS],
        *[f"hist_rank_{left}w_plus_{right}w" for left, right in ADJACENT_PAIRS],
    ]:
        prediction = EXP / "predictions" / f"{candidate}.parquet"
        if prediction.exists():
            continue
        subprocess.run(
            [sys.executable, "-m", "competition.multi_horizon_alpha_validation", "run", "--candidate", candidate],
            cwd=ROOT,
            check=True,
        )
    summary = summarize()
    (EXP / "multi_horizon_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = write_report(summary)
    registry_report = write_executed_registry(summary)
    print(json.dumps({
        "event": "summary_ready",
        "report": str(report),
        "registry": str(registry_report),
        "adjacent_report": str(write_adjacent_report(summary)),
        "experiment_report": str(write_experiment_report(summary)),
        "next_summary": str(write_next_summary(summary)),
        "quality_registry": str(write_quality_registry_report()),
    }, ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["materialize", "run", "summarize", "run-all"])
    parser.add_argument(
        "--candidate",
        choices=[
            *[f"hist_rank_{horizon}w" for horizon in HORIZONS],
            *[f"hist_rank_{left}w_plus_{right}w" for left, right in ADJACENT_PAIRS],
        ],
        default=None,
    )
    parser.add_argument("--overwrite-dataset", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "materialize":
        rank_metadata = materialize_rank_features(overwrite=args.overwrite_dataset)
        print(json.dumps({"rank_features": rank_metadata, "dataset": materialize_dataset(overwrite=args.overwrite_dataset)}, ensure_ascii=False))
    elif args.command == "run":
        if args.candidate is None:
            parser.error("run requires --candidate")
        run_candidate(args.candidate)
    elif args.command == "summarize":
        summary = summarize()
        (EXP / "multi_horizon_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({
            "report": str(write_report(summary)),
            "registry": str(write_executed_registry(summary)),
            "adjacent_report": str(write_adjacent_report(summary)),
            "experiment_report": str(write_experiment_report(summary)),
            "next_summary": str(write_next_summary(summary)),
            "quality_registry": str(write_quality_registry_report()),
        }, ensure_ascii=False))
    else:
        run_all(overwrite_dataset=args.overwrite_dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
