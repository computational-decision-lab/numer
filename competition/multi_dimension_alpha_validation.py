"""Run the bounded Trend/Momentum Alpha family on the Unity v6 support.

This is the second research line after the single-horizon history-rank round.
It tests causal short-versus-long trailing mean differences for the 16 Unity
features that already have a verified temporal materialization. The raw control,
folds, embargo, target and benchmark remain identical to the first round.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.alpha_discovery import AlphaRegistry, _temporal_base_features, render_registry_report, sha256_file
from competition.scoring import max_drawdown, moving_block_bootstrap_delta, per_era_scores
from competition.historical_alpha_validation import centered_block_bootstrap_pvalue, holm_adjust
from competition.multi_horizon_alpha_validation import (
    BENCHMARK,
    BENCHMARK_COLUMN,
    EXP as PARENT_EXP,
    FEATURE_MANIFEST,
    HORIZONS,
    REPO,
    ROOT,
    SAMPLE,
    SOURCE,
    TARGET,
    TEMPORAL_MANIFEST,
    _config,
    _date_filter_strings,
    _feature_scope,
    _raw_feature_scope,
)


EXP = PARENT_EXP / "trend_momentum_v1"
GENERATED = EXP / "mean_delta_features_16.parquet"
DATASET = EXP / "mean_delta_dataset.parquet"
RAW_CONTROL_PREDICTION = PARENT_EXP / "predictions/raw_control.parquet"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def generated_columns(features: Sequence[str], horizons: Sequence[int] = HORIZONS) -> list[str]:
    return [
        f"{feature}__mean_delta_{max(1, int(horizon) // 4)}_{int(horizon)}w"
        for horizon in horizons
        for feature in features
    ]


def candidate_features(features: Sequence[str]) -> dict[str, list[str]]:
    raw = _raw_feature_scope()
    history_features = [str(value) for value in features]
    return {
        "raw_control": raw,
        **{
            f"mean_delta_{horizon}w": raw + [
                f"{feature}__mean_delta_{max(1, int(horizon) // 4)}_{int(horizon)}w"
                for feature in history_features
            ]
            for horizon in HORIZONS
        },
    }


try:
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None


if njit is not None:

    @njit(cache=True)
    def _mean_delta_kernel(values, date_days, starts, ends, short_window, long_window, min_periods):
        rows, feature_count = values.shape
        result = np.full((rows, feature_count), np.nan, dtype=np.float64)
        short_span_days = (short_window - 1) * 7
        long_span_days = (long_window - 1) * 7
        short_minimum = short_window if short_window < min_periods else min_periods
        for group in range(starts.shape[0]):
            start = starts[group]
            end = ends[group]
            for feature in range(feature_count):
                short_start = start
                long_start = start
                short_sum = 0.0
                long_sum = 0.0
                short_count = 0
                long_count = 0
                for index in range(start, end):
                    current = values[index, feature]
                    finite = np.isfinite(current)
                    if finite:
                        short_sum += current
                        long_sum += current
                        short_count += 1
                        long_count += 1
                    short_cutoff = date_days[index] - short_span_days
                    while short_start <= index and date_days[short_start] < short_cutoff:
                        old = values[short_start, feature]
                        if np.isfinite(old):
                            short_sum -= old
                            short_count -= 1
                        short_start += 1
                    long_cutoff = date_days[index] - long_span_days
                    while long_start <= index and date_days[long_start] < long_cutoff:
                        old = values[long_start, feature]
                        if np.isfinite(old):
                            long_sum -= old
                            long_count -= 1
                        long_start += 1
                    mature = date_days[index] - date_days[start] >= long_span_days
                    if mature and finite and long_count >= min_periods and short_count >= short_minimum:
                        result[index, feature] = short_sum / short_count - long_sum / long_count
        return result
else:  # pragma: no cover
    _mean_delta_kernel = None


def _mean_delta_features_frame(frame: pd.DataFrame, features: Sequence[str], horizons: Sequence[int]) -> pd.DataFrame:
    from competition.historical_feature_factory import _DAY_NS, _group_bounds

    ordered = frame.copy()
    ordered["date"] = pd.to_datetime(ordered["date"], utc=True, errors="raise")
    ordered = ordered.sort_values(["numerai_ticker", "date"], kind="mergesort").reset_index(drop=True)
    starts, ends = _group_bounds(ordered["numerai_ticker"])
    date_days = ordered["date"].array.asi8 // _DAY_NS
    values = ordered[list(features)].to_numpy(dtype=np.float64)
    if _mean_delta_kernel is None:
        from competition.alpha_discovery import generate_multi_horizon_features

        reference = generate_multi_horizon_features(
            ordered[["numerai_ticker", "date", *features]], features, horizons=horizons, backend="reference"
        )
        return reference[["numerai_ticker", "date", *generated_columns(features, horizons)]]
    output = ordered[["numerai_ticker", "date"]].copy()
    for horizon in horizons:
        short = max(1, int(horizon) // 4)
        values_out = _mean_delta_kernel(values, date_days, starts, ends, short, int(horizon), int(horizon))
        for index, feature in enumerate(features):
            output[f"{feature}__mean_delta_{short}_{int(horizon)}w"] = values_out[:, index]
    return output


def materialize_mean_delta(*, overwrite: bool = False, dates_per_chunk: int = 32) -> dict[str, Any]:
    if GENERATED.exists() and not overwrite:
        manifest_path = GENERATED.with_suffix(GENERATED.suffix + ".manifest.json")
        if manifest_path.is_file():
            return json.loads(manifest_path.read_text(encoding="utf-8"))
    if dates_per_chunk < 1:
        raise ValueError("dates_per_chunk must be positive")
    EXP.mkdir(parents=True, exist_ok=True)
    features = _feature_scope()
    generated = generated_columns(features)
    sample = pd.read_parquet(SAMPLE, columns=["id", "date"])
    sample["date"] = pd.to_datetime(sample["date"], utc=True)
    sample["numerai_ticker"] = sample["id"].astype(str).str.split(":", n=1).str[1]
    sample_lookup = {date: set(group["numerai_ticker"].astype(str)) for date, group in sample.groupby("date", sort=False)}
    source_dates = _date_filter_strings(pd.read_parquet(SOURCE, columns=["date"])["date"])
    start_date, end_date = min(sample_lookup), max(sample_lookup)
    process_dates = [d for d in source_dates if start_date.strftime("%Y-%m-%d") <= d <= end_date.strftime("%Y-%m-%d")]
    source_columns = ["numerai_ticker", "date", *features]
    partial = GENERATED.with_suffix(GENERATED.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial file: {partial}")
    writer: pq.ParquetWriter | None = None
    written_rows = 0
    blocks_written = 0
    for offset in range(0, len(process_dates), dates_per_chunk):
        block_dates = process_dates[offset : offset + dates_per_chunk]
        warmup = pd.Timestamp(block_dates[0], tz="UTC") - pd.Timedelta(weeks=max(HORIZONS) - 1)
        frame = pd.read_parquet(
            SOURCE,
            columns=source_columns,
            filters=[("date", ">=", warmup.strftime("%Y-%m-%d")), ("date", "<=", block_dates[-1])],
        )
        if frame.empty:
            continue
        transformed = _mean_delta_features_frame(frame, features, HORIZONS)
        dates = pd.to_datetime(transformed["date"], utc=True)
        selected = transformed.loc[dates.isin(pd.to_datetime(block_dates, utc=True))].copy()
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
                raise RuntimeError("mean-delta schema changed between blocks")
            writer.write_table(table)
            written_rows += len(selected)
            blocks_written += 1
            print(json.dumps({"event": "mean_delta_block", "block": blocks_written, "rows": len(selected), "written_rows": written_rows}), flush=True)
        del frame, transformed, selected
        gc.collect()
    if writer is not None:
        writer.close()
    if writer is None or written_rows != len(sample):
        if partial.exists():
            partial.unlink()
        raise RuntimeError(f"mean-delta coverage mismatch: wrote {written_rows}, expected {len(sample)}")
    if GENERATED.exists() and overwrite:
        raise FileExistsError(f"refusing to replace existing generated file: {GENERATED}")
    partial.replace(GENERATED)
    metadata = {
        "version": "trend-momentum-mean-delta-v1",
        "created_utc": _utc_now(),
        "source": {"path": str(SOURCE), "sha256": sha256_file(SOURCE)},
        "sample": {"path": str(SAMPLE), "sha256": sha256_file(SAMPLE)},
        "output": {"path": str(GENERATED), "sha256": sha256_file(GENERATED), "rows": written_rows},
        "history_features": features,
        "horizons_weeks": list(HORIZONS),
        "generated_columns": generated,
        "dates_per_chunk": dates_per_chunk,
        "blocks_written": blocks_written,
        "point_in_time_rule": "complete source panel current row and earlier rows for same ticker before sample filtering",
        "target": TARGET,
        "selection_status": "research_sample_only",
    }
    GENERATED.with_suffix(GENERATED.suffix + ".manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def materialize_dataset(*, overwrite: bool = False, dates_per_chunk: int = 16) -> dict[str, Any]:
    if DATASET.exists() and not overwrite:
        manifest_path = DATASET.with_suffix(DATASET.suffix + ".manifest.json")
        if manifest_path.is_file():
            return json.loads(manifest_path.read_text(encoding="utf-8"))
    if not GENERATED.is_file():
        raise FileNotFoundError(f"generated file is missing: {GENERATED}")
    raw_features = _raw_feature_scope()
    history_features = _feature_scope()
    generated = generated_columns(history_features)
    raw_columns = ["id", "date", "era", TARGET, *raw_features]
    sample_pf = pq.ParquetFile(SAMPLE)
    date_values = _date_filter_strings(pd.read_parquet(SAMPLE, columns=["date"])["date"])
    generated_pf = pq.ParquetFile(GENERATED)
    missing = sorted(set(["numerai_ticker", "date", *generated]).difference(generated_pf.schema.names))
    if missing:
        raise ValueError(f"generated file missing columns: {missing}")
    partial = DATASET.with_suffix(DATASET.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial dataset: {partial}")
    writer: pq.ParquetWriter | None = None
    written_rows = 0
    blocks = 0
    for offset in range(0, len(date_values), dates_per_chunk):
        date_block = date_values[offset : offset + dates_per_chunk]
        raw = pd.read_parquet(SAMPLE, columns=raw_columns, filters=[("date", "in", date_block)])
        raw["date"] = pd.to_datetime(raw["date"], utc=True)
        raw["numerai_ticker"] = raw["id"].astype(str).str.split(":", n=1).str[1]
        generated_dates = [pd.Timestamp(value, tz="UTC") for value in date_block]
        history = pd.read_parquet(GENERATED, columns=["numerai_ticker", "date", *generated], filters=[("date", "in", generated_dates)])
        history["date"] = pd.to_datetime(history["date"], utc=True)
        history["_history_present"] = True
        joined = raw.merge(history, on=["numerai_ticker", "date"], how="left", validate="one_to_one", sort=False)
        if len(joined) != len(raw) or joined["_history_present"].isna().any():
            raise RuntimeError(f"mean-delta dataset support mismatch for block {date_block[0]}")
        output = joined[["id", "era", TARGET, *raw_features, *generated]]
        table = pa.Table.from_pandas(output, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
        elif not table.schema.equals(writer.schema, check_metadata=False):
            raise RuntimeError("mean-delta dataset schema changed between blocks")
        writer.write_table(table)
        written_rows += len(output)
        blocks += 1
        del raw, history, joined, output, table
        gc.collect()
    if writer is not None:
        writer.close()
    if writer is None or written_rows != int(sample_pf.metadata.num_rows):
        raise RuntimeError(f"mean-delta dataset coverage mismatch: wrote {written_rows}, expected {sample_pf.metadata.num_rows}")
    if DATASET.exists() and overwrite:
        raise FileExistsError(f"refusing to replace existing dataset: {DATASET}")
    partial.replace(DATASET)
    metadata = {
        "version": "trend-momentum-validation-v1",
        "created_utc": _utc_now(),
        "source": {"path": str(SOURCE), "sha256": sha256_file(SOURCE)},
        "sample": {"path": str(SAMPLE), "sha256": sha256_file(SAMPLE)},
        "generated": {"path": str(GENERATED), "sha256": sha256_file(GENERATED)},
        "output": {"path": str(DATASET), "sha256": sha256_file(DATASET), "rows": written_rows},
        "raw_features": raw_features,
        "history_features": history_features,
        "generated_columns": generated,
        "blocks": blocks,
        "target": TARGET,
        "validation_support": "same sampled support as Unity Historical Alpha v1",
        "selection_status": "research_diagnostic_only_consumed_period",
    }
    DATASET.with_suffix(DATASET.suffix + ".manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def run_candidate(candidate: str) -> None:
    features = _feature_scope()
    mapping = candidate_features(features)
    if candidate not in mapping or candidate == "raw_control":
        raise ValueError(f"candidate must be a non-control mean-delta candidate: {candidate}")
    config = _config(candidate, mapping[candidate])
    config["data"]["full_data_path"] = str(DATASET)
    config_dir = EXP / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{candidate}.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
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
    print(json.dumps({"candidate": candidate, "predictions": str(predictions), "result": str(result_path)}), flush=True)


def _copy_raw_control() -> None:
    output = EXP / "predictions/raw_control.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        shutil.copy2(RAW_CONTROL_PREDICTION, output)


def _keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["id", "era"]].astype({"id": "string", "era": "string"}).sort_values(["era", "id"]).reset_index(drop=True)


def summarize() -> dict[str, Any]:
    candidates = ["raw_control", *[f"mean_delta_{horizon}w" for horizon in HORIZONS]]
    paths = {candidate: EXP / "predictions" / f"{candidate}.parquet" for candidate in candidates}
    missing = [candidate for candidate, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing prediction artifacts: {missing}")
    benchmark = pd.read_parquet(BENCHMARK)
    baseline = pd.read_parquet(paths["raw_control"])
    baseline_scores = per_era_scores(baseline, benchmark)
    baseline_keys = _keys(baseline)
    rows: list[dict[str, Any]] = []
    paired: dict[str, pd.Series] = {}
    for candidate in candidates:
        prediction = pd.read_parquet(paths[candidate])
        if not _keys(prediction).equals(baseline_keys):
            raise ValueError(f"{candidate} does not cover the exact raw-control support")
        scores = per_era_scores(prediction, benchmark)
        interval = moving_block_bootstrap_delta(scores["bmc"], block_length=13, seed=20261108)
        delta = moving_block_bootstrap_delta(scores["bmc"], baseline_scores["bmc"], block_length=13, seed=20261108)
        paired[candidate] = scores["bmc"] - baseline_scores["bmc"].reindex(scores.index)
        fold_metrics: dict[str, Any] = {}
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
            "generated_feature_count": 0 if candidate == "raw_control" else len(_feature_scope()),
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
            "prediction_corr_with_raw": float(prediction["prediction"].corr(baseline["prediction"])),
            "per_fold": fold_metrics,
            "prediction_sha256": sha256_file(paths[candidate]),
        })
    tested = [row for row in rows if row["candidate"] != "raw_control"]
    p_values = []
    for row in tested:
        p_value = centered_block_bootstrap_pvalue(paired[row["candidate"]], block_length=13, seed=20261108 + sum(row["candidate"].encode("utf-8")))
        row["bootstrap_pvalue"] = p_value
        p_values.append(p_value)
    for row, adjusted in zip(tested, holm_adjust(p_values)):
        row["holm_adjusted_pvalue"] = adjusted
    for row in rows:
        row.setdefault("bootstrap_pvalue", None)
        row.setdefault("holm_adjusted_pvalue", None)
    return {
        "version": "trend-momentum-validation-v1",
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


def write_report(summary: dict[str, Any]) -> Path:
    lines = [
        "# Trend and Momentum Alpha Ablation v1",
        "",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "This is a consumed-period LightGBM ablation of causal short-versus-long trailing mean differences. It keeps the official Jupiter-60 target, raw 350-feature control, sampled support, chronological folds and 13-era embargo fixed. It is not independent confirmation and does not authorize deployment.",
        "",
        "## Results",
        "",
        "| Candidate | Added features | CORR | BMC proxy | Last 200 BMC | Paired delta vs raw | Paired 95% CI | Holm p | Pred corr with raw |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in summary["rows"]:
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        p_value = "n/a" if row["holm_adjusted_pvalue"] is None else f"{row['holm_adjusted_pvalue']:.6f}"
        lines.append(f"| {row['candidate']} | {row['generated_feature_count']} | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | {row['paired_bmc_delta_vs_raw']:.6f} | {interval} | {p_value} | {row['prediction_corr_with_raw']:.6f} |")
    lines += [
        "",
        "## Fold stability",
        "",
        "| Candidate | Fold | Eras | CORR | BMC proxy | Delta vs raw |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        for fold, metrics in row["per_fold"].items():
            lines.append(f"| {row['candidate']} | {fold} | {metrics['eras']} | {metrics['corr_mean']:.6f} | {metrics['bmc_mean']:.6f} | {metrics['bmc_delta_vs_raw']:.6f} |")
    lines += [
        "",
        "## Interpretation policy",
        "",
        "- `mean_delta` is a feature trend proxy, not stock-price momentum.",
        "- BMC is an offline benchmark contribution proxy, not official NMMC.",
        "- Every candidate remains a consumed-period diagnostic until a genuinely new mature period confirms it.",
        "- No candidate is promoted, uploaded, submitted or staked.",
    ]
    report = EXP / "MULTI_DIMENSIONAL_ALPHA_REPORT.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def write_registry(summary: dict[str, Any]) -> Path:
    source = PARENT_EXP / "alpha_registry.json"
    registry = AlphaRegistry.read(source)
    for row in summary["rows"]:
        if row["candidate"] == "raw_control":
            continue
        horizon = int(row["candidate"].removeprefix("mean_delta_").removesuffix("w"))
        matches = [record for record in registry.records() if record.family == "trend_momentum" and record.transform == "mean_delta" and record.horizon_weeks == horizon]
        if len(matches) != 1:
            raise ValueError(f"expected one registry entry for {row['candidate']}")
        registry.update_status(matches[0].alpha_id, "RESEARCH", notes=f"Executed in MULTI_DIMENSIONAL_ALPHA_REPORT.md; paired BMC delta {row['paired_bmc_delta_vs_raw']:.6f}, CI [{row['paired_bmc_delta_interval'][0]:.6f}, {row['paired_bmc_delta_interval'][1]:.6f}]. Consumed-period diagnostic only.")
    output = EXP / "alpha_registry_trend_executed.json"
    registry.write(output, provenance={"source_registry": str(source), "summary": str(EXP / "multi_dimensional_summary.json"), "status_policy": "mean-delta hypotheses are RESEARCH; no validation or production authorization"})
    report = EXP / "ALPHA_REGISTRY_TREND_EXECUTED.md"
    report.write_text(render_registry_report(registry), encoding="utf-8")
    return report


def run_all() -> None:
    generated = materialize_mean_delta()
    print(json.dumps({"event": "mean_delta_ready", "rows": generated["output"]["rows"], "sha256": generated["output"]["sha256"]}), flush=True)
    dataset = materialize_dataset()
    print(json.dumps({"event": "dataset_ready", "rows": dataset["output"]["rows"], "sha256": dataset["output"]["sha256"]}), flush=True)
    _copy_raw_control()
    for candidate in [f"mean_delta_{horizon}w" for horizon in HORIZONS]:
        if (EXP / "predictions" / f"{candidate}.parquet").exists():
            continue
        subprocess.run([sys.executable, "-m", "competition.multi_dimension_alpha_validation", "run", "--candidate", candidate], cwd=ROOT, check=True)
    summary = summarize()
    (EXP / "multi_dimensional_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "summary_ready", "report": str(write_report(summary)), "registry": str(write_registry(summary))}, ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["materialize", "run", "summarize", "run-all"])
    parser.add_argument("--candidate", choices=[f"mean_delta_{horizon}w" for horizon in HORIZONS], default=None)
    args = parser.parse_args(argv)
    if args.command == "materialize":
        print(json.dumps({"generated": materialize_mean_delta(), "dataset": materialize_dataset()}, ensure_ascii=False))
    elif args.command == "run":
        if args.candidate is None:
            parser.error("run requires --candidate")
        run_candidate(args.candidate)
    elif args.command == "summarize":
        summary = summarize()
        (EXP / "multi_dimensional_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(write_report(summary)), "registry": str(write_registry(summary))}, ensure_ascii=False))
    else:
        run_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
