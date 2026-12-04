"""Run a bounded, date-level Market-State Alpha ablation.

Market-state variables are computed from the complete source cross-section for
each prediction date, then joined to the exact consumed validation support.
They are context variables, not new prediction targets.  This module keeps
the raw Unity control, target, folds, embargo and LightGBM configuration fixed
while testing four single-family additions:

* cross-sectional feature dispersion;
* high/low feature breadth;
* a deterministic cross-feature correlation proxy;
* feature-mean drift from the previous source date.

The implementation is deliberately separate from the live Champion.  It does
not upload, submit, stake, or change a model ID.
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
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.alpha_discovery import AlphaRegistry, AlphaSpec, render_registry_report, sha256_file
from competition.historical_alpha_validation import centered_block_bootstrap_pvalue, holm_adjust
from competition.multi_horizon_alpha_validation import (
    BENCHMARK,
    BENCHMARK_COLUMN,
    HORIZONS,
    REPO,
    ROOT,
    SAMPLE,
    SOURCE,
    TARGET,
    _date_filter_strings,
    _raw_feature_scope,
    _config as _base_config,
)
from competition.scoring import max_drawdown, moving_block_bootstrap_delta, per_era_scores


PARENT_EXP = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107"
EXP = PARENT_EXP / "market_state_v1"
STATE_FEATURES = (
    "market_feature_dispersion",
    "market_high_breadth",
    "market_low_breadth",
    "market_feature_corr",
    "market_feature_drift",
)
STATE_FILE = EXP / "market_state_features.parquet"
DATASET = EXP / "market_state_dataset.parquet"
RAW_CONTROL_PREDICTION = PARENT_EXP / "predictions/raw_control.parquet"
MARKET_CANDIDATES = {
    "market_dispersion": ["market_feature_dispersion"],
    "market_breadth": ["market_high_breadth", "market_low_breadth"],
    "market_correlation": ["market_feature_corr"],
    "market_drift": ["market_feature_drift"],
}
STATE_PAIR_COUNT = 32


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _feature_scope() -> list[str]:
    return _raw_feature_scope()


def _pair_indices(feature_count: int, pair_count: int = STATE_PAIR_COUNT) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic, well-spread adjacent feature pairs."""
    if feature_count < 2:
        raise ValueError("at least two features are required for correlation proxy")
    count = min(int(pair_count), feature_count - 1)
    starts = np.unique(np.linspace(0, feature_count - 2, num=count, dtype=np.int64))
    return starts, starts + 1


def _summarize_date_matrix(
    values: np.ndarray,
    pair_left: np.ndarray,
    pair_right: np.ndarray,
    previous_means: np.ndarray | None,
) -> tuple[dict[str, float | int | None], np.ndarray]:
    """Compute state statistics from one date's cross-sectional matrix.

    All operations are current-date only.  ``previous_means`` is the already
    finalized source date and is used solely for the causal drift diagnostic.
    Missing cells are excluded per feature and from the breadth denominator.
    """
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("values must be a nonempty two-dimensional matrix")
    finite = np.isfinite(matrix)
    counts = finite.sum(axis=0).astype(np.float64)
    safe_counts = np.maximum(counts, 1.0)
    safe_values = np.where(finite, matrix, 0.0)
    means = safe_values.sum(axis=0) / safe_counts
    second = (safe_values * safe_values).sum(axis=0) / safe_counts
    std = np.sqrt(np.maximum(second - means * means, 0.0))
    dispersion = float(np.nanmean(np.where(counts > 0, std, np.nan)))

    total_cells = float(finite.sum())
    high_breadth = float(((matrix >= 4.0) & finite).sum() / total_cells) if total_cells else np.nan
    low_breadth = float(((matrix <= 0.0) & finite).sum() / total_cells) if total_cells else np.nan

    correlations: list[float] = []
    for left, right in zip(pair_left, pair_right):
        valid = finite[:, left] & finite[:, right]
        if valid.sum() < 2:
            continue
        x = matrix[valid, left]
        y = matrix[valid, right]
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        denominator = float(np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered)))
        if denominator > 0:
            correlations.append(float(np.dot(x_centered, y_centered) / denominator))
    feature_corr = float(np.mean(correlations)) if correlations else np.nan

    if previous_means is None:
        drift = np.nan
    else:
        comparable = np.isfinite(means) & np.isfinite(previous_means)
        drift = float(np.mean(np.abs(means[comparable] - previous_means[comparable]))) if comparable.any() else np.nan
    result: dict[str, float | int | None] = {
        "n_rows": int(matrix.shape[0]),
        "feature_coverage": float(np.mean(counts > 0)),
        "market_feature_dispersion": dispersion,
        "market_high_breadth": high_breadth,
        "market_low_breadth": low_breadth,
        "market_feature_corr": feature_corr,
        "market_feature_drift": drift,
    }
    return result, means


def compute_market_state_frame(
    frame: pd.DataFrame,
    features: Sequence[str],
    *,
    pair_count: int = STATE_PAIR_COUNT,
) -> pd.DataFrame:
    """Compute causal date-level state features for a small/testable frame."""
    features = list(features)
    missing = sorted(set(["date", *features]).difference(frame.columns))
    if missing:
        raise ValueError(f"frame is missing columns: {missing}")
    ordered = frame.copy()
    ordered["date"] = pd.to_datetime(ordered["date"], utc=True, errors="raise")
    ordered = ordered.sort_values("date", kind="mergesort")
    left, right = _pair_indices(len(features), pair_count)
    rows: list[dict[str, Any]] = []
    previous: np.ndarray | None = None
    for date, group in ordered.groupby("date", sort=True):
        summary, previous = _summarize_date_matrix(group[features].to_numpy(dtype=np.float64), left, right, previous)
        rows.append({"date": date, **summary})
    return pd.DataFrame(rows)


def materialize_state(*, overwrite: bool = False, batch_size: int = 65_536) -> dict[str, Any]:
    """Stream the complete source panel and persist one state row per date."""
    manifest_path = STATE_FILE.with_suffix(STATE_FILE.suffix + ".manifest.json")
    if STATE_FILE.exists() and not overwrite and manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    EXP.mkdir(parents=True, exist_ok=True)
    features = _feature_scope()
    left, right = _pair_indices(len(features))
    pair_names = [[features[int(a)], features[int(b)]] for a, b in zip(left, right)]
    parquet = pq.ParquetFile(SOURCE)
    rows: list[dict[str, Any]] = []
    current_date: str | None = None
    current_values: list[np.ndarray] = []
    previous_means: np.ndarray | None = None
    last_date: str | None = None

    def flush() -> None:
        nonlocal current_values, current_date, previous_means, last_date
        if current_date is None:
            return
        matrix = np.concatenate(current_values, axis=0) if len(current_values) > 1 else current_values[0]
        summary, previous_means = _summarize_date_matrix(matrix, left, right, previous_means)
        rows.append({"date": pd.Timestamp(current_date, tz="UTC"), **summary})
        last_date = current_date
        current_values = []

    for batch in parquet.iter_batches(batch_size=batch_size, columns=["date", *features], use_threads=True):
        frame = batch.to_pandas()
        dates = pd.to_datetime(frame["date"], utc=True, errors="raise").dt.strftime("%Y-%m-%d").to_numpy()
        values = frame[features].to_numpy(dtype=np.float64, copy=False)
        boundaries = np.flatnonzero(dates[1:] != dates[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(dates)]))
        for start, end in zip(starts, ends):
            date = str(dates[start])
            if current_date is None:
                current_date = date
            if date != current_date:
                flush()
                if last_date is not None and date < last_date:
                    raise ValueError("source panel is not sorted by date")
                current_date = date
            current_values.append(values[start:end])
        del frame, values, batch
        gc.collect()
    flush()
    if not rows:
        raise RuntimeError("source panel produced no market-state rows")
    state = pd.DataFrame(rows).sort_values("date", kind="mergesort").reset_index(drop=True)
    expected_dates = set(_date_filter_strings(pd.read_parquet(SAMPLE, columns=["date"])["date"]))
    state_dates = set(state["date"].dt.strftime("%Y-%m-%d"))
    missing_dates = sorted(expected_dates.difference(state_dates))
    if missing_dates:
        raise RuntimeError(f"market-state source does not cover sampled dates: {missing_dates[:5]}")
    table = pa.Table.from_pandas(state, preserve_index=False)
    partial = STATE_FILE.with_suffix(STATE_FILE.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial file: {partial}")
    pq.write_table(table, partial, compression="zstd")
    if STATE_FILE.exists() and overwrite:
        raise FileExistsError(f"refusing to replace existing state file: {STATE_FILE}")
    partial.replace(STATE_FILE)
    metadata = {
        "version": "market-state-features-v1",
        "created_utc": _utc_now(),
        "source": {"path": str(SOURCE), "sha256": sha256_file(SOURCE)},
        "sample": {"path": str(SAMPLE), "sha256": sha256_file(SAMPLE)},
        "output": {"path": str(STATE_FILE), "sha256": sha256_file(STATE_FILE), "rows": len(state)},
        "feature_count": len(features),
        "source_features": features,
        "state_features": list(STATE_FEATURES),
        "correlation_pair_count": len(pair_names),
        "correlation_pairs": pair_names,
        "point_in_time_rule": "current-date cross-section plus the immediately preceding source date for drift; no target or future date is used",
        "sample_date_coverage": {"sample_dates": len(expected_dates), "state_dates": len(state_dates)},
        "selection_status": "research_sample_only",
    }
    manifest_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def candidate_features() -> dict[str, list[str]]:
    raw = _raw_feature_scope()
    return {"raw_control": raw, **{name: raw + cols for name, cols in MARKET_CANDIDATES.items()}}


def materialize_dataset(*, overwrite: bool = False, batch_size: int = 65_536) -> dict[str, Any]:
    """Join state values to the exact sample rows using a streaming writer."""
    manifest_path = DATASET.with_suffix(DATASET.suffix + ".manifest.json")
    if DATASET.exists() and not overwrite and manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    if not STATE_FILE.is_file():
        raise FileNotFoundError(f"market-state file is missing: {STATE_FILE}")
    EXP.mkdir(parents=True, exist_ok=True)
    raw_features = _raw_feature_scope()
    states = pd.read_parquet(STATE_FILE).sort_values("date", kind="mergesort")
    states["date_key"] = states["date"].dt.strftime("%Y-%m-%d")
    states = states.set_index("date_key")
    state_columns = list(STATE_FEATURES)
    sample_pf = pq.ParquetFile(SAMPLE)
    expected_rows = int(sample_pf.metadata.num_rows)
    partial = DATASET.with_suffix(DATASET.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial file: {partial}")
    writer: pq.ParquetWriter | None = None
    written_rows = 0
    columns = ["id", "date", "era", TARGET, *raw_features]
    for batch in sample_pf.iter_batches(batch_size=batch_size, columns=columns, use_threads=True):
        frame = batch.to_pandas()
        date_key = pd.to_datetime(frame["date"], utc=True, errors="raise").dt.strftime("%Y-%m-%d")
        state_values = states.reindex(date_key.to_numpy())[state_columns].reset_index(drop=True)
        if state_values.isna().all(axis=None):
            raise RuntimeError("no market-state values matched sample dates")
        output = pd.concat([frame.drop(columns=["date"]), state_values], axis=1)
        table = pa.Table.from_pandas(output, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
        elif not table.schema.equals(writer.schema, check_metadata=False):
            raise RuntimeError("market-state dataset schema changed between batches")
        writer.write_table(table)
        written_rows += len(output)
        del frame, state_values, output, table, batch
        gc.collect()
    if writer is not None:
        writer.close()
    if writer is None or written_rows != expected_rows:
        if partial.exists():
            partial.unlink()
        raise RuntimeError(f"market-state dataset coverage mismatch: wrote {written_rows}, expected {expected_rows}")
    if DATASET.exists() and overwrite:
        raise FileExistsError(f"refusing to replace existing dataset: {DATASET}")
    partial.replace(DATASET)
    metadata = {
        "version": "market-state-validation-v1",
        "created_utc": _utc_now(),
        "source": {"path": str(SOURCE), "sha256": sha256_file(SOURCE)},
        "sample": {"path": str(SAMPLE), "sha256": sha256_file(SAMPLE)},
        "state": {"path": str(STATE_FILE), "sha256": sha256_file(STATE_FILE)},
        "output": {"path": str(DATASET), "sha256": sha256_file(DATASET), "rows": written_rows},
        "raw_features": raw_features,
        "state_features": state_columns,
        "target": TARGET,
        "validation_support": "same sampled support as Unity Historical Alpha v1",
        "selection_status": "research_diagnostic_only_consumed_period",
    }
    manifest_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def _config(candidate: str, features: Sequence[str]) -> dict[str, Any]:
    config = _base_config(candidate, features)
    config["data"]["full_data_path"] = str(DATASET)
    return config


def run_candidate(candidate: str) -> None:
    mapping = candidate_features()
    if candidate not in mapping or candidate == "raw_control":
        raise ValueError(f"candidate must be a non-control market-state candidate: {candidate}")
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
    print(json.dumps({"candidate": candidate, "predictions": str(predictions), "result": str(result_path)}), flush=True)


def _copy_raw_control() -> None:
    output = EXP / "predictions/raw_control.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        shutil.copy2(RAW_CONTROL_PREDICTION, output)


def _prediction_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["id", "era"]].astype({"id": "string", "era": "string"}).sort_values(["era", "id"]).reset_index(drop=True)


def summarize() -> dict[str, Any]:
    candidates = ["raw_control", *MARKET_CANDIDATES]
    prediction_paths = {candidate: EXP / "predictions" / f"{candidate}.parquet" for candidate in candidates}
    missing = [candidate for candidate, path in prediction_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing prediction artifacts: {missing}")
    benchmark = pd.read_parquet(BENCHMARK)
    baseline = pd.read_parquet(prediction_paths["raw_control"])
    baseline_keys = _prediction_keys(baseline)
    baseline_scores = per_era_scores(baseline, benchmark)
    rows: list[dict[str, Any]] = []
    paired: dict[str, pd.Series] = {}
    mapping = candidate_features()
    for candidate in candidates:
        prediction = pd.read_parquet(prediction_paths[candidate])
        if not _prediction_keys(prediction).equals(baseline_keys):
            raise ValueError(f"{candidate} does not cover the exact raw-control support")
        scores = per_era_scores(prediction, benchmark)
        interval = moving_block_bootstrap_delta(scores["bmc"], block_length=13, seed=20261109)
        delta = moving_block_bootstrap_delta(scores["bmc"], baseline_scores["bmc"], block_length=13, seed=20261109)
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
            "feature_count": len(mapping[candidate]),
            "generated_feature_count": 0 if candidate == "raw_control" else len(mapping[candidate]) - len(mapping["raw_control"]),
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
            "prediction_sha256": sha256_file(prediction_paths[candidate]),
        })
    tested = [row for row in rows if row["candidate"] != "raw_control"]
    p_values = []
    for row in tested:
        p_value = centered_block_bootstrap_pvalue(paired[row["candidate"]], block_length=13, seed=20261109 + sum(row["candidate"].encode("utf-8")))
        row["bootstrap_pvalue"] = p_value
        p_values.append(p_value)
    for row, adjusted in zip(tested, holm_adjust(p_values)):
        row["holm_adjusted_pvalue"] = adjusted
    for row in rows:
        row.setdefault("bootstrap_pvalue", None)
        row.setdefault("holm_adjusted_pvalue", None)
    return {
        "version": "market-state-validation-v1",
        "created_utc": _utc_now(),
        "target": TARGET,
        "benchmark": str(BENCHMARK),
        "dataset_manifest": str(DATASET.with_suffix(DATASET.suffix + ".manifest.json")),
        "state_manifest": str(STATE_FILE.with_suffix(STATE_FILE.suffix + ".manifest.json")),
        "state_features": list(STATE_FEATURES),
        "candidates": MARKET_CANDIDATES,
        "rows": rows,
        "scoring": "offline CORR and BMC proxy against lgbm_jupiter_60; official NMMC unavailable",
        "selection_status": "consumed development diagnostic; no production promotion",
    }


def write_report(summary: dict[str, Any]) -> Path:
    lines = [
        "# Market-State Alpha Ablation v1",
        "",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "This is a consumed-period, date-level market-state ablation. The official target remains `target_jupiter_60`; the state variables are calculated from the current-date Unity cross-section and the immediately preceding source date for drift. The raw control, LightGBM settings, support, folds and 13-era embargo are fixed. No candidate is production-ready.",
        "",
        "## State definitions",
        "",
        "- `market_feature_dispersion`: mean cross-sectional standard deviation across the 350 numeric Unity fields.",
        "- `market_high_breadth` / `market_low_breadth`: fractions of finite feature cells at the upper/lower rank boundary (4/0).",
        "- `market_feature_corr`: mean Pearson correlation over 32 deterministic adjacent feature pairs; this is a correlation proxy, not a full 350-by-350 correlation matrix.",
        "- `market_feature_drift`: mean absolute change in feature means from the previous source date; the first source date is missing by design.",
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
        "- Date-level state variables are context diagnostics; they do not prove that a state-conditioned interaction is useful.",
        "- BMC is an offline benchmark contribution proxy, not official NMMC.",
        "- All candidates remain consumed-period research diagnostics until a genuinely new mature period confirms them.",
        "- No candidate is promoted, uploaded, submitted or staked.",
    ]
    report = EXP / "MARKET_STATE_ALPHA_REPORT.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def write_registry(summary: dict[str, Any]) -> Path:
    source = PARENT_EXP / "alpha_registry.json"
    registry = AlphaRegistry.read(source)
    hypotheses = {
        "market_dispersion": "Cross-sectional feature dispersion may identify dates where stock-level signals have more or less room to differentiate.",
        "market_breadth": "The share of features at upper/lower rank boundaries may describe broad market state beyond an individual security's feature level.",
        "market_correlation": "A deterministic cross-feature correlation proxy may identify dates with concentrated versus differentiated feature structure.",
        "market_drift": "Date-to-date drift in feature means may identify changing information states, using only the previous source date.",
    }
    for candidate, columns in MARKET_CANDIDATES.items():
        alpha_id = AlphaRegistry.make_id(
            family="market_state",
            horizon_weeks=None,
            source="Unity",
            transform=candidate,
            feature_template="+".join(columns),
            experiment_id="unity_market_state_alpha_v1_round1",
        )
        record = AlphaSpec(
            alpha_id=alpha_id,
            family="market_state",
            horizon_weeks=None,
            source="Unity",
            transform=candidate,
            hypothesis=hypotheses[candidate],
            feature_template="+".join(columns),
            official_target=TARGET,
            experiment_id="unity_market_state_alpha_v1_round1",
            notes="Date-level context candidate; not a production authorization.",
        )
        registry.add(record)
        row = next(item for item in summary["rows"] if item["candidate"] == candidate)
        registry.update_status(
            alpha_id,
            "RESEARCH",
            notes=f"Executed in MARKET_STATE_ALPHA_REPORT.md; paired BMC delta {row['paired_bmc_delta_vs_raw']:.6f}, CI [{row['paired_bmc_delta_interval'][0]:.6f}, {row['paired_bmc_delta_interval'][1]:.6f}]. Consumed-period diagnostic only.",
        )
    output = EXP / "alpha_registry_market_state_executed.json"
    registry.write(output, provenance={"source_registry": str(source), "summary": str(EXP / "market_state_summary.json"), "status_policy": "market-state hypotheses are RESEARCH; no validation or production authorization"})
    report = EXP / "ALPHA_REGISTRY_MARKET_STATE_EXECUTED.md"
    report.write_text(render_registry_report(registry), encoding="utf-8")
    return report


def run_all() -> None:
    state = materialize_state()
    print(json.dumps({"event": "market_state_ready", "rows": state["output"]["rows"], "sha256": state["output"]["sha256"]}), flush=True)
    dataset = materialize_dataset()
    print(json.dumps({"event": "dataset_ready", "rows": dataset["output"]["rows"], "sha256": dataset["output"]["sha256"]}), flush=True)
    _copy_raw_control()
    for candidate in MARKET_CANDIDATES:
        if (EXP / "predictions" / f"{candidate}.parquet").exists():
            continue
        subprocess.run([sys.executable, "-m", "competition.market_state_alpha_validation", "run", "--candidate", candidate], cwd=ROOT, check=True)
    summary = summarize()
    (EXP / "market_state_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "summary_ready", "report": str(write_report(summary)), "registry": str(write_registry(summary))}, ensure_ascii=False), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["state", "dataset", "run", "summarize", "run-all"])
    parser.add_argument("--candidate", choices=list(MARKET_CANDIDATES), default=None)
    args = parser.parse_args(argv)
    if args.command == "state":
        print(json.dumps(materialize_state(), ensure_ascii=False))
    elif args.command == "dataset":
        print(json.dumps(materialize_dataset(), ensure_ascii=False))
    elif args.command == "run":
        if args.candidate is None:
            parser.error("run requires --candidate")
        run_candidate(args.candidate)
    elif args.command == "summarize":
        summary = summarize()
        (EXP / "market_state_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(write_report(summary)), "registry": str(write_registry(summary))}, ensure_ascii=False))
    else:
        run_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
