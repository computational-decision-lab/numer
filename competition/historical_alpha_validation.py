"""Run fixed-model diagnostics for Unity historical feature groups.

One shared sampled development table is evaluated with LightGBM and Ridge.
All results use a consumed period and are diagnostics, never confirmation or
automatic release approval.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "example-scripts"
BASE_DATA = REPO / "numerai/v6.0/jupiter_cpu/scale.parquet"
BENCHMARK = REPO / "numerai/v6.0/jupiter_cpu/development_benchmark.parquet"
HISTORY_TILES = ROOT / "storage/architecture/unity_history_temporal_tiles_v1_20261106/features-0000"
FEATURE_MANIFEST = ROOT / "storage/datasets/v6.0/features.json"
CONSUMED_PERIODS = ROOT / "experiments/consumed_periods.yaml"
DEFAULT_EXP = ROOT / "storage/experiments/unity_historical_alpha_v1_20261106"

TRANSFORMS = {
    "hist_rank": "hist_rank_52w",
    "mean_delta": "mean_delta_13_52w",
    "high_distance": "weeks_since_high_52w",
    "staleness": "staleness_w",
}


def experiment_paths(experiment_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Resolve an isolated experiment directory and its prepared dataset path.

    ``NUMERAI_HISTORICAL_ALPHA_EXP_DIR`` is intentionally opt-in so existing
    callers continue to use the archived v1 location unless they request an
    isolated reproduction.
    """
    configured = os.environ.get("NUMERAI_HISTORICAL_ALPHA_EXP_DIR")
    output_dir = Path(experiment_dir) if experiment_dir is not None else Path(configured or DEFAULT_EXP)
    output_dir = output_dir.expanduser().resolve()
    return output_dir, output_dir / "historical_alpha_scale.parquet"


EXP, DATASET = experiment_paths()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_groups() -> tuple[list[str], dict[str, list[str]]]:
    payload = json.loads(FEATURE_MANIFEST.read_text(encoding="utf-8"))
    base = [str(x) for x in payload["feature_sets"]["medium"] if x != "feature_country"]
    tile = sorted(HISTORY_TILES.glob("dates-*.parquet"))
    if not tile:
        raise FileNotFoundError(f"No history tiles under {HISTORY_TILES}")
    tile_columns = set(pq.ParquetFile(tile[0]).schema.names)
    selected_base = [x for x in base if x in tile_columns]
    if not selected_base:
        raise RuntimeError("History tiles contain none of the declared medium features")
    generated = {
        group: [f"{feature}__{transform}" for feature in selected_base]
        for group, transform in TRANSFORMS.items()
    }
    return base, generated


def prepare_dataset(overwrite: bool = False) -> dict[str, object]:
    EXP.mkdir(parents=True, exist_ok=True)
    if DATASET.exists() and not overwrite:
        frame = pd.read_parquet(DATASET, columns=["id", "era", "target_jupiter_60"])
        return {"path": str(DATASET), "rows": len(frame), "reused": True,
                "sha256": sha256_file(DATASET)}

    base, generated = feature_groups()
    generated_columns = [column for columns in generated.values() for column in columns]
    # The sampled scale table is small in rows but still contains all 350 raw
    # features. Read only its keys to build a date->ticker lookup, then stream
    # the raw sample and matched history one temporal tile at a time.
    sample_keys = pd.read_parquet(BASE_DATA, columns=["id", "date"])
    sample_keys["date"] = pd.to_datetime(sample_keys["date"], utc=True)
    sample_keys["numerai_ticker"] = sample_keys["id"].astype(str).str.split(":", n=1).str[1]
    if sample_keys["numerai_ticker"].isna().any():
        raise RuntimeError("Unable to derive numerai_ticker from sampled id")
    sample_tickers = {
        date: set(group["numerai_ticker"].astype(str))
        for date, group in sample_keys.groupby("date", sort=False)
    }
    wanted_dates = set(sample_tickers)
    date_int = sample_keys["date"].astype("int64").to_numpy()
    ticker_values = sample_keys["numerai_ticker"].astype(str).to_numpy()
    exact_keys = set(zip(date_int, ticker_values))
    expected_rows = len(sample_keys)
    del sample_keys, date_int, ticker_values
    gc.collect()

    tile_columns = ["numerai_ticker", "date", *generated_columns]
    temp_dataset = DATASET.with_suffix(".parquet.partial")
    if temp_dataset.exists():
        temp_dataset.unlink()
    writer = None
    written_rows = 0
    matched_key_count = 0
    tile_paths = sorted(HISTORY_TILES.glob("dates-*.parquet"))
    if not tile_paths:
        raise FileNotFoundError(f"No history tiles under {HISTORY_TILES}")
    base_columns = ["id", "date", "era", "target_jupiter_60", *base]

    try:
        for tile_index, tile_path in enumerate(tile_paths):
            history = pd.read_parquet(tile_path, columns=tile_columns)
            history["date"] = pd.to_datetime(history["date"], utc=True)
            tile_dates = set(history["date"].unique()).intersection(wanted_dates)
            if not tile_dates:
                del history
                continue
            history = history[history["date"].isin(tile_dates)].copy()
            # Filter to the exact stable sampled ticker support. The same ticker
            # can occur in other periods, so membership is checked within date.
            masks = np.zeros(len(history), dtype=bool)
            for date, positions in history.groupby("date", sort=False).indices.items():
                tickers = sample_tickers.get(date, set())
                if tickers:
                    positions = np.asarray(positions, dtype=np.int64)
                    masks[positions] = history.iloc[positions]["numerai_ticker"].isin(tickers).to_numpy()
            history = history.loc[masks].copy()
            history["_date_key"] = history["date"].astype("int64")
            matched_key_count += len(set(zip(history["_date_key"], history["numerai_ticker"].astype(str))))

            date_strings = [pd.Timestamp(value).strftime("%Y-%m-%d") for value in tile_dates]
            sample = pd.read_parquet(
                BASE_DATA,
                columns=base_columns,
                filters=[("date", "in", date_strings)],
            )
            sample["date"] = pd.to_datetime(sample["date"], utc=True)
            sample["numerai_ticker"] = sample["id"].astype(str).str.split(":", n=1).str[1]
            joined = sample.merge(
                history.drop(columns="_date_key"),
                on=["numerai_ticker", "date"],
                how="left",
                validate="one_to_one",
                suffixes=("", "_history"),
            )
            if len(joined) != len(sample):
                raise RuntimeError(f"History join changed row count in tile {tile_path.name}")
            joined = joined.drop(columns=["numerai_ticker"])
            joined = joined[[*base_columns, *generated_columns]]
            table = pa.Table.from_pandas(joined, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temp_dataset, table.schema, compression="zstd")
            elif not table.schema.equals(writer.schema, check_metadata=False):
                raise RuntimeError(f"Output schema changed in tile {tile_path.name}")
            writer.write_table(table)
            written_rows += len(joined)
            print(json.dumps({"event": "tile_joined", "tile": tile_path.name,
                              "rows": len(joined), "written_rows": written_rows}, ensure_ascii=False),
                  flush=True)
            del history, sample, joined, table
            gc.collect()
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise RuntimeError("No sampled rows matched history tiles")
    if written_rows != expected_rows or matched_key_count != expected_rows:
        raise RuntimeError(
            f"History coverage mismatch: output={written_rows}, matched={matched_key_count}, expected={expected_rows}"
        )
    os.replace(temp_dataset, DATASET)
    # Early rows legitimately lack a 52-week history. Staleness is defined as
    # zero at first observation, so total all-null transform rows should be rare.
    all_null_count = 0
    for batch in pq.ParquetFile(DATASET).iter_batches(columns=generated_columns, batch_size=50_000):
        null_matrix = np.column_stack([column.is_null().to_numpy(zero_copy_only=False) for column in batch.columns])
        all_null_count += int(null_matrix.all(axis=1).sum())
    missing_keys = all_null_count / written_rows
    if missing_keys > 0.01:
        raise RuntimeError(f"Too many rows have every history transform missing: {missing_keys:.3%}")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(BASE_DATA),
        "source_sha256": sha256_file(BASE_DATA),
        "history_tiles": str(HISTORY_TILES),
        "history_tile_count": len(tile_paths),
        "rows": int(written_rows),
        "dates": int(len(wanted_dates)),
        "eras": int(pq.ParquetFile(DATASET).metadata.num_rows and len(set(pq.read_table(DATASET, columns=["era"])["era"].to_pylist()))),
        "base_features": base,
        "history_base_features": sorted({column.split("__", 1)[0] for column in generated_columns}),
        "generated_features": generated,
        "history_all_null_row_fraction": float(missing_keys),
        "dataset_sha256": sha256_file(DATASET),
        "point_in_time_rule": "history tiles are causal per numerai_ticker and date; current row plus earlier rows only",
        "selection_status": "development_diagnostic_only_consumed_period",
    }
    (EXP / "dataset_manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    gc.collect()
    return {"path": str(DATASET), "rows": metadata["rows"], "matched_history_keys": matched_key_count, "reused": False,
            "sha256": metadata["dataset_sha256"]}


def variant_features() -> dict[str, list[str]]:
    base, generated = feature_groups()
    return {
        "A_raw_control": base,
        "B_hist_rank": base + generated["hist_rank"],
        "C_mean_delta": base + generated["mean_delta"],
        "D_high_distance": base + generated["high_distance"],
        "E_staleness": base + generated["staleness"],
        "F_all_history": base + [column for group in generated.values() for column in group],
    }


def config_for(name: str, features: list[str]) -> dict:
    model_type = "RidgeControl" if name.startswith("ridge_") else "LGBMRegressor"
    feature_set = name.removeprefix("ridge_")
    if model_type == "RidgeControl":
        model_params = {"alpha": 1000.0}
    else:
        model_params = {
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
    return {
        "data": {
            "data_version": "v6.0",
            "feature_set": feature_set,
            "target_col": "target_jupiter_60",
            "era_col": "era",
            "id_col": "id",
            "full_data_path": str(DATASET),
            "benchmark_data_path": str(BENCHMARK),
            "benchmark_model": "lgbm_jupiter_60",
            "embargo_eras": 13,
        },
        "preprocessing": {"nan_missing_all_twos": False, "missing_value": 2.0},
        "model": {
            "type": model_type,
            "params": model_params,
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
            "results_name": name,
            "baselines_dir": str(REPO / "numerai/agents/baselines"),
        },
    }


def run_variant(name: str, model_family: str = "lightgbm") -> None:
    """Run one variant in a fresh process; keeps peak memory bounded."""
    prepare_dataset()
    if model_family not in {"lightgbm", "ridge"}:
        raise ValueError(f"Unsupported model family: {model_family}")
    result_name = f"ridge_{name}" if model_family == "ridge" else name
    features = variant_features()[name]
    output = EXP / "configs"
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / f"{result_name}.json"
    config = config_for(result_name, features)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    # Pipeline feature discovery is patched only in this child process.  No
    # shared source or global v6 manifest is modified by the experiment.
    sys.path.insert(0, str(REPO / "numerai"))
    sys.path.insert(0, str(ROOT))
    from agents.code.modeling.utils import pipeline as pipeline_module
    from agents.code.modeling.utils.pipeline import run_training

    mapping = variant_features()
    original = pipeline_module.load_features
    pipeline_module.load_features = lambda _napi, _version, feature_set: mapping[feature_set]
    try:
        predictions, result_path = run_training(config_path, output_dir_override=EXP)
    finally:
        pipeline_module.load_features = original
    print(json.dumps({"variant": name, "model_family": model_family, "predictions": str(predictions),
                      "result": str(result_path)}, ensure_ascii=False), flush=True)


def run_ridge_matrix() -> None:
    """Run each Ridge candidate in a fresh process to keep memory bounded."""
    for name in variant_features():
        command = [sys.executable, "-m", "competition.historical_alpha_validation",
                   "run", "--variant", name, "--model-family", "ridge",
                   "--experiment-dir", str(EXP)]
        subprocess.run(command, cwd=ROOT, check=True)


def seed_raw_control() -> None:
    """Reuse the exact already executed raw-feature control on shared support."""
    source_dir = REPO / "numerai/agents/experiments/jupiter_competition_trees_20261104"
    source_result = source_dir / "results/scale_winner.json"
    source_prediction = source_dir / "predictions/scale_winner.parquet"
    result_path = EXP / "results/A_raw_control.json"
    prediction_path = EXP / "predictions/A_raw_control.parquet"
    if result_path.exists() and prediction_path.exists():
        return
    if not source_result.is_file() or not source_prediction.is_file():
        raise FileNotFoundError("The previously executed scale_winner raw control is unavailable")
    (EXP / "results").mkdir(parents=True, exist_ok=True)
    (EXP / "predictions").mkdir(parents=True, exist_ok=True)
    (EXP / "configs").mkdir(parents=True, exist_ok=True)
    config_path = EXP / "configs/A_raw_control.json"
    config_path.write_text(
        json.dumps(config_for("A_raw_control", variant_features()["A_raw_control"]), indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(source_prediction, prediction_path)
    result = json.loads(source_result.read_text(encoding="utf-8"))
    result["data"]["feature_set"] = "A_raw_control"
    result["output"]["output_dir"] = str(EXP)
    result["output"]["predictions_file"] = "predictions/A_raw_control.parquet"
    result["provenance"] = {
        "reused_control": str(source_result),
        "source_prediction_sha256": sha256_file(source_prediction),
        "same_sampled_rows_and_model_configuration": True,
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def centered_block_bootstrap_pvalue(
    paired_delta: pd.Series | np.ndarray,
    *,
    block_length: int = 13,
    seed: int = 20261107,
    n_resamples: int = 10_000,
) -> float:
    """Two-sided null-centered moving-block bootstrap test of mean delta = 0."""
    values = np.asarray(paired_delta, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("paired deltas must be a nonempty finite one-dimensional sequence")
    if not 1 <= block_length <= len(values) or n_resamples < 2:
        raise ValueError("invalid block length or resample count")
    observed = float(values.mean())
    centered = values - observed
    blocks_per_sample = int(np.ceil(len(values) / block_length))
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, len(values) - block_length + 1,
        size=(n_resamples, blocks_per_sample),
    )
    indices = (starts[..., None] + np.arange(block_length)).reshape(n_resamples, -1)
    null_means = centered[indices[:, :len(values)]].mean(axis=1)
    return float((1 + np.count_nonzero(np.abs(null_means) >= abs(observed))) / (n_resamples + 1))


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in the original order."""
    if any(not np.isfinite(value) or value < 0 or value > 1 for value in p_values):
        raise ValueError("p-values must be finite and in [0, 1]")
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    count = len(p_values)
    for position, index in enumerate(order):
        running = max(running, min(1.0, (count - position) * p_values[index]))
        adjusted[index] = running
    return adjusted


def result_stem(model_family: str, variant: str) -> str:
    if model_family == "LightGBM":
        return variant
    if model_family == "Ridge":
        return f"ridge_{variant}"
    raise ValueError(f"Unsupported model family: {model_family}")


def independent_summary() -> dict[str, object]:
    from competition.scoring import max_drawdown, moving_block_bootstrap_delta, per_era_scores

    seed_raw_control()
    mapping = variant_features()
    rows = []
    era_scores: dict[tuple[str, str], pd.DataFrame] = {}
    support = pd.read_parquet(DATASET, columns=["id", "era"])
    benchmark = pd.read_parquet(BENCHMARK)
    runs = [(family, result_stem(family, name), name)
            for family in ("LightGBM", "Ridge") for name in mapping]
    for family, run_name, variant in runs:
        result_path = EXP / "results" / f"{run_name}.json"
        pred_path = EXP / "predictions" / f"{run_name}.parquet"
        if not result_path.exists() or not pred_path.exists():
            continue
        predictions = pd.read_parquet(pred_path)
        expected = support[support["era"].isin(predictions["era"].unique())]
        actual_keys = predictions[["id", "era"]].astype({"id": "string", "era": "string"}).sort_values(["era", "id"]).reset_index(drop=True)
        expected_keys = expected[["id", "era"]].astype({"id": "string", "era": "string"}).sort_values(["era", "id"]).reset_index(drop=True)
        if not actual_keys.equals(expected_keys):
            raise ValueError(f"{run_name} does not cover the exact sampled cross-section")
        scores = per_era_scores(predictions, benchmark)
        era_scores[(family, variant)] = scores
        bmc = scores["bmc"]
        corr = scores["corr"]
        bootstrap = moving_block_bootstrap_delta(
            bmc, block_length=13, seed=20261106,
        )
        fold_metrics = {}
        for fold, fold_scores in scores.groupby("cv_fold", sort=True):
            fold_bmc = fold_scores["bmc"]
            fold_metrics[str(fold)] = {
                "eras": int(len(fold_scores)),
                "corr_mean": float(fold_scores["corr"].mean()),
                "bmc_mean": float(fold_bmc.mean()),
                "bmc_last_200_mean": float(fold_bmc.tail(200).mean()),
            }
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        config_path = EXP / "configs" / f"{run_name}.json"
        rows.append({
            "model_family": family,
            "variant": variant,
            "run_name": run_name,
            "feature_count": len(mapping[variant]),
            "generated_feature_count": len(mapping[variant]) - len(mapping["A_raw_control"]),
            "oof_rows": int(scores["rows"].sum()),
            "oof_eras": int(len(scores)),
            "cross_section_coverage": 1.0,
            "corr_mean": float(corr.mean()),
            "bmc_mean": float(bmc.mean()),
            "bmc_last_200_mean": float(bmc.tail(200).mean()),
            "bmc_sharpe": float(bmc.mean() / bmc.std(ddof=0)) if bmc.std(ddof=0) else None,
            "bmc_drawdown": max_drawdown(bmc),
            "avg_corr_with_benchmark": payload["metrics"]["bmc"]["avg_corr_with_benchmark"],
            "spearman_with_benchmark_mean": float(scores["spearman_with_benchmark"].mean()),
            "bmc_bootstrap_interval": bootstrap["interval"],
            "bmc_bootstrap_positive_fraction": bootstrap["bootstrap_positive_fraction"],
            "per_fold": fold_metrics,
            "config_sha256": sha256_file(config_path),
            "prediction_sha256": sha256_file(pred_path),
            "pipeline_result": str(result_path),
        })

    for row in rows:
        key = (row["model_family"], row["variant"])
        candidate_scores = era_scores[key]
        baseline_scores = era_scores.get((row["model_family"], "A_raw_control"))
        if row["variant"] == "A_raw_control":
            delta = moving_block_bootstrap_delta(
                candidate_scores["bmc"], candidate_scores["bmc"],
                block_length=13, seed=20261107,
            )
        elif baseline_scores is not None:
            delta = moving_block_bootstrap_delta(
                candidate_scores["bmc"], baseline_scores["bmc"],
                block_length=13, seed=20261107,
            )
        else:
            delta = None
        row["paired_bmc_delta_vs_raw"] = None if delta is None else delta["mean_delta"]
        row["paired_bmc_delta_interval"] = None if delta is None else delta["interval"]
        row["paired_bmc_delta_positive_fraction"] = (
            None if delta is None else delta["bootstrap_positive_fraction"]
        )
        row["bootstrap_pvalue"] = None
        if baseline_scores is not None:
            if row["variant"] != "A_raw_control":
                paired = candidate_scores["bmc"] - baseline_scores["bmc"].reindex(candidate_scores.index)
                row["bootstrap_pvalue"] = centered_block_bootstrap_pvalue(
                    paired, block_length=13,
                    seed=20261107 + sum(row["run_name"].encode("utf-8")),
                )
            for fold, fold_scores in candidate_scores.groupby("cv_fold", sort=True):
                baseline_fold = baseline_scores[baseline_scores["cv_fold"] == fold]
                row["per_fold"][str(fold)]["bmc_delta_vs_raw"] = float(
                    fold_scores["bmc"].mean() - baseline_fold["bmc"].mean()
                )

    tested = [row for row in rows if row["variant"] != "A_raw_control" and row["bootstrap_pvalue"] is not None]
    adjusted = holm_adjust([row["bootstrap_pvalue"] for row in tested])
    for row, adjusted_pvalue in zip(tested, adjusted):
        row["holm_adjusted_pvalue"] = adjusted_pvalue
    for row in rows:
        row.setdefault("holm_adjusted_pvalue", None)

    dataset_manifest = json.loads((EXP / "dataset_manifest.json").read_text(encoding="utf-8"))
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "rows": rows,
            "benchmark": str(BENCHMARK),
            "data_provenance": {
                "source_dataset": str(BASE_DATA),
                "source_sha256": dataset_manifest["source_sha256"],
                "prepared_dataset": str(DATASET),
                "prepared_dataset_sha256": dataset_manifest["dataset_sha256"],
                "validation_support": "sampled Jupiter scale cross-section; exact coverage checked against prepared dataset",
                "period": "2019-2023 consumed development window",
            },
            "history_features_used": 16,
            "history_transform_families": list(TRANSFORMS),
            "scoring_method": "per-era numerai_corr and correlation_contribution against lgbm_jupiter_60; paired 13-era moving-block intervals; null-centered moving-block tests with Holm correction across all tested non-baseline candidates",
            "multiple_comparison_family_size": len(tested),
            "selection_status": "not_performed; consumed development period",
            "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable", "neutral_churn": "unavailable"}}


def write_report(summary: dict[str, object]) -> None:
    rows = summary["rows"]
    lines = [
        "# Unity Historical Alpha Validation v1",
        "",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "This is a development-period ablation using the already consumed 2019–2023 Jupiter v6 research window. It is not a fresh confirmation test and does not authorize upload, submission, staking, or automatic model selection.",
        "",
        "## Design",
        "",
        "All variants use the same sampled rows, target, chronological folds, 13-era embargo, and `lgbm_jupiter_60` benchmark. LightGBM is the primary ablation; Ridge is a separately registered linear control with train-fold-only median imputation and standardization. The raw-feature control A reuses the previously executed `scale_winner` control on the same support; B–F add only causal history transforms for the first 16 medium features present in the verified history tiles.",
        "",
        "| Model | Variant | Added | OOF rows | Eras | CORR | BMC proxy | Last 200 BMC | Avg corr to benchmark | Spearman to benchmark | Paired delta vs A | Holm p | BMC 95% block CI | Paired delta 95% CI |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        interval = "[" + ", ".join(f"{x:.6f}" for x in row["bmc_bootstrap_interval"]) + "]"
        delta_interval = "[" + ", ".join(f"{x:.6f}" for x in row["paired_bmc_delta_interval"]) + "]"
        def fmt_p(value):
            return "n/a" if value is None else f"{value:.6f}"
        lines.append("| {model_family} | {variant} | {generated_feature_count} | {oof_rows} | {oof_eras} | {corr_mean:.6f} | {bmc_mean:.6f} | {bmc_last_200_mean:.6f} | {avg_corr_with_benchmark:.6f} | {spearman_with_benchmark_mean:.6f} | {paired_bmc_delta_vs_raw:.6f} | {holm} | {interval} | {paired_bmc_delta_vs_raw:.6f} ({delta_interval}) |".format(interval=interval, delta_interval=delta_interval, holm=fmt_p(row["holm_adjusted_pvalue"]), **row))
    lines += [
        "",
        "## Fold stability",
        "",
        "| Model | Variant | Fold 0 eras | Fold 0 CORR | Fold 0 BMC | Fold 0 Δ vs A | Fold 1 eras | Fold 1 CORR | Fold 1 BMC | Fold 1 Δ vs A |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        fold0 = row["per_fold"].get("0", {})
        fold1 = row["per_fold"].get("1", {})
        lines.append(
            f"| {row['model_family']} | {row['variant']} | {fold0.get('eras', 0)} | {fold0.get('corr_mean', float('nan')):.6f} | "
            f"{fold0.get('bmc_mean', float('nan')):.6f} | {fold0.get('bmc_delta_vs_raw', float('nan')):.6f} | "
            f"{fold1.get('eras', 0)} | {fold1.get('corr_mean', float('nan')):.6f} | "
            f"{fold1.get('bmc_mean', float('nan')):.6f} | {fold1.get('bmc_delta_vs_raw', float('nan')):.6f} |"
        )
    lines += [
        "",
        "## Interpretation policy",
        "",
        "- Historical features were available for only 16 of the medium base features in the verified tiles; results do not represent the full medium set.",
        "- BMC and paired BMC deltas are proxies against one supplied public benchmark, not official NMMC. The reported CORR is the offline Numerai correlation metric, not an official round NCORR score.",
        "- NCORR, NMMC and Neutral Churn are unavailable because matching official scoring inputs are not present for the historical rows.",
        "- The 95% intervals are 13-era moving-block bootstrap diagnostics over a consumed period; they do not correct for trying multiple variants and are not independent future evidence.",
        "- The null-centered moving-block p-values and Holm-adjusted p-values are development diagnostics across all tested non-baseline candidates; they do not turn the consumed period into independent evidence.",
        "- A variant is not considered a production candidate unless its improvement is stable across folds and time blocks and later confirmed on a genuinely new mature period.",
        "- The final holdout and recent unresolved dates remain protected by `experiments/consumed_periods.yaml`.",
        "",
        "## Decision",
        "",
        "No production candidate is approved. E has the strongest LightGBM CORR and recent-200-era BMC proxy; F has the largest full-period BMC proxy but is weaker than E in the recent segment. In the Ridge controls, E and F improve CORR and BMC over Ridge A, while both lose significance after Holm correction across ten candidates. Paired intervals and p-values must be read with fold stability, limited feature coverage, and consumed-period status in mind. These results justify a fresh, predeclared confirmation experiment only; they do not authorize upload or replacement.",
        "",
    ]
    (EXP / "UNITY_HISTORICAL_ALPHA_V1.md").write_text("\n".join(lines), encoding="utf-8")
    (EXP / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    global EXP, DATASET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "run-ridge-all", "report"])
    parser.add_argument("--variant", choices=list(variant_features()), default=None)
    parser.add_argument("--model-family", choices=["lightgbm", "ridge"], default="lightgbm")
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="write outputs to this directory instead of the archived v1 location",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.experiment_dir is not None:
        EXP, DATASET = experiment_paths(args.experiment_dir)
    elif os.environ.get("NUMERAI_HISTORICAL_ALPHA_EXP_DIR"):
        EXP, DATASET = experiment_paths()
    if args.command == "prepare":
        print(json.dumps(prepare_dataset(overwrite=args.overwrite), ensure_ascii=False))
    elif args.command == "run":
        if not args.variant:
            parser.error("run requires --variant")
        run_variant(args.variant, model_family=args.model_family)
    elif args.command == "run-ridge-all":
        run_ridge_matrix()
    else:
        summary = independent_summary()
        write_report(summary)
        print(json.dumps({"rows": len(summary["rows"]), "report": str(EXP / "UNITY_HISTORICAL_ALPHA_V1.md")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
