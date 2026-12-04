"""Validate current-era cross-sectional relative-position features.

The Unity medium fields are already coarse 0--4 ranks.  This module therefore
treats within-era percentile rank as a falsifiable normalization hypothesis,
not as automatically independent Alpha.  It uses the exact sampled support of
the existing multi-horizon experiment, computes each rank from the current
era only, and compares LightGBM and Ridge controls without changing the
official Jupiter-60 target or the hosted Champion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.alpha_discovery import AlphaRegistry, AlphaSpec, render_registry_report, sha256_file
from competition.historical_alpha_validation import centered_block_bootstrap_pvalue, holm_adjust
from competition.multi_horizon_alpha_validation import (
    BENCHMARK,
    BENCHMARK_COLUMN,
    DATASET as SOURCE_DATASET,
    EXP as PARENT_EXP,
    TARGET,
    _feature_scope,
    _raw_feature_scope,
)
from competition.scoring import max_drawdown, moving_block_bootstrap_delta, per_era_scores


ROOT = Path(__file__).resolve().parents[1]
EXP = PARENT_EXP / "cross_sectional_v1"
RANK_FEATURES = EXP / "cross_sectional_rank_350.parquet"
DATASET = EXP / "cross_sectional_dataset_bounded.parquet"
RAW_FEATURES = tuple(_raw_feature_scope())
RANK_FEATURE_SCOPE = tuple(_feature_scope())
ALL_RANK_COLUMNS = tuple(f"{feature}__cross_rank" for feature in RAW_FEATURES)
RANK_COLUMNS = tuple(f"{feature}__cross_rank" for feature in RANK_FEATURE_SCOPE)
MODEL_NAMES = ("lgbm", "ridge")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def cross_sectional_rank_frame(frame: pd.DataFrame, features: Sequence[str], *, group_col: str = "era") -> pd.DataFrame:
    """Return same-row within-group percentile ranks with average ties."""
    features = [str(value) for value in features]
    required = {"id", group_col, *features}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"frame is missing columns: {missing}")
    if frame[["id", group_col]].duplicated().any():
        raise ValueError("frame contains duplicate id/era keys")
    output = frame[["id", group_col]].copy()
    grouped = frame.groupby(group_col, sort=False, dropna=False)
    ranked_columns: dict[str, pd.Series] = {}
    for feature in features:
        ranked_columns[f"{feature}__cross_rank"] = grouped[feature].rank(method="average", pct=True).astype("float64")
    return pd.concat([output, pd.DataFrame(ranked_columns, index=frame.index)], axis=1)


def materialize_rank_features(*, overwrite: bool = False) -> dict[str, Any]:
    """Materialize all 350 current-era ranks on the existing exact support."""
    if RANK_FEATURES.exists() and not overwrite:
        manifest = RANK_FEATURES.with_suffix(RANK_FEATURES.suffix + ".manifest.json")
        if manifest.is_file():
            return json.loads(manifest.read_text(encoding="utf-8"))
    EXP.mkdir(parents=True, exist_ok=True)
    source = pd.read_parquet(SOURCE_DATASET, columns=["id", "era", *RAW_FEATURES])
    ranked = cross_sectional_rank_frame(source, RAW_FEATURES)
    if len(ranked) != len(source):
        raise RuntimeError("cross-sectional rank changed row count")
    if ranked[["id", "era"]].duplicated().any():
        raise RuntimeError("cross-sectional rank output contains duplicate keys")
    partial = RANK_FEATURES.with_suffix(RANK_FEATURES.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial rank file: {partial}")
    table = pa.Table.from_pandas(ranked, preserve_index=False)
    pq.write_table(table, partial, compression="zstd")
    if RANK_FEATURES.exists() and overwrite:
        RANK_FEATURES.unlink()
    partial.replace(RANK_FEATURES)
    metadata = {
        "version": "cross-sectional-alpha-materialization-v1",
        "created_utc": _utc_now(),
        "source": {"path": str(SOURCE_DATASET), "sha256": sha256_file(SOURCE_DATASET)},
        "output": {"path": str(RANK_FEATURES), "sha256": sha256_file(RANK_FEATURES), "rows": int(len(ranked))},
        "raw_features": list(RAW_FEATURES),
        "rank_features": list(ALL_RANK_COLUMNS),
        "bounded_model_rank_features": list(RANK_COLUMNS),
        "eras": int(ranked["era"].nunique()),
        "point_in_time_rule": "current era cross-section only; average ties; no target or future era values",
        "target": TARGET,
        "selection_status": "research_only",
    }
    RANK_FEATURES.with_suffix(RANK_FEATURES.suffix + ".manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def materialize_dataset(*, overwrite: bool = False) -> dict[str, Any]:
    """Join current-era ranks to the raw Unity training support."""
    if DATASET.exists() and not overwrite:
        manifest = DATASET.with_suffix(DATASET.suffix + ".manifest.json")
        if manifest.is_file():
            return json.loads(manifest.read_text(encoding="utf-8"))
    if not RANK_FEATURES.is_file():
        raise FileNotFoundError(RANK_FEATURES)
    # The source panel is wide enough that reading both sides into pandas can
    # exceed the host memory budget.  Rank materialization preserves source
    # row order, so stream aligned Parquet batches and verify keys per batch.
    source_columns = ["id", "era", TARGET, *RAW_FEATURES]
    source_pf = pq.ParquetFile(SOURCE_DATASET)
    rank_pf = pq.ParquetFile(RANK_FEATURES)
    batch_size = 32768
    source_batches = source_pf.iter_batches(batch_size=batch_size, columns=source_columns)
    rank_batches = rank_pf.iter_batches(batch_size=batch_size, columns=["id", "era", *RANK_COLUMNS])
    output_columns = ["id", "era", TARGET, *RAW_FEATURES, *RANK_COLUMNS]
    partial = DATASET.with_suffix(DATASET.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial dataset: {partial}")
    writer: pq.ParquetWriter | None = None
    written_rows = 0
    source_batch = next(source_batches, None)
    rank_batch = next(rank_batches, None)
    while source_batch is not None or rank_batch is not None:
        if source_batch is None or rank_batch is None:
            raise RuntimeError("cross-sectional rank join changed row count")
        if source_batch.num_rows != rank_batch.num_rows:
            raise RuntimeError("cross-sectional rank batches have different row counts")
        if not source_batch.column(0).equals(rank_batch.column(0)) or not source_batch.column(1).equals(rank_batch.column(1)):
            raise RuntimeError("cross-sectional rank keys are not aligned with source rows")
        combined = pa.RecordBatch.from_arrays(
            source_batch.columns + rank_batch.columns[2:],
            names=output_columns,
        )
        if writer is None:
            writer = pq.ParquetWriter(partial, combined.schema, compression="zstd")
        elif not combined.schema.equals(writer.schema, check_metadata=False):
            raise RuntimeError("cross-sectional dataset schema changed between batches")
        writer.write_table(pa.Table.from_batches([combined]))
        written_rows += combined.num_rows
        source_batch = next(source_batches, None)
        rank_batch = next(rank_batches, None)
    if writer is None or written_rows != source_pf.metadata.num_rows:
        if writer is not None:
            writer.close()
        if partial.exists():
            partial.unlink()
        raise RuntimeError("cross-sectional rank join produced incomplete support")
    writer.close()
    if DATASET.exists() and overwrite:
        DATASET.unlink()
    partial.replace(DATASET)
    metadata = {
        "version": "cross-sectional-alpha-dataset-v1",
        "created_utc": _utc_now(),
        "source": {"path": str(SOURCE_DATASET), "sha256": sha256_file(SOURCE_DATASET)},
        "ranks": {"path": str(RANK_FEATURES), "sha256": sha256_file(RANK_FEATURES)},
        "output": {"path": str(DATASET), "sha256": sha256_file(DATASET), "rows": int(written_rows)},
        "raw_features": list(RAW_FEATURES),
        "rank_features": list(RANK_COLUMNS),
        "rank_feature_scope": "pre-registered 16-feature temporal support",
        "target": TARGET,
        "validation_support": "identical multi-horizon sampled support; 350 raw features plus 16 bounded cross-ranks",
        "selection_status": "consumed development diagnostic only",
    }
    DATASET.with_suffix(DATASET.suffix + ".manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def candidate_features() -> dict[str, list[str]]:
    return {
        "raw_control": list(RAW_FEATURES),
        "cross_rank": [*RAW_FEATURES, *RANK_COLUMNS],
    }


def _model_config(model_name: str, features: Sequence[str]) -> dict[str, Any]:
    if model_name == "lgbm":
        model = {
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
        }
    elif model_name == "ridge":
        model = {"type": "RidgeControl", "params": {"alpha": 1000.0}}
    else:
        raise ValueError(f"unknown model: {model_name}")
    return {
        "data": {
            "data_version": "v6.0",
            "feature_set": "cross_rank",
            "target_col": TARGET,
            "era_col": "era",
            "id_col": "id",
            "full_data_path": str(DATASET),
            "benchmark_data_path": str(BENCHMARK),
            "benchmark_model": BENCHMARK_COLUMN,
            "embargo_eras": 13,
        },
        "preprocessing": {"nan_missing_all_twos": False, "missing_value": 2.0},
        "model": {**model, "x_groups": ["features"], "excluded_features": []},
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
            "results_name": "cross_rank",
            "baselines_dir": str(ROOT / "example-scripts/numerai/agents/baselines"),
        },
    }


def _model_exp(model_name: str) -> Path:
    return EXP / model_name


def _baseline_path(model_name: str) -> Path:
    if model_name == "lgbm":
        return PARENT_EXP / "predictions/raw_control.parquet"
    return PARENT_EXP / "ridge_model_comparison_v1/predictions/ridge_raw_control.parquet"


def run_model(model_name: str) -> None:
    if model_name not in MODEL_NAMES:
        raise ValueError(model_name)
    mapping = candidate_features()
    if not DATASET.is_file():
        raise FileNotFoundError(DATASET)
    model_exp = _model_exp(model_name)
    config_dir = model_exp / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "cross_rank.json"
    config_path.write_text(json.dumps(_model_config(model_name, mapping["cross_rank"]), indent=2) + "\n", encoding="utf-8")
    repo = ROOT / "example-scripts/numerai"
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(ROOT))
    from agents.code.modeling.utils import pipeline as pipeline_module
    from agents.code.modeling.utils.pipeline import run_training

    original = pipeline_module.load_features
    pipeline_module.load_features = lambda _napi, _version, feature_set: mapping[feature_set]
    try:
        predictions, result_path = run_training(config_path, output_dir_override=model_exp)
    finally:
        pipeline_module.load_features = original
    local_prediction = model_exp / "predictions/cross_rank.parquet"
    local_result = model_exp / "results/cross_rank.json"
    local_prediction.parent.mkdir(parents=True, exist_ok=True)
    local_result.parent.mkdir(parents=True, exist_ok=True)
    if Path(predictions).resolve() != local_prediction.resolve():
        shutil.copy2(predictions, local_prediction)
    if Path(result_path).resolve() != local_result.resolve():
        shutil.copy2(result_path, local_result)
    shutil.copy2(_baseline_path(model_name), model_exp / "predictions/raw_control.parquet")
    print(json.dumps({"model": model_name, "predictions": str(local_prediction), "result": str(local_result)}), flush=True)


def summarize_model(model_name: str) -> dict[str, Any]:
    model_exp = _model_exp(model_name)
    candidate_path = model_exp / "predictions/cross_rank.parquet"
    baseline_path = model_exp / "predictions/raw_control.parquet"
    if not candidate_path.is_file() or not baseline_path.is_file():
        raise FileNotFoundError(f"missing {model_name} predictions")
    benchmark = pd.read_parquet(BENCHMARK)
    candidate = pd.read_parquet(candidate_path)
    baseline = pd.read_parquet(baseline_path)
    keys = ["id", "era"]
    if not candidate[keys].astype(str).sort_values(keys).reset_index(drop=True).equals(
        baseline[keys].astype(str).sort_values(keys).reset_index(drop=True)
    ):
        raise ValueError(f"{model_name} candidate and baseline support differ")
    aligned_predictions = candidate[keys + ["prediction"]].merge(
        baseline[keys + ["prediction"]],
        on=keys,
        how="inner",
        validate="one_to_one",
        suffixes=("_candidate", "_raw"),
        sort=False,
    )
    if len(aligned_predictions) != len(candidate):
        raise ValueError(f"{model_name} candidate and baseline support differ after alignment")
    scores = per_era_scores(candidate, benchmark)
    baseline_scores = per_era_scores(baseline, benchmark)
    delta = moving_block_bootstrap_delta(scores["bmc"], baseline_scores["bmc"], block_length=13, seed=20261111)
    paired = scores["bmc"] - baseline_scores["bmc"].reindex(scores.index)
    folds = {}
    for fold, fold_scores in scores.groupby("cv_fold", sort=False):
        base_fold = baseline_scores[baseline_scores["cv_fold"] == fold]
        folds[str(fold)] = {
            "corr_mean": float(fold_scores["corr"].mean()),
            "bmc_mean": float(fold_scores["bmc"].mean()),
            "bmc_delta_vs_raw": float(fold_scores["bmc"].mean() - base_fold["bmc"].mean()),
        }
    p_value = centered_block_bootstrap_pvalue(paired, block_length=13, seed=20261111)
    return {
        "model": model_name,
        "candidate": "cross_rank",
        "target": TARGET,
        "feature_count": len(candidate_features()["cross_rank"]),
        "generated_feature_count": len(RANK_COLUMNS),
        "oof_rows": int(scores["rows"].sum()),
        "oof_eras": int(len(scores)),
        "raw_corr_mean": float(baseline_scores["corr"].mean()),
        "raw_bmc_mean": float(baseline_scores["bmc"].mean()),
        "raw_bmc_last_200_mean": float(baseline_scores["bmc"].tail(200).mean()),
        "raw_avg_corr_with_benchmark": float(baseline_scores["spearman_with_benchmark"].mean()),
        "corr_mean": float(scores["corr"].mean()),
        "bmc_mean": float(scores["bmc"].mean()),
        "bmc_last_200_mean": float(scores["bmc"].tail(200).mean()),
        "avg_corr_with_benchmark": float(scores["spearman_with_benchmark"].mean()),
        "prediction_corr_with_raw": float(
            aligned_predictions["prediction_candidate"].corr(aligned_predictions["prediction_raw"])
        ),
        "paired_bmc_delta_vs_raw": float(delta["mean_delta"]),
        "paired_bmc_delta_interval": delta["interval"],
        "bootstrap_pvalue": float(p_value),
        "bmc_drawdown": max_drawdown(scores["bmc"]),
        "per_fold": folds,
        "prediction_sha256": sha256_file(candidate_path),
        "selection_status": "consumed development diagnostic; no production promotion",
    }


def write_report(summary: dict[str, Any]) -> Path:
    lines = [
        "# Cross-Sectional Relative Position Alpha Report v1",
        "",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "This experiment materializes current-era percentile ranks for all 350 raw Unity numeric fields, then evaluates a bounded candidate that adds the 16 fields in the pre-registered temporal-support block to the same 350-feature raw control. Because the inputs are already 0--4 ordinal ranks, this is a normalization hypothesis and may be a monotonic re-encoding rather than independent information. The target remains `target_jupiter_60`; all results are consumed-period diagnostics.",
        "",
        "| Model | Candidate | Added features | CORR | BMC proxy | Last 200 BMC | Avg corr with benchmark | Paired delta | 95% CI | Prediction corr with raw | p-value |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in summary["rows"]:
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        lines.append(
            f"| `{row['model']}` | `raw_control` | 0 | {row['raw_corr_mean']:.6f} | {row['raw_bmc_mean']:.6f} | {row['raw_bmc_last_200_mean']:.6f} | {row['raw_avg_corr_with_benchmark']:.6f} | — | — | 1.000000 | — |"
        )
        lines.append(
            f"| `{row['model']}` | `{row['candidate']}` | {row['generated_feature_count']} | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | {row['avg_corr_with_benchmark']:.6f} | {row['paired_bmc_delta_vs_raw']:+.6f} | {interval} | {row['prediction_corr_with_raw']:.6f} | {row['bootstrap_pvalue']:.6f} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "The raw Unity contract has no point-in-time sector or peer group map, so this experiment does not claim sector-relative Alpha. It only tests same-date cross-sectional normalization. All candidates overlap the consumed development ledger; BMC is an offline benchmark proxy, not official NMMC. No candidate is validated, uploaded, submitted, staked or promoted.",
        "",
        "The initial all-350-rank model exceeded the available memory budget and was terminated by the host. The bounded run above keeps the full raw control and adds only the 16 pre-registered rank features; this resource decision is part of the experiment record and does not imply that the omitted 334 ranks were validated.",
        "",
        "## Fold diagnostics",
        "",
    ]
    for row in summary["rows"]:
        lines.append(f"- `{row['model']}`: " + ", ".join(f"fold {fold} delta {metrics['bmc_delta_vs_raw']:+.6f}" for fold, metrics in row["per_fold"].items()))
    lines += [
        "",
        "## Decision",
        "",
        "Keep this family at `RESEARCH` pending a fresh prospective shadow period. If the rank candidate does not improve outside the consumed window, reject it as a redundant re-encoding. Sector/peer relative Alpha remains blocked until a reviewed point-in-time group map exists.",
    ]
    report = EXP / "CROSS_SECTIONAL_ALPHA_REPORT_V1.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def write_registry(summary: dict[str, Any]) -> Path:
    """Record the executed hypothesis without authorizing promotion."""
    source = PARENT_EXP / "alpha_registry.json"
    registry = AlphaRegistry.read(source)
    alpha_id = AlphaRegistry.make_id(
        family="cross_sectional",
        horizon_weeks=None,
        source="Unity",
        transform="current_era_percentile_rank",
        feature_template="+".join(RANK_COLUMNS),
        experiment_id="unity_cross_sectional_alpha_v1",
    )
    record = AlphaSpec(
        alpha_id=alpha_id,
        family="cross_sectional",
        horizon_weeks=None,
        source="Unity",
        transform="current_era_percentile_rank",
        hypothesis="Within-era relative position may add information beyond the raw Unity ordinal levels.",
        feature_template="+".join(RANK_COLUMNS),
        official_target=TARGET,
        experiment_id="unity_cross_sectional_alpha_v1",
        notes="Bounded 16-feature execution; all 350 ranks were materialized. Same-date normalization only; no sector/peer map.",
    )
    if not any(existing.alpha_id == alpha_id for existing in registry.records()):
        registry.add(record)
    row = next(item for item in summary["rows"] if item["model"] == "lgbm")
    registry.update_status(
        alpha_id,
        "RESEARCH",
        notes=(
            "Executed in CROSS_SECTIONAL_ALPHA_REPORT_V1.md; LightGBM paired BMC delta "
            f"{row['paired_bmc_delta_vs_raw']:.6f}, CI [{row['paired_bmc_delta_interval'][0]:.6f}, "
            f"{row['paired_bmc_delta_interval'][1]:.6f}]. Consumed-period diagnostic only."
        ),
    )
    output = EXP / "alpha_registry_cross_sectional_executed.json"
    registry.write(
        output,
        provenance={
            "source_registry": str(source),
            "summary": str(EXP / "cross_sectional_summary.json"),
            "status_policy": "cross-sectional hypothesis is RESEARCH; no validation or production authorization",
        },
    )
    report = EXP / "ALPHA_REGISTRY_CROSS_SECTIONAL_EXECUTED.md"
    report.write_text(render_registry_report(registry), encoding="utf-8")
    return report


def run_all() -> None:
    rank = materialize_rank_features()
    print(json.dumps({"event": "cross_rank_ready", "rows": rank["output"]["rows"], "sha256": rank["output"]["sha256"]}), flush=True)
    dataset = materialize_dataset()
    print(json.dumps({"event": "cross_dataset_ready", "rows": dataset["output"]["rows"], "sha256": dataset["output"]["sha256"]}), flush=True)
    rows = []
    for model_name in MODEL_NAMES:
        if not (_model_exp(model_name) / "predictions/cross_rank.parquet").is_file():
            run_model(model_name)
        rows.append(summarize_model(model_name))
    summary = {"version": "cross-sectional-alpha-validation-v1", "created_utc": _utc_now(), "rows": rows, "target": TARGET, "official_nmmc": "unavailable"}
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "cross_sectional_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(write_report(summary)), "registry": str(write_registry(summary)), "summary": str(EXP / "cross_sectional_summary.json")}, ensure_ascii=False), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["materialize", "run", "run-all", "summarize"])
    parser.add_argument("--model", choices=MODEL_NAMES)
    args = parser.parse_args(argv)
    if args.command == "materialize":
        print(json.dumps({"ranks": materialize_rank_features(), "dataset": materialize_dataset()}, ensure_ascii=False))
    elif args.command == "run":
        if args.model is None:
            parser.error("run requires --model")
        run_model(args.model)
    elif args.command == "summarize":
        rows = [summarize_model(model_name) for model_name in MODEL_NAMES]
        summary = {"version": "cross-sectional-alpha-validation-v1", "created_utc": _utc_now(), "rows": rows, "target": TARGET, "official_nmmc": "unavailable"}
        (EXP / "cross_sectional_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(write_report(summary)), "registry": str(write_registry(summary))}, ensure_ascii=False))
    else:
        run_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
