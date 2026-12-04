"""Same-support LightGBM ablation for full-universe Unity history ranks.

This runner consumes the blockwise rank tiles produced by
``multi_horizon_universe_runner``. It evaluates each pre-registered input
horizon independently against the frozen 350-feature raw Unity control, using
the same consumed-development OOF folds and benchmark contract as the v1 study.
Results are diagnostics only; BMC is not official NMMC and no candidate can
change the hosted Champion.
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

from competition.alpha_discovery import AlphaRegistry, render_registry_report
from competition.alpha_discovery_engine import record_diagnostic_evidence
from competition.historical_alpha_validation import centered_block_bootstrap_pvalue, holm_adjust
from competition.multi_horizon_universe_runner import (
    DEFAULT_HORIZONS,
    TARGET,
    assemble_candidate_dataset,
    sha256_file,
)
from competition.scoring import (
    max_drawdown,
    moving_block_bootstrap_delta,
    per_era_scores,
)


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "example-scripts"
EXPERIMENT = ROOT / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108"
TILE_DIR = EXPERIMENT / "rank_tiles"
SAMPLE = REPO / "numerai/v6.0/jupiter_cpu/scale.parquet"
BENCHMARK = REPO / "numerai/v6.0/jupiter_cpu/development_benchmark.parquet"
FEATURE_MANIFEST = ROOT / "storage/datasets/v6.0/features.json"
RAW_CONTROL = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107/predictions/raw_control.parquet"
REGISTRY_SOURCE = ROOT / "docs/research/MULTIDIMENSIONAL_ALPHA_REGISTRY_20261108.json"
RANK_MANIFEST = TILE_DIR / "manifest.json"
COVERAGE_AUDIT = EXPERIMENT / "HORIZON_COVERAGE_AUDIT.json"
HORIZONS = DEFAULT_HORIZONS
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


def raw_features() -> list[str]:
    payload = json.loads(FEATURE_MANIFEST.read_text(encoding="utf-8"))
    features = [str(value) for value in payload["feature_sets"]["medium"] if value != "feature_country"]
    if len(features) != 350 or len(set(features)) != 350:
        raise ValueError(f"expected 350 unique numeric medium features, found {len(features)}")
    return features


def candidate_features(horizon: int, features: Sequence[str] | None = None) -> list[str]:
    if int(horizon) not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}")
    base = list(raw_features() if features is None else features)
    if not base or len(set(base)) != len(base):
        raise ValueError("base features must be nonempty and unique")
    return [*base, *(f"{feature}__hist_rank_{int(horizon)}w" for feature in base)]


def candidate_name(horizon: int) -> str:
    return f"unity350_hist_rank_{int(horizon)}w"


def _config(horizon: int, data_path: Path, feature_list: Sequence[str]) -> dict[str, Any]:
    name = candidate_name(horizon)
    return {
        "data": {
            "data_version": "v6.0",
            "feature_set": name,
            "target_col": TARGET,
            "era_col": "era",
            "id_col": "id",
            "full_data_path": str(data_path),
            "benchmark_data_path": str(BENCHMARK),
            "benchmark_model": "lgbm_jupiter_60",
            "embargo_eras": 13,
        },
        "preprocessing": {"nan_missing_all_twos": False, "missing_value": 2.0},
        "model": {
            "type": "LGBMRegressor",
            "params": MODEL_CONFIG,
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
        "research_contract": {
            "target": TARGET,
            "horizon_is_input_lookback_weeks": True,
            "feature_count": len(feature_list),
            "raw_feature_count": 350,
            "generated_feature_count": 350,
            "period_status": "consumed_development_diagnostic",
            "selection_eligible": False,
        },
    }


def _dataset_path(horizon: int) -> Path:
    return EXPERIMENT / "datasets" / f"{candidate_name(horizon)}.parquet"


def materialize_candidate_dataset(horizon: int, *, allow_run: bool = False) -> dict[str, Any]:
    output = _dataset_path(horizon)
    if output.is_file():
        manifest = output.with_suffix(output.suffix + ".manifest.json")
        if not manifest.is_file():
            raise ValueError(f"dataset exists without a manifest: {output}")
        return json.loads(manifest.read_text(encoding="utf-8"))
    if not allow_run:
        raise PermissionError("candidate dataset assembly requires allow_run=True")
    EXPERIMENT.joinpath("datasets").mkdir(parents=True, exist_ok=True)
    return assemble_candidate_dataset(
        sample_parquet=SAMPLE,
        tile_dir=TILE_DIR,
        output_parquet=output,
        horizons=(horizon,),
        dates_per_chunk=8,
        allow_run=True,
    )


def run_candidate(horizon: int, *, allow_run: bool = False) -> dict[str, Any]:
    if not allow_run:
        raise PermissionError("model training requires allow_run=True")
    name = candidate_name(horizon)
    feature_list = candidate_features(horizon)
    dataset = materialize_candidate_dataset(horizon, allow_run=True)
    config_dir = EXPERIMENT / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{name}.json"
    config_path.write_text(
        json.dumps(_config(horizon, Path(dataset["output"]["path"]), feature_list), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    sys.path.insert(0, str(REPO / "numerai"))
    sys.path.insert(0, str(ROOT))
    from agents.code.modeling.utils import pipeline as pipeline_module
    from agents.code.modeling.utils.pipeline import run_training

    original_loader = pipeline_module.load_features
    pipeline_module.load_features = lambda _napi, _version, feature_set: (
        feature_list if feature_set == name else original_loader(_napi, _version, feature_set)
    )
    try:
        predictions, result_path = run_training(config_path, output_dir_override=EXPERIMENT)
    finally:
        pipeline_module.load_features = original_loader

    local_prediction = EXPERIMENT / "predictions" / f"{name}.parquet"
    local_result = EXPERIMENT / "results" / f"{name}.json"
    local_prediction.parent.mkdir(parents=True, exist_ok=True)
    local_result.parent.mkdir(parents=True, exist_ok=True)
    if Path(predictions).resolve() != local_prediction.resolve():
        shutil.copy2(predictions, local_prediction)
    if Path(result_path).resolve() != local_result.resolve():
        shutil.copy2(result_path, local_result)
    result = {
        "candidate": name,
        "horizon_weeks": int(horizon),
        "feature_count": len(feature_list),
        "dataset": dataset["output"],
        "prediction_path": str(local_prediction),
        "prediction_sha256": sha256_file(local_prediction),
        "result_path": str(local_result),
        "config_path": str(config_path),
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def _prediction_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["id", "era"]].astype({"id": "string", "era": "string"}).sort_values(["era", "id"]).reset_index(drop=True)


def summarize() -> dict[str, Any]:
    prediction_dir = EXPERIMENT / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = prediction_dir / "raw_control.parquet"
    if not baseline_path.is_file():
        if not RAW_CONTROL.is_file():
            raise FileNotFoundError(f"raw control prediction is missing: {RAW_CONTROL}")
        shutil.copy2(RAW_CONTROL, baseline_path)
    baseline = pd.read_parquet(baseline_path)
    benchmark = pd.read_parquet(BENCHMARK)
    baseline_keys = _prediction_keys(baseline)
    baseline_scores = per_era_scores(baseline, benchmark)
    baseline_per_fold: dict[str, Any] = {}
    for fold, fold_scores in baseline_scores.groupby("cv_fold", sort=False):
        baseline_per_fold[str(fold)] = {
            "eras": int(len(fold_scores)),
            "corr_mean": float(fold_scores["corr"].mean()),
            "bmc_mean": float(fold_scores["bmc"].mean()),
        }
    baseline_summary = {
        "candidate": "raw_control",
        "feature_count": len(raw_features()),
        "oof_rows": int(baseline_scores["rows"].sum()),
        "oof_eras": int(len(baseline_scores)),
        "corr_mean": float(baseline_scores["corr"].mean()),
        "bmc_mean": float(baseline_scores["bmc"].mean()),
        "bmc_last_200_mean": float(baseline_scores["bmc"].tail(200).mean()),
        "avg_corr_with_benchmark": float(baseline_scores["spearman_with_benchmark"].mean()),
        "prediction_sha256": sha256_file(baseline_path),
        "per_fold": baseline_per_fold,
    }
    rows: list[dict[str, Any]] = []
    paired: dict[str, pd.Series] = {}
    for horizon in HORIZONS:
        name = candidate_name(horizon)
        path = prediction_dir / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"candidate prediction is missing: {path}")
        prediction = pd.read_parquet(path)
        if not _prediction_keys(prediction).equals(baseline_keys):
            raise ValueError(f"{name} does not cover the exact raw-control OOF support")
        scores = per_era_scores(prediction, benchmark)
        interval = moving_block_bootstrap_delta(scores["bmc"], block_length=13, seed=20261108 + horizon)
        delta = moving_block_bootstrap_delta(
            scores["bmc"], baseline_scores["bmc"], block_length=13, seed=20261108 + horizon
        )
        paired[name] = scores["bmc"] - baseline_scores["bmc"].reindex(scores.index)
        per_fold: dict[str, Any] = {}
        for fold, fold_scores in scores.groupby("cv_fold", sort=False):
            base_fold = baseline_scores[baseline_scores["cv_fold"] == fold]
            per_fold[str(fold)] = {
                "eras": int(len(fold_scores)),
                "corr_mean": float(fold_scores["corr"].mean()),
                "bmc_mean": float(fold_scores["bmc"].mean()),
                "bmc_delta_vs_raw": float(fold_scores["bmc"].mean() - base_fold["bmc"].mean()),
            }
        rows.append({
            "candidate": name,
            "horizon_weeks": int(horizon),
            "raw_feature_count": 350,
            "generated_feature_count": 350,
            "total_feature_count": 700,
            "oof_rows": int(scores["rows"].sum()),
            "oof_eras": int(len(scores)),
            "corr_mean": float(scores["corr"].mean()),
            "bmc_mean": float(scores["bmc"].mean()),
            "bmc_last_200_mean": float(scores["bmc"].tail(200).mean()),
            "avg_corr_with_benchmark": float(scores["spearman_with_benchmark"].mean()),
            "prediction_corr_with_raw": float(prediction["prediction"].corr(baseline["prediction"])),
            "bmc_bootstrap_interval": interval["interval"],
            "paired_bmc_delta_vs_raw": delta["mean_delta"],
            "paired_bmc_delta_interval": delta["interval"],
            "paired_bmc_delta_positive_fraction": delta["bootstrap_positive_fraction"],
            "bmc_drawdown": max_drawdown(scores["bmc"]),
            "per_fold": per_fold,
            "prediction_sha256": sha256_file(path),
        })
    p_values = []
    for row in rows:
        p_value = centered_block_bootstrap_pvalue(
            paired[row["candidate"]],
            block_length=13,
            seed=20261108 + row["horizon_weeks"],
        )
        row["bootstrap_pvalue"] = p_value
        p_values.append(p_value)
    for row, adjusted in zip(rows, holm_adjust(p_values)):
        row["holm_adjusted_pvalue"] = adjusted
    rank_tiles: dict[str, Any] | None = None
    if RANK_MANIFEST.is_file():
        rank_manifest = json.loads(RANK_MANIFEST.read_text(encoding="utf-8"))
        rank_tiles = {
            "manifest_path": str(RANK_MANIFEST),
            "manifest_sha256": sha256_file(RANK_MANIFEST),
            "status": rank_manifest.get("status"),
            "tile_count": len(rank_manifest.get("tiles", [])),
            "runtime_seconds": float(sum(float(tile.get("elapsed_seconds", 0.0)) for tile in rank_manifest.get("tiles", []))),
            "sample_rows": int(rank_manifest.get("sample_rows", 0)),
            "feature_count": len(rank_manifest.get("features", [])),
        }
    coverage_audit: dict[str, Any] | None = None
    if COVERAGE_AUDIT.is_file():
        coverage_payload = json.loads(COVERAGE_AUDIT.read_text(encoding="utf-8"))
        coverage_audit = {
            "path": str(COVERAGE_AUDIT),
            "sha256": sha256_file(COVERAGE_AUDIT),
            "version": coverage_payload.get("version"),
            "sample": coverage_payload.get("sample"),
            "oof_predictions": coverage_payload.get("oof_predictions"),
            "coverage": coverage_payload.get("coverage", []),
            "oof_coverage": coverage_payload.get("oof_coverage"),
        }
    return {
        "version": "multi-horizon-full-universe-validation-v1",
        "created_utc": _utc_now(),
        "target": TARGET,
        "data_version": "Unity v6.0",
        "feature_universe": {"declared_medium": 351, "numeric_medium": 350},
        "horizons_weeks": list(HORIZONS),
        "model": {"type": "LightGBM", "params": MODEL_CONFIG, "max_train_samples": 150000, "seed": 20261104},
        "cv": {"folds": [[836, 939], [940, 1096]], "embargo_eras": 13},
        "benchmark": str(BENCHMARK),
        "raw_control_prediction_sha256": sha256_file(baseline_path),
        "raw_control": baseline_summary,
        "rows": rows,
        "rank_tiles": rank_tiles,
        "coverage_audit": coverage_audit,
        "evidence_scope": "consumed 2019-2023 development diagnostic; no fresh independent holdout",
        "metric_policy": "CORR and BMC proxy; never substitute BMC for official NMMC",
        "selection_status": "diagnostic_only_no_production_promotion",
    }


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Unity Full-Universe Multi-Horizon Rank Ablation",
        "",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "This evaluates the five pre-registered lookback horizons over all 350 eligible Unity v6 medium numeric features. The target remains `target_jupiter_60`; the 2019-2023 OOF period is consumed development data and is not fresh independent evidence.",
        "",
        "| Candidate | Total features | OOF rows | Eras | CORR | BMC proxy | Last 200 BMC | Delta vs raw | 95% paired CI | Holm p | Prediction corr with raw |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    raw_control = summary.get("raw_control")
    if raw_control:
        lines.append(
            f"| `raw control` | {raw_control['feature_count']} | {raw_control['oof_rows']} | {raw_control['oof_eras']} | {raw_control['corr_mean']:.6f} | {raw_control['bmc_mean']:.6f} | {raw_control['bmc_last_200_mean']:.6f} | +0.000000 | [0.000000, 0.000000] | n/a | 1.000000 |"
        )
    for row in summary["rows"]:
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        lines.append(
            f"| `{row['horizon_weeks']}w` | {row['total_feature_count']} | {row['oof_rows']} | {row['oof_eras']} | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | {row['paired_bmc_delta_vs_raw']:+.6f} | {interval} | {row['holm_adjusted_pvalue']:.6f} | {row['prediction_corr_with_raw']:.6f} |"
        )
    if summary.get("rank_tiles"):
        rank_tiles = summary["rank_tiles"]
        lines += [
            "",
            "## Materialization and Coverage",
            "",
            f"The complete rank run used `{rank_tiles['feature_count']}` numeric features in `{rank_tiles['tile_count']}` tiles, with `{rank_tiles['sample_rows']:,}` rows per tile. Total tile runtime was `{rank_tiles['runtime_seconds']:.1f}` seconds. The hash-checked coverage audit is `{COVERAGE_AUDIT}` (SHA-256 `{summary.get('coverage_audit', {}).get('sha256', 'not generated')}`).",
        ]
        if summary.get("coverage_audit"):
            sample = summary["coverage_audit"].get("sample") or {}
            oof = summary["coverage_audit"].get("oof_predictions") or {}
            lines += [
                "",
                f"Full-input coverage spans `{sample.get('date_start', 'unknown')}` to `{sample.get('date_end', 'unknown')}`. OOF coverage uses the exact `{oof.get('rows', 0):,}` unique raw-control prediction IDs; use that cohort when interpreting the OOF BMC results.",
            ]
            lines += [
                "",
                "| Horizon | Full-input cell coverage | Full-input row-all | OOF cell coverage | OOF row-all |",
                "|---:|---:|---:|---:|---:|",
            ]
            oof_by_horizon = {
                row["horizon_weeks"]: row
                for row in (summary["coverage_audit"].get("oof_coverage") or [])
            }
            for coverage in summary["coverage_audit"]["coverage"]:
                oof_coverage = oof_by_horizon.get(coverage["horizon_weeks"])
                oof_cell = f"{oof_coverage['cell_coverage']:.2%}" if oof_coverage else "unmeasured"
                oof_all = f"{oof_coverage['row_all_coverage']:.2%}" if oof_coverage else "unmeasured"
                lines.append(
                    f"| `{coverage['horizon_weeks']}w` | {coverage['cell_coverage']:.2%} | {coverage['row_all_coverage']:.2%} | {oof_cell} | {oof_all} |"
                )
    lines += [
        "",
        "## Interpretation",
        "",
        "BMC is an offline contribution proxy against the supplied benchmark, not official NMMC. The five comparisons use the same raw feature control, model configuration, OOF support, target, benchmark and embargo. Positive results remain exploratory because this period has already been used for development and selection.",
        "",
        "The paired 13-era block bootstrap and Holm adjustment describe these consumed-period diagnostics; they do not erase model-selection bias or establish future performance. No candidate is uploaded, submitted, staked or promoted.",
        "",
        "## Fold Stability",
        "",
        "| Candidate | Fold | Eras | CORR | BMC proxy | Delta vs raw |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if raw_control:
        for fold, metrics in raw_control["per_fold"].items():
            lines.append(
                f"| `raw control` | {fold} | {metrics['eras']} | {metrics['corr_mean']:.6f} | {metrics['bmc_mean']:.6f} | +0.000000 |"
            )
    for row in summary["rows"]:
        for fold, metrics in row["per_fold"].items():
            lines.append(
                f"| `{row['horizon_weeks']}w` | {fold} | {metrics['eras']} | {metrics['corr_mean']:.6f} | {metrics['bmc_mean']:.6f} | {metrics['bmc_delta_vs_raw']:+.6f} |"
            )
    lines += [
        "",
        "## Decision",
        "",
        "A horizon may be retained for prospective shadow research only if its benefit is not confined to one fold and its paired interval and multiple-testing result are reported. Production qualification still requires new mature shadow evidence and official NMMC.",
    ]
    return "\n".join(lines) + "\n"


def write_summary(summary: dict[str, Any]) -> tuple[Path, Path]:
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    json_path = EXPERIMENT / "UNITY_HISTORICAL_ALPHA_V2_FULL_350_SUMMARY.json"
    report_path = EXPERIMENT / "UNITY_HISTORICAL_ALPHA_V2_FULL_350.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(render_report(summary), encoding="utf-8")
    return json_path, report_path


def write_executed_registry(summary: dict[str, Any], summary_path: Path) -> tuple[Path, Path]:
    """Attach full-universe OOF diagnostics without promoting any hypothesis."""
    registry = AlphaRegistry.read(REGISTRY_SOURCE)
    records = registry.records()
    oof_coverage_by_horizon = {
        int(row["horizon_weeks"]): row
        for row in ((summary.get("coverage_audit") or {}).get("oof_coverage") or [])
    }
    for row in summary["rows"]:
        matches = [
            record for record in records
            if record.family == "temporal"
            and record.transform == "hist_rank"
            and record.horizon_weeks == int(row["horizon_weeks"])
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one pre-registered history-rank record for {row['horizon_weeks']}w, found {len(matches)}"
            )
        record = matches[0]
        rank_coverage = oof_coverage_by_horizon.get(int(row["horizon_weeks"]))
        prediction_path = EXPERIMENT / "predictions" / f"{row['candidate']}.parquet"
        artifacts = [
            {"path": str(summary_path.resolve()), "sha256": sha256_file(summary_path)},
            {"path": str(prediction_path.resolve()), "sha256": sha256_file(prediction_path)},
        ]
        record_diagnostic_evidence(registry, {
            "alpha_id": record.alpha_id,
            "target": TARGET,
            "data_availability": "VERIFIED",
            "coverage": 1.0,
            "model_configuration": {
                "type": "LightGBM",
                "params": MODEL_CONFIG,
                "raw_feature_count": 350,
                "generated_feature_count": 350,
                "horizon_weeks": int(row["horizon_weeks"]),
                "prediction_support_coverage": 1.0,
                "rank_feature_oof_cell_coverage": rank_coverage["cell_coverage"] if rank_coverage else None,
                "rank_feature_oof_row_all_coverage": rank_coverage["row_all_coverage"] if rank_coverage else None,
            },
            "oof_results": {
                "genuinely_oos": True,
                "target_maturity": "MATURE",
                "rows": int(row["oof_rows"]),
                "eras": int(row["oof_eras"]),
                "prediction_support_coverage": 1.0,
                "rank_feature_oof_cell_coverage": rank_coverage["cell_coverage"] if rank_coverage else None,
                "rank_feature_oof_row_any_coverage": rank_coverage["row_any_coverage"] if rank_coverage else None,
                "rank_feature_oof_row_all_coverage": rank_coverage["row_all_coverage"] if rank_coverage else None,
                "folds": row["per_fold"],
                "corr_mean": row["corr_mean"],
                "bmc_proxy_mean": row["bmc_mean"],
                "bmc_proxy_last_200_mean": row["bmc_last_200_mean"],
                "evidence_scope": summary["evidence_scope"],
                "artifacts": artifacts,
            },
            "confidence_intervals": {
                "bmc_proxy": row["bmc_bootstrap_interval"],
                "paired_delta_vs_raw": row["paired_bmc_delta_interval"],
            },
            "time_block_stability": row["per_fold"],
            "model_correlation": row["prediction_corr_with_raw"],
            "incremental_contribution": row["paired_bmc_delta_vs_raw"],
            "multiple_testing_status": "ADJUSTED",
            "evidence_artifacts": artifacts,
            "notes": (
                "Full 350-feature history-rank OOF diagnostic on consumed development data. "
                "Registry coverage=1.0 is prediction-row support; missing input ranks are reported separately. "
                "BMC is a benchmark proxy; official NCORR/NMMC are unavailable. "
                "This evidence does not authorize validation, shadow, production, upload or submission."
            ),
        })
        registry.update_status(
            record.alpha_id,
            "RESEARCH",
            notes=(record.notes + " Full-universe execution evidence is attached in the v2 registry."),
        )

    output = EXPERIMENT / "ALPHA_REGISTRY_FULL_350_EXECUTED.json"
    report = EXPERIMENT / "ALPHA_REGISTRY_FULL_350_EXECUTED.md"
    registry.write(output, provenance={
        "source_registry": str(REGISTRY_SOURCE),
        "source_registry_sha256": sha256_file(REGISTRY_SOURCE),
        "summary": str(summary_path.resolve()),
        "summary_sha256": sha256_file(summary_path),
        "selection_status": "diagnostic_only_no_promotion",
    })
    report.write_text(
        render_registry_report(registry)
        + "\n`Coverage` in the table is the fraction of expected OOF prediction rows present. It is not the finite-value coverage of generated history-rank inputs; per-horizon rank input coverage is recorded in the JSON `model_configuration` / `oof_results` and in `HORIZON_COVERAGE_AUDIT.md`.\n",
        encoding="utf-8",
    )
    return output, report


def run_all(*, allow_run: bool = False) -> dict[str, Any]:
    if not allow_run:
        raise PermissionError("full-universe OOF model comparison requires allow_run=True")
    manifest_path = TILE_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"full-universe rank tiles are not complete: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or len(manifest.get("features", [])) != 350:
        raise ValueError("rank tile manifest is not a complete 350-feature run")
    for horizon in HORIZONS:
        candidate = candidate_name(horizon)
        prediction_path = EXPERIMENT / "predictions" / f"{candidate}.parquet"
        if not prediction_path.is_file():
            run_candidate(horizon, allow_run=True)
    summary = summarize()
    json_path, report_path = write_summary(summary)
    registry_path, registry_report = write_executed_registry(summary, json_path)
    print(json.dumps({
        "summary": str(json_path),
        "report": str(report_path),
        "registry": str(registry_path),
        "registry_report": str(registry_report),
    }, ensure_ascii=False))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["assemble", "train", "summarize", "run-all"])
    parser.add_argument("--horizon", type=int, choices=HORIZONS)
    parser.add_argument("--allow-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "assemble":
        if args.horizon is None:
            parser.error("assemble requires --horizon")
        result = materialize_candidate_dataset(args.horizon, allow_run=args.allow_run)
        print(json.dumps(result["output"], ensure_ascii=False))
    elif args.command == "train":
        if args.horizon is None:
            parser.error("train requires --horizon")
        result = run_candidate(args.horizon, allow_run=args.allow_run)
        print(json.dumps(result, ensure_ascii=False))
    elif args.command == "summarize":
        summary = summarize()
        json_path, report_path = write_summary(summary)
        registry_path, registry_report = write_executed_registry(summary, json_path)
        print(json.dumps({
            "summary": str(json_path),
            "report": str(report_path),
            "registry": str(registry_path),
            "registry_report": str(registry_report),
        }, ensure_ascii=False))
    else:
        run_all(allow_run=args.allow_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
