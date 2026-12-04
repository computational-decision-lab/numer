"""Same-support Ridge controls for the staged multi-horizon candidates.

This runner reuses the materialized 16-feature horizon-rank dataset and the
same chronological folds as ``multi_horizon_alpha_validation``.  It exists to
separate feature-family evidence from the LightGBM model class.  It never
changes the hosted Champion or submits predictions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import pandas as pd

from competition.multi_horizon_alpha_validation import (
    ADJACENT_PAIRS,
    EXP as SOURCE_EXP,
    TARGET,
    _feature_scope,
    _prediction_keys,
    _raw_feature_scope,
    candidate_features,
    sha256_file,
)
from competition.scoring import max_drawdown, moving_block_bootstrap_delta, per_era_scores


ROOT = Path(__file__).resolve().parents[1]
EXP = SOURCE_EXP / "ridge_model_comparison_v1"
DATASET = SOURCE_EXP / "multi_horizon_dataset.parquet"
BENCHMARK = ROOT / "example-scripts/numerai/v6.0/jupiter_cpu/development_benchmark.parquet"
CANDIDATES = [
    "ridge_raw_control",
    *[f"ridge_hist_rank_{left}w_plus_{right}w" for left, right in ADJACENT_PAIRS],
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _base_name(candidate: str) -> str:
    return candidate.removeprefix("ridge_")


def _config(candidate: str, features: list[str]) -> dict[str, Any]:
    return {
        "data": {
            "data_version": "v6.0",
            "feature_set": candidate,
            "target_col": TARGET,
            "era_col": "era",
            "id_col": "id",
            "full_data_path": str(DATASET),
            "benchmark_data_path": str(BENCHMARK),
            "benchmark_model": "lgbm_jupiter_60",
            "embargo_eras": 13,
        },
        "preprocessing": {"nan_missing_all_twos": False, "missing_value": 2.0},
        "model": {
            "type": "RidgeControl",
            "params": {"alpha": 1000.0},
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
        "output": {"results_name": candidate, "baselines_dir": str(ROOT / "example-scripts/numerai/agents/baselines")},
    }


def _feature_mapping() -> dict[str, list[str]]:
    base = candidate_features(_feature_scope())
    return {f"ridge_{name}": features for name, features in base.items() if name == "raw_control" or "_plus_" in name}


def run_candidate(candidate: str) -> None:
    mapping = _feature_mapping()
    if candidate not in mapping:
        raise ValueError(f"unknown Ridge candidate: {candidate}")
    if not DATASET.is_file():
        raise FileNotFoundError(DATASET)
    config_dir = EXP / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{candidate}.json"
    config_path.write_text(json.dumps(_config(candidate, mapping[candidate]), indent=2) + "\n", encoding="utf-8")
    repo = ROOT / "example-scripts/numerai"
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(ROOT))
    from agents.code.modeling.utils import pipeline as pipeline_module
    from agents.code.modeling.utils.pipeline import run_training

    original = pipeline_module.load_features
    pipeline_module.load_features = lambda _napi, _version, feature_set: mapping[feature_set]
    try:
        predictions, result_path = run_training(config_path, output_dir_override=EXP)
    finally:
        pipeline_module.load_features = original
    local_prediction = EXP / "predictions" / f"{candidate}.parquet"
    local_result = EXP / "results" / f"{candidate}.json"
    local_prediction.parent.mkdir(parents=True, exist_ok=True)
    local_result.parent.mkdir(parents=True, exist_ok=True)
    if Path(predictions).resolve() != local_prediction.resolve():
        shutil.copy2(predictions, local_prediction)
    if Path(result_path).resolve() != local_result.resolve():
        shutil.copy2(result_path, local_result)
    print(json.dumps({"candidate": candidate, "predictions": str(local_prediction), "result": str(local_result)}), flush=True)


def summarize() -> dict[str, Any]:
    paths = {candidate: EXP / "predictions" / f"{candidate}.parquet" for candidate in CANDIDATES}
    missing = [candidate for candidate, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing Ridge predictions: {missing}")
    benchmark = pd.read_parquet(BENCHMARK)
    baseline = pd.read_parquet(paths["ridge_raw_control"])
    baseline_keys = _prediction_keys(baseline)
    baseline_scores = per_era_scores(baseline, benchmark)
    mapping = _feature_mapping()
    rows: list[dict[str, Any]] = []
    for candidate, path in paths.items():
        prediction = pd.read_parquet(path)
        if not _prediction_keys(prediction).equals(baseline_keys):
            raise ValueError(f"{candidate} does not cover exact Ridge support")
        scores = per_era_scores(prediction, benchmark)
        delta = moving_block_bootstrap_delta(scores["bmc"], baseline_scores["bmc"], block_length=13, seed=20261107)
        fold_metrics = {}
        for fold, fold_scores in scores.groupby("cv_fold", sort=False):
            base_fold = baseline_scores[baseline_scores["cv_fold"] == fold]
            fold_metrics[str(fold)] = {
                "bmc_mean": float(fold_scores["bmc"].mean()),
                "bmc_delta_vs_ridge_raw": float(fold_scores["bmc"].mean() - base_fold["bmc"].mean()),
                "corr_mean": float(fold_scores["corr"].mean()),
            }
        rows.append({
            "candidate": candidate,
            "feature_count": len(mapping[candidate]),
            "generated_feature_count": len(mapping[candidate]) - len(_raw_feature_scope()),
            "oof_rows": int(scores["rows"].sum()),
            "oof_eras": int(len(scores)),
            "corr_mean": float(scores["corr"].mean()),
            "bmc_mean": float(scores["bmc"].mean()),
            "bmc_last_200_mean": float(scores["bmc"].tail(200).mean()),
            "avg_corr_with_benchmark": float(scores["spearman_with_benchmark"].mean()),
            "prediction_corr_with_ridge_raw": float(prediction["prediction"].corr(baseline["prediction"])),
            "paired_bmc_delta_vs_ridge_raw": float(delta["mean_delta"]),
            "paired_bmc_delta_interval": delta["interval"],
            "bmc_drawdown": max_drawdown(scores["bmc"]),
            "prediction_sha256": sha256_file(path),
            "per_fold": fold_metrics,
        })
    return {
        "version": "multi-horizon-model-comparison-v1",
        "created_utc": _utc_now(),
        "target": TARGET,
        "model": "RidgeControl alpha=1000",
        "benchmark": str(BENCHMARK),
        "rows": rows,
        "selection_status": "consumed development diagnostic; no production promotion",
    }


def write_report(summary: dict[str, Any]) -> Path:
    lines = [
        "# Multi-Horizon Model Incremental Contribution v2",
        "",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "This is a same-support Ridge control round for the adjacent horizon candidates. It uses the consumed development window, so it cannot establish fresh Alpha or official NMMC.",
        "",
        "| Candidate | Added features | CORR | BMC proxy | Last 200 BMC | Avg corr with benchmark | Delta vs Ridge raw | 95% CI | Prediction corr with Ridge raw |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in summary["rows"]:
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        lines.append(
            f"| `{row['candidate']}` | {row['generated_feature_count']} | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | {row['avg_corr_with_benchmark']:.6f} | {row['paired_bmc_delta_vs_ridge_raw']:+.6f} | {interval} | {row['prediction_corr_with_ridge_raw']:.6f} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "The Ridge round is a model-class control, not a second production candidate. Positive or negative differences are interpreted only alongside the LightGBM round and its uncertainty. The 52+104 Ridge interval is positive in this consumed sample, while the other intervals cross zero; the consumed-period gate still keeps every row at research status.",
        "",
        "The next decision requires a prospective shadow period. No model upload, submission, staking or Champion replacement is performed by this report.",
    ]
    output = EXP / "MODEL_INCREMENTAL_CONTRIBUTION_V2.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def write_combined_model_report(ridge_summary: dict[str, Any]) -> Path:
    """Join LightGBM and Ridge results without selecting a production model."""
    light_path = SOURCE_EXP / "multi_horizon_summary.json"
    light = json.loads(light_path.read_text(encoding="utf-8"))
    light_rows = {row["candidate"]: row for row in light["rows"]}
    lines = [
        "# Model Incremental Contribution v2",
        "",
        "This report compares the same pre-registered adjacent-horizon features under LightGBM and Ridge on identical consumed development support. It is an offline diagnostic; BMC proxy is not official NMMC and no production promotion is authorized.",
        "",
        "| Candidate | LightGBM BMC | LightGBM delta | Ridge BMC | Ridge delta | LightGBM CORR | Ridge CORR | Ridge 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in ridge_summary["rows"]:
        candidate = row["candidate"].removeprefix("ridge_")
        if candidate == "raw_control":
            continue
        lrow = light_rows[candidate]
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        lines.append(
            f"| `{candidate}` | {lrow['bmc_mean']:.6f} | {lrow['paired_bmc_delta_vs_raw']:+.6f} | {row['bmc_mean']:.6f} | {row['paired_bmc_delta_vs_ridge_raw']:+.6f} | {lrow['corr_mean']:.6f} | {row['corr_mean']:.6f} | {interval} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "The adjacent horizon family is not purely a LightGBM artifact: Ridge shows positive development-period deltas for all four pairs, with the 52+104 pair's paired interval above zero in this consumed sample. That result still requires prospective confirmation and is not evidence of official Meta Model contribution. The LightGBM pairs have larger absolute BMC proxy gains, consistent with nonlinear interactions or model capacity, but their intervals cross zero.",
        "",
        "Next action: generate exact-support shadow predictions for the strongest pair candidates on a new Jupiter round and wait for target maturity. Keep the hosted Champion unchanged.",
    ]
    output = SOURCE_EXP / "MODEL_INCREMENTAL_CONTRIBUTION_V2.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def run_all() -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    for candidate in CANDIDATES:
        if not (EXP / "predictions" / f"{candidate}.parquet").is_file():
            run_candidate(candidate)
    summary = summarize()
    (EXP / "ridge_model_comparison_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(write_report(summary)),
        "combined_report": str(write_combined_model_report(summary)),
        "summary": str(EXP / "ridge_model_comparison_summary.json"),
    }, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "run-all", "summarize"])
    parser.add_argument("--candidate", choices=CANDIDATES)
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.candidate is None:
            parser.error("run requires --candidate")
        run_candidate(args.candidate)
    elif args.command == "summarize":
        summary = summarize()
        (EXP / "ridge_model_comparison_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(write_report(summary)), "combined_report": str(write_combined_model_report(summary))}, ensure_ascii=False))
    else:
        run_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
