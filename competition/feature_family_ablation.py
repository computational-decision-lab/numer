"""Run a reproducible, read-only all-minus-feature-family Numerai scout."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from competition import diagnostic_feature_sample_runner as runner
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores


ROOT = Path(__file__).resolve().parents[1]
FEATURES_JSON = runner.FEATURES_JSON
BASELINE_PREDICTIONS = ROOT / "local_research/diagnostic_feature_sample_2x2_20261109/predictions/all_150k.parquet"
FAMILY_PREFIXES = {
    "intelligence": "feature_intelligence_",
    "charisma": "feature_charisma_",
    "strength": "feature_strength_",
    "dexterity": "feature_dexterity_",
    "constitution": "feature_constitution_",
    "wisdom": "feature_wisdom_",
    "agility": "feature_agility_",
    "endurance": "feature_endurance_",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def feature_group(name: str, all_features: list[str], payload: dict[str, Any]) -> list[str]:
    if name == "signals":
        selected = list(payload["feature_sets"]["signals"])
    elif name == "non_medium":
        medium = set(payload["feature_sets"]["medium"])
        selected = [feature for feature in all_features if feature not in medium and feature != "feature_country"]
    elif name in FAMILY_PREFIXES:
        selected = [feature for feature in all_features if feature.startswith(FAMILY_PREFIXES[name])]
    else:
        raise ValueError(f"unknown feature group: {name}")
    selected = [feature for feature in selected if feature in set(all_features)]
    if not selected:
        raise ValueError(f"feature group {name!r} resolved to no official features")
    return selected


def _same_support(candidate: pd.DataFrame, baseline: pd.DataFrame) -> None:
    for label, frame in (("candidate", candidate), ("baseline", baseline)):
        required = {"id", "era", "target_jupiter_60", "prediction"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{label} prediction is missing required columns")
        if frame.id.duplicated().any():
            raise ValueError(f"{label} prediction has duplicate ids")
    left = candidate[["id", "era", "target_jupiter_60"]].sort_values("id").reset_index(drop=True)
    right = baseline[["id", "era", "target_jupiter_60"]].sort_values("id").reset_index(drop=True)
    if not left.equals(right):
        raise ValueError("candidate and baseline OOF support/target differ")


def _write_paired_report(
    *,
    output_dir: Path,
    candidate_name: str,
    candidate_path: Path,
    baseline_path: Path,
    group_name: str,
    group_features: list[str],
    all_features: list[str],
) -> dict[str, Any]:
    candidate = pd.read_parquet(candidate_path)
    baseline = pd.read_parquet(baseline_path)
    _same_support(candidate, baseline)
    benchmark = pd.read_parquet(runner.BENCHMARK)
    candidate_metrics = evaluate_predictions(candidate, benchmark)
    baseline_metrics = evaluate_predictions(baseline, benchmark)
    candidate_scores = per_era_scores(candidate, benchmark)
    baseline_scores = per_era_scores(baseline, benchmark)
    bmc_delta = moving_block_bootstrap_delta(
        candidate_scores["bmc"], baseline_scores["bmc"], block_length=13, seed=20261114
    )
    corr_delta = moving_block_bootstrap_delta(
        candidate_scores["corr"], baseline_scores["corr"], block_length=13, seed=20261115
    )
    fold_rows = []
    for fold, group in candidate_scores.groupby("cv_fold", sort=True):
        baseline_group = baseline_scores.loc[group.index]
        fold_rows.append({
            "fold": str(fold),
            "eras": int(len(group)),
            "candidate_bmc": float(group["bmc"].mean()),
            "baseline_bmc": float(baseline_group["bmc"].mean()),
            "delta_bmc": float((group["bmc"] - baseline_group["bmc"]).mean()),
        })
    result = {
        "version": "feature-family-ablation-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "consumed_development_diagnostic_selection_ineligible",
        "target": "target_jupiter_60",
        "group_removed": group_name,
        "removed_feature_count": len(group_features),
        "candidate_feature_count_including_non_numeric": len(all_features) - len(group_features),
        "candidate": candidate_name,
        "baseline": baseline_path.stem,
        "candidate_metrics": candidate_metrics,
        "baseline_metrics": baseline_metrics,
        "paired_bmc_delta": bmc_delta,
        "paired_corr_delta": corr_delta,
        "folds": fold_rows,
        "support": {
            "rows": int(len(candidate)),
            "eras": int(candidate.era.nunique()),
            "first_era": int(candidate.era.astype(int).min()),
            "last_era": int(candidate.era.astype(int).max()),
            "exact_support_match": True,
        },
        "hashes": {
            "candidate_predictions_sha256": sha256_file(candidate_path),
            "baseline_predictions_sha256": sha256_file(baseline_path),
            "candidate_config_sha256": sha256_file(output_dir / "configs" / f"{candidate_name}.json"),
        },
        "interpretation": {
            "bmc_is_official_nmmc": False,
            "period_is_fresh_independent_test": False,
            "production_promotion": False,
            "submission_performed": False,
            "stake_performed": False,
        },
    }
    (output_dir / "ablation_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    bmc_ci = bmc_delta["interval"]
    corr_ci = corr_delta["interval"]
    lines = [
        f"# Feature-family ablation: all minus {group_name}",
        "",
        "This is a same-support scout on consumed 2019–2023 development OOF. It does not establish fresh Alpha, NMMC, or production readiness.",
        "",
        f"- Removed `{len(group_features)}` of `{len(all_features)}` official feature columns.",
        f"- Candidate / baseline: `{candidate_name}` / `{baseline_path.stem}`.",
        f"- Support: `{len(candidate):,}` rows across `{candidate.era.nunique()}` eras; exact target and key alignment passed.",
        "",
        "| Model | CORR | BMC proxy | Last 200 BMC |",
        "|---|---:|---:|---:|",
        f"| {baseline_path.stem} baseline | {baseline_metrics['corr_mean']:.6f} | {baseline_metrics['bmc_mean']:.6f} | {baseline_metrics['bmc_last_200_eras']['mean']:.6f} |",
        f"| all minus {group_name} | {candidate_metrics['corr_mean']:.6f} | {candidate_metrics['bmc_mean']:.6f} | {candidate_metrics['bmc_last_200_eras']['mean']:.6f} |",
        "",
        f"Paired BMC delta (candidate minus baseline): `{bmc_delta['mean_delta']:+.6f}`, 95% 13-era block interval `[{bmc_ci[0]:+.6f}, {bmc_ci[1]:+.6f}]`.",
        f"Paired CORR delta: `{corr_delta['mean_delta']:+.6f}`, 95% 13-era block interval `[{corr_ci[0]:+.6f}, {corr_ci[1]:+.6f}]`.",
        "",
        "| Fold | Eras | Candidate BMC | Baseline BMC | Delta |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in fold_rows:
        lines.append(f"| {row['fold']} | {row['eras']} | {row['candidate_bmc']:+.6f} | {row['baseline_bmc']:+.6f} | {row['delta_bmc']:+.6f} |")
    lines += [
        "",
        "The score proxy is a single public LightGBM benchmark contribution, not official NMMC. This scout is selection-ineligible because it reuses consumed development data. Use it to prioritize a fresh, preregistered follow-up only.",
    ]
    (output_dir / "ABLATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def run_ablation(
    *,
    group_name: str,
    output_dir: Path,
    max_train_samples: int | None = 150_000,
    baseline_path: Path = BASELINE_PREDICTIONS,
) -> dict[str, Any]:
    payload = json.loads(FEATURES_JSON.read_text(encoding="utf-8"))
    all_features = list(payload["feature_sets"]["all"])
    removed = feature_group(group_name, all_features, payload)
    selected = [feature for feature in all_features if feature not in set(removed)]
    if not selected:
        raise ValueError("feature group removal left no input features")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "feature_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite feature manifest: {manifest_path}")
    manifest = {
        "version": "feature-family-ablation-manifest-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "feature_set": "all",
        "group_removed": group_name,
        "removed_features": removed,
        "selected_features": selected,
        "selected_features_sha256": hashlib.sha256(json.dumps(selected, separators=(",", ":")).encode()).hexdigest(),
        "features_json_sha256": sha256_file(FEATURES_JSON),
        "raw_all_support_sha256": sha256_file(runner.ALL_DATA),
        "benchmark_sha256": sha256_file(runner.BENCHMARK),
        "target": "target_jupiter_60",
        "validation_folds": runner.FOLDS,
        "embargo_eras": 13,
        "max_train_samples": None if max_train_samples is None else int(max_train_samples),
        "sample_selection": "stable id hash from diagnostic_feature_sample_runner",
        "period_status": "consumed_development_diagnostic_selection_ineligible",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    runner.EXPERIMENT = output_dir
    runner._prepare_dirs()
    sample_label = "full" if max_train_samples is None else f"{max_train_samples // 1000}k"
    candidate_name = f"all_minus_{group_name}_{sample_label}"
    feature_set_name = f"diagnostic_all_minus_{group_name}"
    runner.FEATURE_SET_NAMES["all"] = feature_set_name
    runner._load_feature_sets = lambda: {"medium": selected, "all": selected}
    runner.ALL_DATA = ROOT / "local_research/diagnostic_feature_sample_2x2_20261109/datasets/all_support.parquet"
    result = runner._run_cell(
        candidate_name,
        feature_set_name,
        runner.ALL_DATA,
        max_train_samples,
    )
    paired = _write_paired_report(
        output_dir=output_dir,
        candidate_name=candidate_name,
        candidate_path=output_dir / "predictions" / f"{candidate_name}.parquet",
        baseline_path=baseline_path,
        group_name=group_name,
        group_features=removed,
        all_features=all_features,
    )
    paired["feature_manifest_sha256"] = sha256_file(manifest_path)
    result_path = output_dir / "ablation_result.json"
    result_path.write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")
    return paired


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, help="signals, non_medium, or one anonymous family")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-train-samples", type=int, default=150_000)
    parser.add_argument("--full", action="store_true", help="use every eligible training row")
    parser.add_argument("--baseline", type=Path, default=BASELINE_PREDICTIONS)
    args = parser.parse_args()
    if args.full and args.max_train_samples != 150_000:
        parser.error("--full cannot be combined with a non-default --max-train-samples")
    max_train_samples = None if args.full else args.max_train_samples
    result = run_ablation(
        group_name=args.group,
        output_dir=args.output_dir,
        max_train_samples=max_train_samples,
        baseline_path=args.baseline,
    )
    print(json.dumps({"candidate": result["candidate"], "paired_bmc_delta": result["paired_bmc_delta"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
