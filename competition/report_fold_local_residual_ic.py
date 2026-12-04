#!/usr/bin/env python3
"""Compare fold-local residual-IC candidates with the consumed all-feature control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
REPO = ROOT / "example-scripts"
if str(REPO / "numerai") not in sys.path:
    sys.path.insert(0, str(REPO / "numerai"))

from competition.historical_alpha_validation import centered_block_bootstrap_pvalue, holm_adjust
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores


def _summary(predictions: pd.DataFrame, benchmark: pd.DataFrame) -> dict[str, Any]:
    return evaluate_predictions(predictions, benchmark)


def build_report(
    *,
    experiment_dir: Path,
    baseline_path: Path,
    benchmark_path: Path,
    bootstrap_resamples: int = 10_000,
) -> dict[str, Any]:
    baseline_path = Path(baseline_path)
    benchmark_path = Path(benchmark_path)
    experiment_dir = Path(experiment_dir)
    for path in (baseline_path, benchmark_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    baseline = pd.read_parquet(baseline_path)
    benchmark = pd.read_parquet(benchmark_path)
    baseline_metrics = _summary(baseline, benchmark)
    baseline_era = per_era_scores(baseline, benchmark)
    candidate_paths = sorted((experiment_dir / "predictions").glob("residual_ic_k*.parquet"))
    if not candidate_paths:
        raise FileNotFoundError("no residual-IC candidate prediction parquet files found")

    candidates: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for candidate_path in candidate_paths:
        candidate = pd.read_parquet(candidate_path)
        metrics = _summary(candidate, benchmark)
        candidate_era = per_era_scores(candidate, benchmark)
        if not candidate_era.index.equals(baseline_era.index):
            raise ValueError(f"candidate support does not match all_full baseline: {candidate_path.name}")
        bmc_delta = candidate_era["bmc"] - baseline_era["bmc"]
        corr_delta = candidate_era["corr"] - baseline_era["corr"]
        seed = 20261109 + int(candidate_path.stem.removeprefix("residual_ic_k"))
        bmc_interval = moving_block_bootstrap_delta(
            candidate_era["bmc"], baseline_era["bmc"], block_length=13,
            seed=seed, n_resamples=bootstrap_resamples,
        )
        corr_interval = moving_block_bootstrap_delta(
            candidate_era["corr"], baseline_era["corr"], block_length=13,
            seed=seed + 1, n_resamples=bootstrap_resamples,
        )
        p_value = centered_block_bootstrap_pvalue(
            bmc_delta, block_length=13, seed=seed + 2, n_resamples=bootstrap_resamples
        )
        raw_p_values.append(p_value)
        fold_deltas = {}
        for fold, group in candidate_era.groupby("cv_fold", sort=True):
            fold_base = baseline_era.loc[group.index]
            fold_deltas[str(int(fold))] = {
                "eras": int(len(group)),
                "candidate_bmc_mean": float(group["bmc"].mean()),
                "baseline_bmc_mean": float(fold_base["bmc"].mean()),
                "bmc_delta": float((group["bmc"] - fold_base["bmc"]).mean()),
                "candidate_corr_mean": float(group["corr"].mean()),
                "baseline_corr_mean": float(fold_base["corr"].mean()),
                "corr_delta": float((group["corr"] - fold_base["corr"]).mean()),
            }
        candidates.append(
            {
                "candidate": candidate_path.stem,
                "feature_count": int(candidate_path.stem.removeprefix("residual_ic_k")),
                "metrics": metrics,
                "paired_bmc_delta": {
                    "mean": float(bmc_delta.mean()),
                    "interval": bmc_interval["interval"],
                    "raw_p_value": p_value,
                    "block_length": 13,
                    "n_resamples": bootstrap_resamples,
                    "seed": seed,
                },
                "paired_corr_delta": {
                    "mean": float(corr_delta.mean()),
                    "interval": corr_interval["interval"],
                    "block_length": 13,
                    "n_resamples": bootstrap_resamples,
                    "seed": seed + 1,
                },
                "folds": fold_deltas,
                "prediction_path": str(candidate_path.resolve()),
            }
        )
    adjusted = holm_adjust(raw_p_values)
    for candidate, adjusted_p in zip(candidates, adjusted, strict=True):
        candidate["paired_bmc_delta"]["holm_adjusted_p_value"] = adjusted_p
    return {
        "version": "fold-local-residual-ic-comparison-v1",
        "period_status": "consumed_development_diagnostic",
        "selection_eligible": False,
        "production_promotion": False,
        "official_nmmc_available": False,
        "interpretation": (
            "All validation eras are consumed development data. Public-benchmark BMC is an offline proxy, "
            "not official NMMC. Four K values were compared; p-values are Holm-adjusted across those four candidates."
        ),
        "baseline": {
            "name": "all_full",
            "prediction_path": str(baseline_path.resolve()),
            "metrics": baseline_metrics,
        },
        "candidates": candidates,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]["metrics"]
    fold_ids = sorted(
        {fold for row in payload["candidates"] for fold in row["folds"]},
        key=lambda value: int(value),
    )
    lines = [
        "# Fold-local residual-IC selection: consumed-development diagnostic",
        "",
        "The feature lists are selected independently inside each training fold using only training eras with public benchmark coverage. Model fitting uses each fold's complete training support. This reuses consumed 2019–2023 development labels and is not independent validation.",
        "",
        "`BMC` is contribution against the supplied public LightGBM benchmark. It is an offline proxy, not official NMMC (Numerai Meta Model Contribution).",
        "",
        "## Results",
        "",
        "| Candidate | Features | CORR | BMC proxy | Last 200 BMC | Paired BMC delta vs all_full | 95% block interval | Holm p |"
        + "".join(f" Fold {fold} delta |" for fold in fold_ids),
        "|---|---:|---:|---:|---:|---:|---|---:|"
        + "".join("---:|" for _ in fold_ids),
    ]
    for row in payload["candidates"]:
        bmc = row["paired_bmc_delta"]
        lines.append(
            f"| `{row['candidate']}` | {row['feature_count']} | {row['metrics']['corr_mean']:+.6f} | "
            f"{row['metrics']['bmc_mean']:+.6f} | {row['metrics']['bmc_last_200_eras']['mean']:+.6f} | "
            f"{bmc['mean']:+.6f} | [{bmc['interval'][0]:+.6f}, {bmc['interval'][1]:+.6f}] | "
                f"{bmc['holm_adjusted_p_value']:.4f} |"
                + "".join(
                    f" {row['folds'][fold]['bmc_delta']:+.6f} |"
                    if fold in row["folds"]
                    else " n/a |"
                    for fold in fold_ids
                )
        )
    lines.extend(
        [
            "",
            f"Baseline `all_full`: CORR {baseline['corr_mean']:+.6f}, BMC proxy {baseline['bmc_mean']:+.6f}, last-200 BMC {baseline['bmc_last_200_eras']['mean']:+.6f}.",
            "",
            "## Interpretation",
            "",
            "The K sweep is a diagnostic of whether training-only residual-IC ranking can reduce feature count while retaining benchmark contribution. The K with the highest mean is not automatically a winner: paired intervals, fold consistency, drawdown, prediction correlation and prospective mature evidence still govern promotion.",
            "",
            "All candidates must remain research-only. Do not submit or replace the Champion based on these results.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=ROOT / "local_research/fold_local_residual_ic_selection_20261109")
    parser.add_argument("--baseline", type=Path, default=ROOT / "local_research/diagnostic_feature_sample_2x2_20261109/predictions/all_full.parquet")
    parser.add_argument("--benchmark", type=Path, default=REPO / "numerai/v6.0/jupiter_cpu/development_benchmark.parquet")
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    args = parser.parse_args()
    payload = build_report(
        experiment_dir=args.experiment_dir,
        baseline_path=args.baseline,
        benchmark_path=args.benchmark,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    json_path = args.experiment_dir / "comparison.json"
    markdown_path = args.experiment_dir / "experiment.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(markdown_path), "candidate_count": len(payload["candidates"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
