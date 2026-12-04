"""Read-only OOF complementarity and fixed-weight blend diagnostics.

This module consumes only audited OOF stores.  It never fits a meta learner,
chooses a production weight, or claims official NMMC.  The fixed grid is
predeclared as 100/0, 90/10, 80/20 and 70/30 core/satellite rank blends so the
result can be reviewed without an unrestricted weight search.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from competition.oof_quality import audit_oof_quality
from competition.oof_store import (
    OOF_SCHEMA_VERSION,
    reject_unmatured_targets,
    sha256_file,
    validate_oof_frame,
)
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores


TARGET = "target_jupiter_60"
BENCHMARK = "lgbm_jupiter_60"
FIXED_SATELLITE_WEIGHTS = (0.0, 0.10, 0.20, 0.30)


def _read_store(path: str | Path) -> tuple[pd.DataFrame, dict[str, object]]:
    path = Path(path)
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    if not manifest_path.is_file():
        raise ValueError(f"OOF manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != OOF_SCHEMA_VERSION:
        raise ValueError(f"unsupported OOF schema: {path}")
    if manifest.get("sha256") != sha256_file(path):
        raise ValueError(f"OOF store hash does not match manifest: {path}")
    if not manifest.get("require_target"):
        raise ValueError(f"OOF store is not an evaluation store: {path}")
    frame = validate_oof_frame(pd.read_parquet(path), require_target=True)
    if len(frame) != manifest.get("rows"):
        raise ValueError(f"OOF row count does not match manifest: {path}")
    cutoff = manifest.get("target_maturity_cutoff")
    if not cutoff:
        raise ValueError(f"OOF store has no maturity cutoff: {path}")
    reject_unmatured_targets(frame, cutoff)
    if frame["model_id"].nunique() != 1:
        raise ValueError(f"OOF store must contain one model_id: {path}")
    return frame, manifest


def _support_join(paths: Sequence[str | Path]) -> tuple[pd.DataFrame, dict[str, object], dict[str, pd.DataFrame]]:
    if len(paths) < 2:
        raise ValueError("at least two OOF stores are required")
    frames: dict[str, pd.DataFrame] = {}
    manifests: dict[str, object] = {}
    for path in paths:
        frame, manifest = _read_store(path)
        model = str(frame["model_id"].iloc[0])
        if model in frames:
            raise ValueError(f"duplicate model_id across stores: {model}")
        frames[model] = frame
        manifests[model] = manifest

    models = list(frames)
    reference = frames[models[0]].set_index(["date", "numerai_ticker"]).sort_index()
    required_reference = reference[["target", "target_name", "dataset_version", "validation_fold"]].copy()
    if "benchmark_prediction" not in reference:
        raise ValueError("OOF stores must contain benchmark_prediction for BMC diagnostics")
    required_reference["benchmark_prediction"] = reference["benchmark_prediction"]
    if "era" in reference:
        required_reference["era"] = reference["era"]
    joined = required_reference.copy()
    for model in models:
        frame = frames[model].set_index(["date", "numerai_ticker"]).sort_index()
        if not frame.index.equals(reference.index):
            raise ValueError("OOF stores must have identical (date, numerai_ticker) support")
        for column in ("target", "target_name", "dataset_version", "validation_fold"):
            if not frame[column].equals(required_reference[column]):
                raise ValueError(f"OOF {column} differs for model {model}")
        if not frame["benchmark_prediction"].equals(required_reference["benchmark_prediction"]):
            raise ValueError(f"benchmark_prediction differs for model {model}")
        if "era" in required_reference and not frame["era"].equals(required_reference["era"]):
            raise ValueError(f"era differs for model {model}")
        joined[model] = frame["prediction"]
    joined = joined.reset_index()
    if "era" not in joined:
        joined["era"] = joined["date"].factorize(sort=True)[0]
    joined["id"] = joined["date"].dt.strftime("%Y-%m-%d") + ":" + joined["numerai_ticker"]
    if joined["id"].duplicated().any():
        raise ValueError("canonical id is duplicated after OOF support join")
    return joined, manifests, frames


def _score(joined: pd.DataFrame, prediction: pd.Series) -> tuple[dict[str, object], pd.DataFrame]:
    prediction_frame = joined[["id", "era", "target"]].rename(columns={"target": TARGET})
    prediction_frame["prediction"] = prediction.to_numpy(dtype="float64")
    benchmark = joined[["id", "era", "benchmark_prediction"]].rename(
        columns={"benchmark_prediction": BENCHMARK}
    )
    summary = evaluate_predictions(prediction_frame, benchmark)
    scores = per_era_scores(prediction_frame, benchmark)
    return summary, scores


def _rank_by_date(joined: pd.DataFrame, models: Iterable[str]) -> pd.DataFrame:
    ranked = joined[["date", *models]].copy()
    ranked[list(models)] = ranked.groupby("date", sort=False)[list(models)].rank(method="average", pct=True)
    return ranked


def run_diagnostic(
    paths: Sequence[str | Path],
    *,
    core_model: str,
    block_length: int = 13,
    n_resamples: int = 2000,
) -> dict[str, object]:
    """Run model-level, pairwise and fixed-weight diagnostics."""
    quality = audit_oof_quality(paths)
    joined, manifests, _ = _support_join(paths)
    models = [str(model) for model in quality["models"]]
    if core_model not in models:
        raise ValueError(f"core model is absent from stores: {core_model}")
    model_metrics: list[dict[str, object]] = []
    score_by_model: dict[str, pd.DataFrame] = {}
    summary_by_model: dict[str, dict[str, object]] = {}
    for model in models:
        summary, scores = _score(joined, joined[model])
        summary_by_model[model] = summary
        score_by_model[model] = scores
        core_scores = score_by_model.get(core_model)
        paired = None
        if core_scores is not None and model != core_model:
            paired = moving_block_bootstrap_delta(
                scores["bmc"], core_scores["bmc"], block_length=block_length, n_resamples=n_resamples
            )
        model_metrics.append(
            {
                "model_id": model,
                "corr_mean": summary["corr_mean"],
                "bmc_mean": summary["bmc_mean"],
                "bmc_last_200": summary["bmc_last_200_eras"]["mean"],
                "benchmark_spearman_mean": summary["spearman_with_benchmark_mean"],
                "rows": summary["coverage"]["prediction_rows"],
                "dates": summary["coverage"]["n_eras"],
                "paired_bmc_delta_vs_core": paired,
                "governance_status": manifests[model].get("governance_status", "unclassified"),
                "selection_eligible": bool(manifests[model].get("selection_eligible", False)),
            }
        )

    ranked = _rank_by_date(joined, models).set_index(joined.index)
    core_scores = score_by_model[core_model]
    blend_rows: list[dict[str, object]] = []
    blend_scores: dict[str, pd.DataFrame] = {}
    satellites = [model for model in models if model != core_model]
    for satellite in satellites:
        for satellite_weight in FIXED_SATELLITE_WEIGHTS:
            name = f"{core_model}__{satellite}__satellite_{satellite_weight:.2f}"
            mixed = (1.0 - satellite_weight) * ranked[core_model] + satellite_weight * ranked[satellite]
            final_rank = mixed.groupby(joined["date"], sort=False).rank(method="average", pct=True)
            summary, scores = _score(joined, final_rank)
            delta = moving_block_bootstrap_delta(
                scores["bmc"], core_scores["bmc"], block_length=block_length, n_resamples=n_resamples
            )
            blend_scores[name] = scores
            blend_rows.append(
                {
                    "name": name,
                    "core_model": core_model,
                    "satellite_model": satellite,
                    "satellite_weight": satellite_weight,
                    "core_weight": 1.0 - satellite_weight,
                    "corr_mean": summary["corr_mean"],
                    "bmc_mean": summary["bmc_mean"],
                    "bmc_last_200": summary["bmc_last_200_eras"]["mean"],
                    "benchmark_spearman_mean": summary["spearman_with_benchmark_mean"],
                    "paired_bmc_delta_vs_core": delta,
                    "production_authorized": False,
                }
            )

    return {
        "diagnostic_version": "oof-ensemble-diagnostic-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "selection_performed": False,
        "core_model": core_model,
        "fixed_satellite_weights": list(FIXED_SATELLITE_WEIGHTS),
        "models": models,
        "contract": quality["contract"],
        "governance": {
            "selection_eligible": False,
            "status": "consumed_development_diagnostic",
            "note": "All stores overlap the consumed 2019-2023 development period; no row authorizes promotion.",
        },
        "official_metrics": {
            "nmmc": "unavailable",
            "ncorr": "unavailable",
            "neutral_churn": "unavailable",
            "note": "Offline BMC is a benchmark proxy and is not official NMMC.",
        },
        "oof_quality": quality,
        "model_metrics": model_metrics,
        "fixed_weight_blends": blend_rows,
    }


def render_markdown(result: dict[str, object]) -> str:
    lines = [
        "# OOF and Ensemble Readiness",
        "",
        f"Created UTC: `{result['created_utc']}`  ",
        f"Core model: `{result['core_model']}`  ",
        "Status: `read-only diagnostic; selection and promotion disabled`",
        "",
        "The stores have identical date/ticker support and mature `target_jupiter_60` labels, but all rows come from the consumed 2019-2023 development period. BMC is an offline contribution proxy; official NMMC, NCORR and Neutral Churn are unavailable here.",
        "",
        "## Model diagnostics",
        "",
        "| Model | CORR | BMC proxy | Last 200 BMC | Benchmark Spearman | Paired BMC delta vs core |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in result["model_metrics"]:
        delta = row["paired_bmc_delta_vs_core"]
        delta_text = "—" if delta is None else f"{delta['mean_delta']:.6f} [{delta['interval'][0]:.6f}, {delta['interval'][1]:.6f}]"
        lines.append(
            f"| `{row['model_id']}` | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200']:.6f} | {row['benchmark_spearman_mean']:.6f} | {delta_text} |"
        )
    lines.extend([
        "",
        "## Fixed-weight core/satellite blends",
        "",
        "The only tested weights are the predeclared satellite weights 0%, 10%, 20% and 30%. Each component is ranked cross-sectionally by date before blending and the final blend is ranked again.",
        "",
        "| Satellite | Weight | CORR | BMC proxy | Paired BMC delta vs core |",
        "|---|---:|---:|---:|---|",
    ])
    for row in result["fixed_weight_blends"]:
        delta = row["paired_bmc_delta_vs_core"]
        lines.append(
            f"| `{row['satellite_model']}` | {row['satellite_weight']:.2f} | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {delta['mean_delta']:.6f} [{delta['interval'][0]:.6f}, {delta['interval'][1]:.6f}] |"
        )
    lines.extend([
        "",
        "## Decision",
        "",
        "No production candidate is selected. The grid is a complementarity diagnostic only; all rows are selection-ineligible because their labels and predictions were generated from an already consumed development window. A positive interval here would still require fresh prospective shadow evidence and official NMMC before promotion.",
        "",
    ])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--core-model", default="lgbm_raw_control")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--block-length", type=int, default=13)
    parser.add_argument("--n-resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    paths = [args.oof_dir / f"{model}.parquet" for model in args.models] if args.models else sorted(args.oof_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no OOF parquet files under {args.oof_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = run_diagnostic(paths, core_model=args.core_model, block_length=args.block_length, n_resamples=args.n_resamples)
    (args.output_dir / "oof_quality.json").write_text(json.dumps(result["oof_quality"], indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    (args.output_dir / "fixed_weight_grid.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    pd.DataFrame(result["model_metrics"]).to_csv(args.output_dir / "model_metrics.csv", index=False)
    pd.DataFrame(result["fixed_weight_blends"]).to_csv(args.output_dir / "fixed_weight_grid.csv", index=False)
    (args.output_dir / "OOF_AND_ENSEMBLE_READINESS.md").write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "models": len(result["models"]), "blends": len(result["fixed_weight_blends"]), "selection_performed": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
