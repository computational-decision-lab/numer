"""Quality diagnostics for audited, cross-fitted Numerai prediction stores.

This module summarizes per-date CORR and optional benchmark-contribution
proxy, stability across eras/folds/calendar years, bootstrap intervals and
prediction diversity. It does not choose features, thresholds or ensemble
weights. Official NCORR, NMMC and Neutral Churn remain unavailable unless a
separate matching official scoring adapter is supplied.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from competition.oof_quality import audit_oof_quality
from competition.oof_store import merge_oof_stores
from competition.scoring import moving_block_bootstrap_delta, per_era_scores


def _summary(values: pd.Series) -> dict[str, object]:
    values = values.astype(float)
    standard_deviation = float(values.std(ddof=0))
    equity = pd.concat([pd.Series([0.0]), values.reset_index(drop=True).cumsum()], ignore_index=True)
    drawdown = float((equity.cummax() - equity).max())
    return {
        "mean": float(values.mean()),
        "std": standard_deviation,
        "sharpe": float(values.mean() / standard_deviation) if standard_deviation else None,
        "max_drawdown": drawdown,
        "n_dates": int(len(values)),
        "positive_date_fraction": float((values > 0).mean()),
    }


def _overlaps_consumed(dates: pd.Series, periods_path: str | Path) -> list[dict[str, str]]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required to read consumed periods") from exc
    payload = yaml.safe_load(Path(periods_path).read_text(encoding="utf-8")) or {}
    overlaps = []
    for period in payload.get("periods", []):
        if period.get("status") not in {
            "consumed_for_development_and_selection",
            "revealed_locked_do_not_reuse",
            "do_not_select_until_label_maturity_audit",
        }:
            continue
        start = pd.Timestamp(period["start"], tz="UTC")
        end = pd.Timestamp(period["end"], tz="UTC")
        selected = dates.between(start, end, inclusive="both")
        if selected.any():
            overlaps.append({
                "period_id": str(period["id"]),
                "first_overlap": dates.loc[selected].min().date().isoformat(),
                "last_overlap": dates.loc[selected].max().date().isoformat(),
            })
    return overlaps


def _as_scoring_frames(frame: pd.DataFrame, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    subset = frame.loc[frame.model_id == model, [
        "date", "numerai_ticker", "target", "prediction", "benchmark_prediction", "validation_fold"
    ]].copy()
    if subset["benchmark_prediction"].isna().any():
        raise ValueError("benchmark predictions are incomplete for BMC proxy scoring")
    composite_id = subset["date"].dt.strftime("%Y-%m-%d") + "::" + subset["numerai_ticker"]
    era = subset["date"].dt.strftime("%Y-%m-%d")
    predictions = pd.DataFrame({
        "id": composite_id,
        "era": era,
        "target": subset["target"].to_numpy(),
        "prediction": subset["prediction"].to_numpy(),
        "cv_fold": subset["validation_fold"].to_numpy(),
    })
    benchmark = pd.DataFrame({
        "id": composite_id,
        "era": era,
        "benchmark_prediction": subset["benchmark_prediction"].to_numpy(),
    })
    return predictions, benchmark


def audit_alpha_quality(
    paths: Sequence[str | Path],
    *,
    periods_path: str | Path,
    block_length: int = 13,
    n_resamples: int = 2000,
    seed: int = 1337,
) -> dict[str, object]:
    """Evaluate audited OOF models without making an automatic selection."""
    diversity = audit_oof_quality(paths)
    merged = merge_oof_stores(paths, require_target=True)
    if "benchmark_prediction" not in merged:
        benchmark_available = False
        merged["benchmark_prediction"] = pd.NA
    else:
        benchmark_available = bool(merged["benchmark_prediction"].notna().all())

    consumed_overlaps = _overlaps_consumed(merged["date"], periods_path)
    per_model = {}
    per_date_payload = {}
    for model in diversity["models"]:
        if not benchmark_available:
            subset = merged.loc[merged.model_id == model]
            corr_rows = []
            from numerai_tools.scoring import numerai_corr

            for date, group in subset.groupby("date", sort=True):
                values = numerai_corr(group[["prediction"]].reset_index(drop=True), group["target"].reset_index(drop=True)).iloc[0]
                corr_rows.append({"date": date, "corr": float(values), "validation_fold": group["validation_fold"].iloc[0]})
            scores = pd.DataFrame(corr_rows).set_index("date").sort_index()
            scores["bmc"] = pd.NA
        else:
            predictions, benchmark = _as_scoring_frames(merged, model)
            scores = per_era_scores(
                predictions,
                benchmark,
                target_col="target",
                prediction_col="prediction",
                benchmark_col="benchmark_prediction",
                era_col="era",
                id_col="id",
            )
            scores.index = pd.to_datetime(scores.index, format="mixed", utc=True)
            folds = merged.loc[merged.model_id == model].groupby("date")["validation_fold"].first()
            scores["validation_fold"] = folds.reindex(scores.index).to_numpy()

        model_result: dict[str, object] = {
            "corr": _summary(scores["corr"]),
            "benchmark_contribution_proxy": _summary(scores["bmc"].dropna()) if scores["bmc"].notna().any() else "unavailable",
            "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable", "neutral_churn": "unavailable"},
            "by_validation_fold": {},
            "by_calendar_year": {},
        }
        for fold, group in scores.groupby("validation_fold", sort=True):
            model_result["by_validation_fold"][str(fold)] = {
                "corr": _summary(group["corr"]),
                "benchmark_contribution_proxy": _summary(group["bmc"].dropna()) if group["bmc"].notna().any() else "unavailable",
            }
        for year, group in scores.groupby(scores.index.year, sort=True):
            model_result["by_calendar_year"][str(year)] = {
                "corr": _summary(group["corr"]),
                "benchmark_contribution_proxy": _summary(group["bmc"].dropna()) if group["bmc"].notna().any() else "unavailable",
            }
        if len(scores) >= block_length:
            model_result["corr_block_bootstrap_vs_zero"] = moving_block_bootstrap_delta(
                scores["corr"], block_length=block_length, seed=seed, n_resamples=n_resamples
            )
            if scores["bmc"].notna().all():
                model_result["bmc_proxy_block_bootstrap_vs_zero"] = moving_block_bootstrap_delta(
                    scores["bmc"], block_length=block_length, seed=seed, n_resamples=n_resamples
                )
        per_model[model] = model_result
        per_date_payload[model] = [
            {
                "date": pd.Timestamp(date).isoformat(),
                "corr": float(row["corr"]),
                "benchmark_contribution_proxy": float(row["bmc"]) if pd.notna(row["bmc"]) else None,
                "validation_fold": str(row["validation_fold"]),
            }
            for date, row in scores.iterrows()
        ]

    return {
        "audit_version": "alpha-quality-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "selection_allowed": not consumed_overlaps,
        "selection_block_reason": "overlaps consumed or unresolved periods" if consumed_overlaps else None,
        "consumed_period_overlaps": consumed_overlaps,
        "benchmark_proxy_available": benchmark_available,
        "diversity_audit": diversity,
        "per_model": per_model,
        "per_date_scores": per_date_payload,
        "selection": "not_performed",
        "limitations": [
            "BMC is a contribution proxy to the stored benchmark, not official NMMC.",
            "NCORR, NMMC and Neutral Churn are unavailable without matching official inputs.",
            "Block bootstrap intervals are descriptive and do not correct for model selection.",
            "A positive historical score does not establish live or future performance.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", nargs="+", type=Path, required=True)
    parser.add_argument("--periods", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-length", type=int, default=13)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)
    result = audit_alpha_quality(
        args.oof,
        periods_path=args.periods,
        block_length=args.block_length,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "selection_allowed": result["selection_allowed"], "models": result["diversity_audit"]["models"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
