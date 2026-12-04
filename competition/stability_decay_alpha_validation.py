"""Audit the Stability/Decay Alpha family on an existing OOF experiment.

This module deliberately consumes immutable prediction artifacts instead of
training a new model.  The v1 staleness candidate is evaluated against the
same-support raw control with the shared Alpha Quality Engine.  Rolling
volatility and missing-rate transforms remain registered as deferred until a
separate OOF run materializes them.  The command is read-only with respect to
Numerai and cannot promote, upload, submit or replace the Champion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from competition.alpha_quality_engine import evaluate_candidate


VERSION = "stability-decay-alpha-validation-v1"
TARGET = "target_jupiter_60"
DEFAULT_PERIODS = Path("experiments/consumed_periods.yaml")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_oof(frame: pd.DataFrame, *, name: str) -> pd.DataFrame:
    """Convert the legacy ``id/era/target_*`` OOF layout to the quality schema."""
    result = frame.copy()
    target_columns = [column for column in result.columns if str(column).startswith("target_")]
    if "target" not in result.columns:
        if len(target_columns) != 1:
            raise ValueError(f"{name} must contain exactly one target_* column")
        result = result.rename(columns={target_columns[0]: "target"})
    if "date" not in result.columns and "id" in result.columns:
        result["date"] = result["id"].astype(str).str.split(":", n=1).str[0]
    if "numerai_ticker" not in result.columns and "id" in result.columns:
        result["numerai_ticker"] = result["id"].astype(str).str.split(":", n=1).str[1]
    required = {"date", "numerai_ticker", "prediction", "target"}
    missing = sorted(required.difference(result.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    result["date"] = pd.to_datetime(result["date"], format="mixed", errors="raise", utc=True)
    result["numerai_ticker"] = result["numerai_ticker"].astype(str)
    for column in ("prediction", "target"):
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
    if not result[["prediction", "target"]].apply(lambda column: column.map(pd.notna).all()).all():
        raise ValueError(f"{name} contains missing prediction/target values")
    if not result["target"].between(0, 1).all():
        raise ValueError(f"{name}.target must lie in [0, 1]")
    if result.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError(f"{name} contains duplicate date/ticker keys")
    return result.sort_values(["date", "numerai_ticker"], kind="mergesort").reset_index(drop=True)


def _normalise_benchmark(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "prediction" not in result.columns:
        candidates = [column for column in ("lgbm_jupiter_60", "benchmark_prediction") if column in result.columns]
        if len(candidates) != 1:
            raise ValueError("benchmark must contain lgbm_jupiter_60 or benchmark_prediction")
        result = result.rename(columns={candidates[0]: "prediction"})
    if "date" not in result.columns and "id" in result.columns:
        result["date"] = result["id"].astype(str).str.split(":", n=1).str[0]
    if "numerai_ticker" not in result.columns and "id" in result.columns:
        result["numerai_ticker"] = result["id"].astype(str).str.split(":", n=1).str[1]
    required = {"date", "numerai_ticker", "prediction"}
    missing = sorted(required.difference(result.columns))
    if missing:
        raise ValueError(f"benchmark is missing required columns: {missing}")
    return result[["date", "numerai_ticker", "prediction"]].copy()


def run_validation(
    candidates: Mapping[str, pd.DataFrame],
    *,
    baseline: pd.DataFrame,
    benchmark: pd.DataFrame | None = None,
    periods_path: str | Path | None = DEFAULT_PERIODS,
    block_length: int = 13,
    bootstrap_resamples: int = 2000,
    seed: int = 20261107,
) -> dict[str, Any]:
    """Evaluate one or more Stability/Decay candidates without selection."""
    if not candidates:
        raise ValueError("at least one candidate is required")
    base = _normalise_oof(baseline, name="baseline")
    bench = _normalise_benchmark(benchmark) if benchmark is not None else None
    results: dict[str, Any] = {}
    for index, (candidate_id, frame) in enumerate(candidates.items()):
        candidate = _normalise_oof(frame, name=candidate_id)
        quality = evaluate_candidate(
            candidate,
            candidate_id=candidate_id,
            baseline=base,
            benchmark=bench,
            periods_path=periods_path,
            block_length=block_length,
            n_resamples=bootstrap_resamples,
            seed=seed + index,
        )
        quality["family"] = "stability_decay"
        quality["candidate_transforms"] = ["staleness"]
        quality["deferred_transforms"] = ["rolling_volatility", "missing_rate"]
        quality["selection_status"] = "consumed_development_diagnostic_only"
        quality["decision"]["status"] = "RESEARCH"
        quality["decision"]["production_authorized"] = False
        quality["decision"]["requires_prospective_shadow"] = True
        results[candidate_id] = quality
    return {
        "version": VERSION,
        "created_utc": _utc_now(),
        "read_only": True,
        "target": TARGET,
        "family": "stability_decay",
        "candidate_transforms_executed": ["staleness"],
        "candidate_transforms_deferred": ["rolling_volatility", "missing_rate"],
        "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable", "neutral_churn": "unavailable"},
        "results": results,
        "governance": {
            "selection_allowed": False,
            "automatic_submission": False,
            "automatic_promotion": False,
            "production_model_changed": False,
            "nbmc_is_not_nmmc": True,
        },
    }


def render_report(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stability/Decay Alpha Validation v1",
        "",
        "This is a read-only consumed-development OOF diagnostic for the Stability/Decay family. The executed candidate is the causal staleness transform; rolling volatility and missing-rate remain deferred because no independent OOF prediction artifacts were materialized for them.",
        "",
        "| Candidate | Metric | Mean | Paired delta | 95% interval | Status |",
        "|---|---|---:|---:|---|---|",
    ]
    for candidate_id, result in payload["results"].items():
        interval = result["paired_delta_bootstrap"]["interval"]
        lines.append(
            f"| `{candidate_id}` | `{result['metric']}` | {result['metric_summary']['mean']:.6f} | {result['paired_delta_summary']['mean']:.6f} | [{interval[0]:.6f}, {interval[1]:.6f}] | `{result['decision']['status']}` |"
        )
    lines += [
        "",
        "The candidate remains `RESEARCH`: its dates overlap the consumed development ledger, and a positive offline BMC/NBMC proxy would not establish official NMMC. No weight, model ID, upload, submission or stake was changed.",
        "",
        "## Family coverage",
        "",
        "- Executed OOF transform: `staleness`.",
        "- Deferred until a pre-registered OOF run: `rolling_volatility`, `missing_rate`.",
        "- Official `NCORR`, `NMMC` and `Neutral Churn`: unavailable.",
    ]
    return "\n".join(lines) + "\n"


def _load_named(values: Sequence[str]) -> dict[str, pd.DataFrame]:
    candidates: dict[str, pd.DataFrame] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("candidate arguments must use NAME=PATH")
        name, path = value.split("=", 1)
        if not name or not path:
            raise ValueError("candidate arguments must use NAME=PATH")
        candidates[name] = pd.read_parquet(path)
    return candidates


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", required=True, help="NAME=PATH OOF parquet")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--periods", type=Path, default=DEFAULT_PERIODS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-length", type=int, default=13)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args(argv)
    payload = run_validation(
        _load_named(args.candidate),
        baseline=pd.read_parquet(args.baseline),
        benchmark=pd.read_parquet(args.benchmark) if args.benchmark else None,
        periods_path=args.periods,
        block_length=args.block_length,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "candidates": list(payload["results"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
