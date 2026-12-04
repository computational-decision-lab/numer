"""Deterministic Alpha quality diagnostics and promotion decisions.

This module is the decision boundary between prediction artifacts and the
Alpha Registry.  It measures predictive quality, incremental contribution,
redundancy, temporal decay and contribution concentration on mature OOF data.
It never uploads, submits, stakes or replaces the Champion.  A candidate can
be marked ``VALIDATED`` only when the explicit quality gates pass on an
unconsumed evaluation period; ``PRODUCTION`` is intentionally impossible here.

The benchmark contribution returned by this module is an offline BMC/NBMC
proxy.  It is never labelled official NMMC.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from competition.scoring import moving_block_bootstrap_delta


VERSION = "alpha-quality-engine-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite_corr(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) != len(right) or len(left) < 2:
        return float("nan")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return float("nan")
    left = pd.Series(left).rank(method="average").to_numpy(dtype=float)
    right = pd.Series(right).rank(method="average").to_numpy(dtype=float)
    if np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _summary(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"mean": None, "std": None, "n": 0, "positive_fraction": None}
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "n": int(len(array)),
        "positive_fraction": float(np.mean(array > 0)),
    }


def _normalize_frame(frame: pd.DataFrame, *, name: str) -> pd.DataFrame:
    frame = _coerce_numerai_columns(frame)
    required = {"date", "numerai_ticker", "prediction", "target"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], format="mixed", errors="raise", utc=True)
    for column in ("numerai_ticker",):
        result[column] = result[column].astype(str)
        if result[column].str.strip().eq("").any():
            raise ValueError(f"{name}.{column} contains empty values")
    for column in ("prediction", "target"):
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
        if not np.isfinite(result[column].to_numpy()).all():
            raise ValueError(f"{name}.{column} contains non-finite values")
    if not result["target"].between(0, 1).all():
        raise ValueError(f"{name}.target must be finalized values in [0, 1]")
    if result.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError(f"{name} contains duplicate date/ticker keys")
    return result.sort_values(["date", "numerai_ticker"], kind="mergesort").reset_index(drop=True)


def _coerce_numerai_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept the common Numerai ``id/era/target_*`` prediction layout."""
    result = frame.copy()
    if "target" not in result.columns:
        target_candidates = [column for column in result.columns if column.startswith("target_")]
        if len(target_candidates) == 1:
            result = result.rename(columns={target_candidates[0]: "target"})
    if "date" not in result.columns and "id" in result.columns:
        result["date"] = result["id"].astype(str).str.split(":", n=1).str[0]
    if "numerai_ticker" not in result.columns and "id" in result.columns:
        result["numerai_ticker"] = result["id"].astype(str).str.split(":", n=1).str[1]
    return result


def _normalize_benchmark(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize benchmark support without requiring a target column."""
    frame = _coerce_numerai_columns(frame)
    if "benchmark_prediction" in frame.columns and "prediction" not in frame.columns:
        frame = frame.rename(columns={"benchmark_prediction": "prediction"})
    if "lgbm_jupiter_60" in frame.columns and "prediction" not in frame.columns:
        frame = frame.rename(columns={"lgbm_jupiter_60": "prediction"})
    required = {"date", "numerai_ticker", "prediction"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"benchmark is missing required columns: {missing}")
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], format="mixed", errors="raise", utc=True)
    result["numerai_ticker"] = result["numerai_ticker"].astype(str)
    result["prediction"] = pd.to_numeric(result["prediction"], errors="raise").astype(float)
    if not np.isfinite(result["prediction"].to_numpy()).all():
        raise ValueError("benchmark.prediction contains non-finite values")
    if result.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError("benchmark contains duplicate date/ticker keys")
    return result.sort_values(["date", "numerai_ticker"], kind="mergesort").reset_index(drop=True)


def _read_consumed_overlaps(dates: pd.Series, periods_path: str | Path | None) -> list[dict[str, str]]:
    if periods_path is None:
        return []
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required for consumed-period gates") from exc
    payload = yaml.safe_load(Path(periods_path).read_text(encoding="utf-8")) or {}
    overlaps: list[dict[str, str]] = []
    statuses = {
        "consumed_for_development_and_selection",
        "revealed_locked_do_not_reuse",
        "do_not_select_until_label_maturity_audit",
    }
    for period in payload.get("periods", []):
        if period.get("status") not in statuses:
            continue
        start = pd.Timestamp(period["start"])
        end = pd.Timestamp(period["end"])
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
        mask = dates.between(start, end, inclusive="both")
        if mask.any():
            overlaps.append({
                "period_id": str(period.get("id", "unknown")),
                "first_overlap": dates.loc[mask].min().date().isoformat(),
                "last_overlap": dates.loc[mask].max().date().isoformat(),
            })
    return overlaps


def _per_date_scores(frame: pd.DataFrame, benchmark: pd.DataFrame | None = None) -> pd.DataFrame:
    benchmark_map: dict[tuple[pd.Timestamp, str], float] = {}
    if benchmark is not None:
        bench = _normalize_benchmark(benchmark)
        benchmark_map = {
            (row.date, row.numerai_ticker): float(row.prediction)
            for row in bench.itertuples(index=False)
        }
    rows: list[dict[str, Any]] = []
    for date, group in frame.groupby("date", sort=True):
        target = group["target"].to_numpy(dtype=float)
        prediction = group["prediction"].to_numpy(dtype=float)
        corr = _finite_corr(prediction, target)
        if not np.isfinite(corr):
            raise ValueError(f"undefined cross-sectional correlation on {date.date()}")
        row: dict[str, Any] = {
            "date": date,
            "corr": corr,
            "rows": int(len(group)),
            "coverage": 1.0,
        }
        if benchmark is not None:
            bench_values = np.asarray(
                [benchmark_map.get((date, ticker), np.nan) for ticker in group["numerai_ticker"]],
                dtype=float,
            )
            if not np.isfinite(bench_values).all():
                raise ValueError(f"benchmark support is incomplete on {date.date()}")
            baseline_corr = _finite_corr(bench_values, target)
            # Use Numerai's public contribution calculation when available.
            # It is still an offline benchmark proxy and is never official
            # NMMC because the matching live Meta Model is not supplied here.
            try:
                from numerai_tools.scoring import correlation_contribution

                row["bmc_proxy"] = float(
                    correlation_contribution(
                        pd.DataFrame({"prediction": prediction}),
                        pd.Series(bench_values, name="benchmark"),
                        pd.Series(target, name="target"),
                    ).iloc[0]
                )
            except ImportError:  # pragma: no cover - dependency is present in the research env
                row["bmc_proxy"] = corr - baseline_corr
            row["prediction_corr_with_benchmark"] = _finite_corr(prediction, bench_values)
        rows.append(row)
    return pd.DataFrame(rows).set_index("date").sort_index()


def _concentration(frame: pd.DataFrame) -> dict[str, float | None]:
    values: list[tuple[float, float]] = []
    for _, group in frame.groupby("date", sort=True):
        p = group["prediction"].rank(method="average", pct=True).to_numpy(dtype=float) - 0.5
        t = group["target"].rank(method="average", pct=True).to_numpy(dtype=float) - 0.5
        contribution = np.abs(p * t)
        total = float(contribution.sum())
        if total > 0:
            sorted_values = np.sort(contribution)[::-1]
            values.append((float(sorted_values[: max(1, int(np.ceil(len(sorted_values) * 0.01)))].sum() / total),
                           float(sorted_values[: max(1, int(np.ceil(len(sorted_values) * 0.05)))].sum() / total)))
    if not values:
        return {"top_1pct_abs_share_mean": None, "top_5pct_abs_share_mean": None}
    array = np.asarray(values, dtype=float)
    return {
        "top_1pct_abs_share_mean": float(array[:, 0].mean()),
        "top_5pct_abs_share_mean": float(array[:, 1].mean()),
    }


def _block_diagnostics(scores: pd.DataFrame, block_length: int) -> list[dict[str, Any]]:
    if block_length < 1:
        raise ValueError("block_length must be positive")
    result = []
    for block, (_, group) in enumerate(scores.groupby(np.arange(len(scores)) // block_length)):
        payload: dict[str, Any] = {
            "block": int(block),
            "first_date": group.index[0].date().isoformat(),
            "last_date": group.index[-1].date().isoformat(),
            "n_dates": int(len(group)),
            "corr_mean": float(group["corr"].mean()),
        }
        if "bmc_proxy" in group:
            payload["bmc_proxy_mean"] = float(group["bmc_proxy"].mean())
        result.append(payload)
    return result


def _decay(blocks: Sequence[Mapping[str, Any]], key: str) -> dict[str, float | None]:
    values = [float(block[key]) for block in blocks if key in block and block[key] is not None]
    if len(values) < 2:
        return {"first": values[0] if values else None, "last": values[-1] if values else None, "slope_per_block": None}
    slope = float(np.polyfit(np.arange(len(values), dtype=float), np.asarray(values), 1)[0])
    return {"first": float(values[0]), "last": float(values[-1]), "slope_per_block": slope}


@dataclass(frozen=True)
class QualityGate:
    """Conservative gates for an OOF candidate.

    These gates only permit the research status ``VALIDATED``.  They never
    grant production authorization and can be overridden only by registering a
    new, explicit experiment configuration.
    """

    min_dates: int = 52
    min_blocks: int = 2
    min_positive_blocks: int = 2
    min_positive_fraction: float = 0.55
    max_top_1pct_abs_share: float = 0.35
    require_positive_interval: bool = True


def evaluate_candidate(
    candidate: pd.DataFrame,
    *,
    candidate_id: str,
    baseline: pd.DataFrame | None = None,
    benchmark: pd.DataFrame | None = None,
    periods_path: str | Path | None = None,
    block_length: int = 13,
    n_resamples: int = 2000,
    seed: int = 1337,
    gate: QualityGate = QualityGate(),
) -> dict[str, Any]:
    """Evaluate one mature candidate and return a reproducible decision."""
    cand = _normalize_frame(candidate, name="candidate")
    base = _normalize_frame(baseline, name="baseline") if baseline is not None else None
    if base is not None:
        left = pd.MultiIndex.from_frame(cand[["date", "numerai_ticker"]])
        right = pd.MultiIndex.from_frame(base[["date", "numerai_ticker"]])
        if not left.equals(right):
            raise ValueError("candidate and baseline must have identical date/ticker support")
        if not np.allclose(cand["target"].to_numpy(), base["target"].to_numpy(), equal_nan=False):
            raise ValueError("candidate and baseline targets do not match")
    scores = _per_date_scores(cand, benchmark=benchmark)
    blocks = _block_diagnostics(scores, block_length)
    metric_key = "bmc_proxy" if benchmark is not None else "corr"
    metric_values = scores[metric_key].to_numpy(dtype=float)
    if base is not None:
        baseline_scores = _per_date_scores(base, benchmark=benchmark)
        delta = scores[metric_key] - baseline_scores[metric_key].reindex(scores.index)
    else:
        baseline_scores = None
        delta = pd.Series(metric_values, index=scores.index)
    delta_bootstrap = moving_block_bootstrap_delta(delta, block_length=block_length, seed=seed, n_resamples=n_resamples)
    block_key = "bmc_proxy_mean" if metric_key == "bmc_proxy" else "corr_mean"
    block_values = [float(item[block_key]) for item in blocks]
    positive_blocks = int(sum(value > 0 for value in block_values))
    overlaps = _read_consumed_overlaps(cand["date"], periods_path)
    concentration = _concentration(cand)
    redundancy = None
    if base is not None:
        redundancy = float(np.nanmean([
            _finite_corr(group["prediction"].to_numpy(dtype=float), base.loc[group.index, "prediction"].to_numpy(dtype=float))
            for _, group in cand.groupby("date", sort=True)
        ]))
    reasons: list[str] = []
    if len(scores) < gate.min_dates:
        reasons.append(f"insufficient_dates:{len(scores)}<{gate.min_dates}")
    if len(blocks) < gate.min_blocks:
        reasons.append(f"insufficient_blocks:{len(blocks)}<{gate.min_blocks}")
    if positive_blocks < gate.min_positive_blocks:
        reasons.append(f"positive_blocks:{positive_blocks}<{gate.min_positive_blocks}")
    if float(np.mean(delta > 0)) < gate.min_positive_fraction:
        reasons.append("positive_date_fraction_below_gate")
    if gate.require_positive_interval and float(delta_bootstrap["interval"][0]) <= 0:
        reasons.append("paired_bootstrap_interval_crosses_or_touches_zero")
    if concentration["top_1pct_abs_share_mean"] is not None and concentration["top_1pct_abs_share_mean"] > gate.max_top_1pct_abs_share:
        reasons.append("contribution_concentration_above_gate")
    if overlaps:
        reasons.append("overlaps_consumed_or_unresolved_period")
    status = "VALIDATED" if not reasons else "RESEARCH"
    if any(reason.startswith("insufficient_") for reason in reasons):
        status = "RESEARCH"
    return {
        "quality_engine_version": VERSION,
        "created_utc": _utc_now(),
        "candidate_id": candidate_id,
        "metric": metric_key,
        "rows": int(len(cand)),
        "dates": int(len(scores)),
        "tickers": int(cand["numerai_ticker"].nunique()),
        "coverage": 1.0,
        "selection_allowed": not bool(overlaps),
        "consumed_period_overlaps": overlaps,
        "metric_summary": _summary(metric_values),
        "paired_delta_summary": _summary(delta.to_numpy(dtype=float)),
        "paired_delta_bootstrap": delta_bootstrap,
        "block_diagnostics": blocks,
        "positive_block_count": positive_blocks,
        "decay": _decay(blocks, block_key),
        "redundancy_with_baseline_mean_spearman": redundancy,
        "contribution_concentration": concentration,
        "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable", "neutral_churn": "unavailable"},
        "gate": asdict(gate),
        "decision": {
            "status": status,
            "reasons": reasons,
            "production_authorized": False,
            "requires_prospective_shadow": True,
            "requires_explicit_user_approval": True,
        },
        "limitations": [
            "BMC/NBMC is an offline benchmark contribution proxy, not official NMMC.",
            "Block bootstrap describes the supplied historical series and does not remove model-selection bias.",
            "A VALIDATED status is a research gate only; it cannot authorize upload or submission.",
        ],
    }


def evaluate_candidates(
    candidates: Mapping[str, pd.DataFrame],
    *,
    baseline: pd.DataFrame | None = None,
    benchmark: pd.DataFrame | None = None,
    periods_path: str | Path | None = None,
    gate: QualityGate = QualityGate(),
    block_length: int = 13,
    n_resamples: int = 2000,
    seed: int = 1337,
) -> dict[str, Any]:
    results = {
        candidate_id: evaluate_candidate(
            frame,
            candidate_id=candidate_id,
            baseline=baseline,
            benchmark=benchmark,
            periods_path=periods_path,
            gate=gate,
            block_length=block_length,
            n_resamples=n_resamples,
            seed=seed + index,
        )
        for index, (candidate_id, frame) in enumerate(candidates.items())
    }
    return {
        "quality_engine_version": VERSION,
        "created_utc": _utc_now(),
        "results": results,
        "selection": "deterministic_quality_gates_only",
        "official_nmmc": "unavailable",
    }


def render_report(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Alpha Quality Engine Report",
        "",
        "The engine measures mature OOF quality, incremental benchmark contribution, redundancy, decay and concentration. BMC/NBMC is an offline proxy and is not official NMMC.",
        "",
        "| Candidate | Status | Metric | Mean | Delta mean | Delta CI | Positive blocks | Reasons |",
        "|---|---|---|---:|---:|---|---:|---|",
    ]
    for candidate_id, result in payload.get("results", {}).items():
        decision = result["decision"]
        interval = result["paired_delta_bootstrap"]["interval"]
        lines.append(
            f"| `{candidate_id}` | `{decision['status']}` | {result['metric']} | {result['metric_summary']['mean']:.6f} | {result['paired_delta_summary']['mean']:.6f} | [{interval[0]:.6f}, {interval[1]:.6f}] | {result['positive_block_count']} | {', '.join(decision['reasons']) or 'none'} |"
        )
    lines += [
        "",
        "A `VALIDATED` row is only a research status. Production requires prospective shadow evidence and explicit user approval; this report never performs deployment or submission.",
    ]
    return "\n".join(lines) + "\n"


def _load_named(values: Sequence[str]) -> dict[str, pd.DataFrame]:
    output: dict[str, pd.DataFrame] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("candidate arguments must use NAME=PATH")
        name, path = value.split("=", 1)
        if not name or not path:
            raise ValueError("candidate arguments must use NAME=PATH")
        output[name] = pd.read_parquet(path)
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", required=True, help="NAME=PATH parquet OOF candidate")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--periods", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-length", type=int, default=13)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)
    payload = evaluate_candidates(
        _load_named(args.candidate),
        baseline=pd.read_parquet(args.baseline) if args.baseline else None,
        benchmark=pd.read_parquet(args.benchmark) if args.benchmark else None,
        periods_path=args.periods,
        block_length=args.block_length,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "candidates": list(payload["results"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
