"""Causal, read-only adaptive Alpha diagnostics.

The module studies whether a candidate's incremental contribution changes with
an observable market-state variable.  State buckets are formed from values
available strictly before the scored date, so a future state observation cannot
change an earlier bucket.  The output is a research diagnostic: it never
changes model weights, uploads, submits, stakes or replaces the Champion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from competition.alpha_quality_engine import _read_consumed_overlaps


VERSION = "adaptive-alpha-research-v1"
DEFAULT_MIN_HISTORY = 52
DEFAULT_PRIOR_STRENGTH = 13


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rank_corr(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or not np.isfinite(left).all() or not np.isfinite(right).all():
        return float("nan")
    left_rank = pd.Series(left).rank(method="average").to_numpy(dtype=float)
    right_rank = pd.Series(right).rank(method="average").to_numpy(dtype=float)
    if np.std(left_rank) == 0 or np.std(right_rank) == 0:
        return float("nan")
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def _normalize_prediction(frame: pd.DataFrame, *, name: str) -> pd.DataFrame:
    result = frame.copy()
    if "target" not in result.columns:
        candidates = [column for column in result.columns if str(column).startswith("target_")]
        if len(candidates) == 1:
            result = result.rename(columns={candidates[0]: "target"})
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
        if not np.isfinite(result[column].to_numpy()).all():
            raise ValueError(f"{name}.{column} contains non-finite values")
    if not result["target"].between(0, 1).all():
        raise ValueError(f"{name}.target must lie in [0, 1]")
    if result.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError(f"{name} contains duplicate date/ticker keys")
    return result.sort_values(["date", "numerai_ticker"], kind="mergesort").reset_index(drop=True)


def _normalize_state(state: pd.DataFrame, state_column: str) -> pd.DataFrame:
    required = {"date", state_column}
    missing = sorted(required.difference(state.columns))
    if missing:
        raise ValueError(f"state is missing required columns: {missing}")
    result = state[["date", state_column]].copy()
    result["date"] = pd.to_datetime(result["date"], format="mixed", errors="raise", utc=True)
    result[state_column] = pd.to_numeric(result[state_column], errors="coerce").astype(float)
    if result["date"].duplicated().any():
        raise ValueError("state must contain one row per date")
    return result.sort_values("date", kind="mergesort").reset_index(drop=True)


def causal_state_buckets(
    state: pd.DataFrame,
    state_column: str,
    *,
    min_history: int = DEFAULT_MIN_HISTORY,
    lower_quantile: float = 1 / 3,
    upper_quantile: float = 2 / 3,
) -> pd.DataFrame:
    """Assign low/mid/high buckets using only prior state observations.

    ``warmup`` rows are intentionally not forced into a bucket.  Quantile
    thresholds are recomputed from the prior history for every date; this is a
    diagnostic analogue of an online state classifier and is not a production
    weight update.
    """
    if not isinstance(min_history, int) or min_history < 1:
        raise ValueError("min_history must be a positive integer")
    if not 0 < lower_quantile < upper_quantile < 1:
        raise ValueError("quantiles must satisfy 0 < lower < upper < 1")
    ordered = _normalize_state(state, state_column)
    values = ordered[state_column].to_numpy(dtype=float)
    labels: list[str] = []
    lower: list[float | None] = []
    upper: list[float | None] = []
    for index, value in enumerate(values):
        history = values[:index]
        history = history[np.isfinite(history)]
        if not np.isfinite(value):
            labels.append("missing")
            lower.append(None)
            upper.append(None)
            continue
        if len(history) < min_history:
            labels.append("warmup")
            lower.append(None)
            upper.append(None)
            continue
        low = float(np.quantile(history, lower_quantile))
        high = float(np.quantile(history, upper_quantile))
        lower.append(low)
        upper.append(high)
        labels.append("low" if value <= low else "high" if value >= high else "mid")
    ordered["state_bucket"] = labels
    ordered["prior_lower_threshold"] = lower
    ordered["prior_upper_threshold"] = upper
    ordered["state_bucket_rule"] = "prior-history quantiles; no future state values"
    return ordered


def _per_date_increment(candidate: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    left = pd.MultiIndex.from_frame(candidate[["date", "numerai_ticker"]])
    right = pd.MultiIndex.from_frame(baseline[["date", "numerai_ticker"]])
    if not left.equals(right):
        raise ValueError("candidate and baseline must have identical date/ticker support")
    if not np.allclose(candidate["target"].to_numpy(), baseline["target"].to_numpy()):
        raise ValueError("candidate and baseline targets do not match")
    rows: list[dict[str, Any]] = []
    for date, group in candidate.groupby("date", sort=True):
        baseline_group = baseline.loc[group.index]
        target = group["target"].to_numpy(dtype=float)
        candidate_prediction = group["prediction"].to_numpy(dtype=float)
        baseline_prediction = baseline_group["prediction"].to_numpy(dtype=float)
        candidate_corr = _rank_corr(candidate_prediction, target)
        baseline_corr = _rank_corr(baseline_prediction, target)
        if not np.isfinite(candidate_corr) or not np.isfinite(baseline_corr):
            raise ValueError(f"undefined cross-sectional correlation on {date.date()}")
        rows.append({
            "date": date,
            "rows": int(len(group)),
            "candidate_corr": candidate_corr,
            "baseline_corr": baseline_corr,
            "corr_delta": candidate_corr - baseline_corr,
        })
    return pd.DataFrame(rows).sort_values("date", kind="mergesort").reset_index(drop=True)


def run_adaptive_diagnostic(
    candidate: pd.DataFrame,
    baseline: pd.DataFrame,
    state: pd.DataFrame,
    *,
    candidate_id: str,
    state_column: str,
    min_history: int = DEFAULT_MIN_HISTORY,
    prior_strength: int = DEFAULT_PRIOR_STRENGTH,
    periods_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure conditional, matured OOF increment without changing weights."""
    if not isinstance(prior_strength, int) or prior_strength < 0:
        raise ValueError("prior_strength must be a nonnegative integer")
    cand = _normalize_prediction(candidate, name="candidate")
    base = _normalize_prediction(baseline, name="baseline")
    buckets = causal_state_buckets(state, state_column, min_history=min_history)
    increments = _per_date_increment(cand, base).merge(
        buckets[["date", "state_bucket"]], on="date", how="left", validate="one_to_one"
    )
    if increments["state_bucket"].isna().any():
        missing = increments.loc[increments["state_bucket"].isna(), "date"].dt.date.astype(str).tolist()
        raise ValueError(f"state is missing candidate dates: {missing[:5]}")
    usable = increments[increments["state_bucket"].isin(["low", "mid", "high"])].copy()
    global_mean = float(usable["corr_delta"].mean()) if len(usable) else None
    state_rows: list[dict[str, Any]] = []
    for bucket, group in usable.groupby("state_bucket", sort=True):
        raw_mean = float(group["corr_delta"].mean())
        n_dates = int(len(group))
        shrunk = None if global_mean is None else float(
            (n_dates * raw_mean + prior_strength * global_mean) / (n_dates + prior_strength)
        )
        state_rows.append({
            "state_bucket": bucket,
            "n_dates": n_dates,
            "first_date": group["date"].min().date().isoformat(),
            "last_date": group["date"].max().date().isoformat(),
            "candidate_corr_mean": float(group["candidate_corr"].mean()),
            "baseline_corr_mean": float(group["baseline_corr"].mean()),
            "corr_delta_mean": raw_mean,
            "corr_delta_positive_fraction": float((group["corr_delta"] > 0).mean()),
            "shrunk_corr_delta": shrunk,
            "recommendation": (
                "research_supportive" if shrunk is not None and shrunk > 0
                else "research_unsupportive"
            ),
        })
    overlaps = _read_consumed_overlaps(cand["date"], periods_path)
    return {
        "version": VERSION,
        "created_utc": _utc_now(),
        "read_only": True,
        "candidate_id": candidate_id,
        "state_column": state_column,
        "target": str(cand.get("target_name", pd.Series(["target_jupiter_60"])).iloc[0]),
        "rows": int(len(cand)),
        "dates": int(cand["date"].nunique()),
        "state_dates": int(len(buckets)),
        "usable_dates": int(len(usable)),
        "warmup_or_missing_dates": int(len(increments) - len(usable)),
        "global_corr_delta": global_mean,
        "prior_strength_dates": prior_strength,
        "state_buckets": state_rows,
        "bucket_assignments": increments[["date", "state_bucket"]].assign(
            date=lambda frame: frame["date"].dt.date.astype(str)
        ).to_dict("records"),
        "consumed_period_overlaps": overlaps,
        "selection_status": "consumed_development_diagnostic_only",
        "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable", "neutral_churn": "unavailable"},
        "decision": {
            "status": "RESEARCH",
            "production_authorized": False,
            "dynamic_weight_update_performed": False,
            "requires_prospective_shadow": True,
            "requires_explicit_user_approval": True,
        },
        "limitations": [
            "Conditional correlation is a research diagnostic, not official NCORR/NMMC.",
            "State buckets are descriptive and do not authorize online weight changes.",
            "Consumed or unresolved periods cannot establish fresh predictive value.",
        ],
    }


def render_report(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Adaptive Alpha Research Diagnostic",
        "",
        "This report measures candidate-versus-baseline correlation increments by a market-state variable. Buckets use only prior state observations; no weights were changed and no submission was performed.",
        "",
        f"- Candidate: `{payload['candidate_id']}`",
        f"- State: `{payload['state_column']}`",
        f"- Dates: `{payload['dates']}`; usable after causal warmup: `{payload['usable_dates']}`",
        f"- Global correlation delta: `{payload['global_corr_delta']}`",
        "",
        "| State bucket | Dates | Candidate CORR | Baseline CORR | Delta | Shrunk delta | Recommendation |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["state_buckets"]:
        lines.append(
            f"| `{row['state_bucket']}` | {row['n_dates']} | {row['candidate_corr_mean']:.6f} | {row['baseline_corr_mean']:.6f} | {row['corr_delta_mean']:.6f} | {row['shrunk_corr_delta']:.6f} | `{row['recommendation']}` |"
        )
    lines += [
        "",
        "The state-conditioned result remains `RESEARCH`. A positive bucket estimate is not a production weight, and official NCORR/NMMC are unavailable until a selected submission matures.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--state-column", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--periods", type=Path)
    parser.add_argument("--min-history", type=int, default=DEFAULT_MIN_HISTORY)
    parser.add_argument("--prior-strength", type=int, default=DEFAULT_PRIOR_STRENGTH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = run_adaptive_diagnostic(
        pd.read_parquet(args.candidate),
        pd.read_parquet(args.baseline),
        pd.read_parquet(args.state),
        candidate_id=args.candidate_id,
        state_column=args.state_column,
        min_history=args.min_history,
        prior_strength=args.prior_strength,
        periods_path=args.periods,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": payload["decision"]["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
