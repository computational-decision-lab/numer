"""Strict, per-era Numerai scoring on an explicitly chosen prediction support.

The caller selects the dates to evaluate. This module never loads data, chooses
validation windows, or drops missing rows. Benchmark files may contain extra
ids, but every prediction must match exactly once, with the same era.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numerai_tools.scoring import correlation_contribution, numerai_corr


def max_drawdown(scores) -> float:
    """Drawdown of cumulative scores, including the initial equity of zero."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("scores must be a nonempty finite one-dimensional sequence")
    equity = np.concatenate(([0.0], np.cumsum(values)))
    return float(np.max(np.maximum.accumulate(equity) - equity))


def _chronological(frame):
    try:
        order = sorted(frame.index, key=int)
    except (TypeError, ValueError):
        order = sorted(frame.index, key=str)
    return frame.loc[order]


def _aligned(predictions, benchmark, target_col, prediction_col, benchmark_col, era_col, id_col):
    for label, frame, columns in (
        ("predictions", predictions, [id_col, era_col, target_col, prediction_col]),
        ("benchmark", benchmark, [id_col, era_col, benchmark_col]),
    ):
        missing = set(columns).difference(frame.columns)
        if missing:
            raise ValueError(f"{label} missing columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{label} is empty")
        if frame[[id_col, era_col]].isna().any().any():
            raise ValueError(f"{label} contains missing ids or eras")
        if frame[id_col].duplicated().any():
            raise ValueError(f"{label} contains duplicate ids")

    preds = predictions.set_index(id_col, verify_integrity=True)
    bench = benchmark.set_index(id_col, verify_integrity=True)
    absent = preds.index.difference(bench.index)
    if len(absent):
        raise ValueError(f"Benchmark coverage is below 100%: {len(absent)} prediction ids missing")
    bench = bench.loc[preds.index]
    if not np.array_equal(preds[era_col].astype(str), bench[era_col].astype(str)):
        raise ValueError("Benchmark eras do not match prediction eras by id")

    aligned = preds[[era_col, target_col, prediction_col]].copy()
    # A private name avoids clashes with a caller's prediction column name.
    aligned["_benchmark"] = bench[benchmark_col].to_numpy()
    for column in [target_col, prediction_col, "_benchmark"]:
        try:
            values = aligned[column].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{column} must contain numeric values") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains nonfinite values; rows may not be dropped")
        aligned[column] = values
    if not aligned[target_col].between(0, 1).all():
        raise ValueError("Targets must be finalized values in [0,1]")
    if "cv_fold" in preds:
        if preds.cv_fold.isna().any():
            raise ValueError("cv_fold contains missing values")
        if preds.groupby(era_col).cv_fold.nunique().gt(1).any():
            raise ValueError("Each era must belong to exactly one cv_fold")
        aligned["cv_fold"] = preds.cv_fold
    return aligned


def per_era_scores(
    predictions: pd.DataFrame,
    benchmark: pd.DataFrame,
    *,
    target_col="target_jupiter_60",
    prediction_col="prediction",
    benchmark_col="lgbm_jupiter_60",
    era_col="era",
    id_col="id",
) -> pd.DataFrame:
    """Return canonical CORR/BMC and ordinary Spearman benchmark correlation.

    BMC is contribution to the named benchmark, not MMC to the official meta
    model. Spearman measures prediction similarity: lower absolute similarity
    indicates more diversity, without establishing predictive quality.
    """
    aligned = _aligned(predictions, benchmark, target_col, prediction_col, benchmark_col, era_col, id_col)
    rows = []
    for era, group in aligned.groupby(era_col, sort=False):
        target = group[target_col].copy()
        pred = group[[prediction_col]]
        row = {
            era_col: era,
            "corr": float(numerai_corr(pred, target).iloc[0]),
            "bmc": float(correlation_contribution(pred, group["_benchmark"], target).iloc[0]),
            "spearman_with_benchmark": float(group[prediction_col].corr(group["_benchmark"], method="spearman")),
            "rows": len(group),
            "benchmark_rows": len(group),
            "coverage": 1.0,
        }
        if "cv_fold" in group:
            row["cv_fold"] = group.cv_fold.iloc[0]
        if not all(np.isfinite(row[key]) for key in ("corr", "bmc", "spearman_with_benchmark")):
            raise ValueError(f"Undefined score in era {era}; check constant predictions, benchmark, or targets")
        rows.append(row)
    return _chronological(pd.DataFrame(rows).set_index(era_col))


def _summary(series):
    mean, std = float(series.mean()), float(series.std(ddof=0))
    return {"mean": mean, "std": std, "sharpe": mean / std if std else None,
            "max_drawdown": max_drawdown(series), "n_eras": len(series)}


def _summarize(scores):
    corr, bmc = _summary(scores["corr"]), _summary(scores["bmc"])
    return {
        "corr_mean": corr["mean"], "bmc_mean": bmc["mean"],
        "corr": corr, "bmc": bmc,
        "bmc_last_200_eras": _summary(scores["bmc"].tail(200)),
        "spearman_with_benchmark_mean": float(scores.spearman_with_benchmark.mean()),
        "coverage": {"prediction_rows": int(scores.rows.sum()),
                     "benchmark_rows": int(scores.benchmark_rows.sum()),
                     "fraction": 1.0, "n_eras": len(scores),
                     "first_era": str(scores.index[0]), "last_era": str(scores.index[-1])},
    }


def evaluate_predictions(
    predictions: pd.DataFrame,
    benchmark: pd.DataFrame,
    *,
    target_col="target_jupiter_60",
    prediction_col="prediction",
    benchmark_col="lgbm_jupiter_60",
    era_col="era",
    id_col="id",
) -> dict:
    """Strict summary on all requested rows, optionally broken down by cv_fold.

    Keyword arguments match :func:`per_era_scores`. All scalar results are JSON
    serializable; use per_era_scores separately to obtain plot data.
    """
    scores = per_era_scores(
        predictions, benchmark, target_col=target_col, prediction_col=prediction_col,
        benchmark_col=benchmark_col, era_col=era_col, id_col=id_col,
    )
    result = _summarize(scores)
    if "cv_fold" in scores:
        result["per_fold"] = {str(fold): _summarize(group)
                              for fold, group in scores.groupby("cv_fold", sort=False)}
    return result


def moving_block_bootstrap_delta(
    candidate,
    baseline=None,
    *,
    block_length=13,
    seed=1337,
    n_resamples=2000,
    confidence=0.95,
) -> dict:
    """Bootstrap a paired per-era score difference with overlapping blocks.

    Supply candidate and baseline Series with identical unique era support, or
    a single sequence of already paired deltas in chronological order. Series
    are aligned by their era labels and sorted. The interval describes this
    dependent historical series; it is not an independent-era significance
    claim, a correction for model selection, or a guarantee of future returns.
    """
    if isinstance(candidate, pd.Series):
        if not candidate.index.is_unique:
            raise ValueError("candidate era index must be unique")
        if baseline is not None:
            if not isinstance(baseline, pd.Series) or not baseline.index.is_unique:
                raise ValueError("baseline must be a Series with unique matching era support")
            if len(candidate) != len(baseline) or len(candidate.index.difference(baseline.index)):
                raise ValueError("candidate and baseline must have exactly matching era support")
            candidate = candidate - baseline.reindex(candidate.index)
        values = _chronological(candidate).to_numpy(dtype=float)
    else:
        values = np.asarray(candidate, dtype=float)
        if baseline is not None:
            other = np.asarray(baseline, dtype=float)
            if values.shape != other.shape:
                raise ValueError("candidate and baseline must have identical shapes")
            values = values - other
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("paired deltas must be a nonempty finite one-dimensional sequence")
    if not isinstance(block_length, int) or not 1 <= block_length <= len(values):
        raise ValueError("block_length must be an integer between 1 and the number of eras")
    if not isinstance(n_resamples, int) or n_resamples < 2 or not 0 < confidence < 1:
        raise ValueError("n_resamples must be >=2 and confidence must be in (0,1)")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(values) - block_length + 1,
                          size=(n_resamples, math.ceil(len(values) / block_length)))
    indices = (starts[..., None] + np.arange(block_length)).reshape(n_resamples, -1)[:, :len(values)]
    means = values[indices].mean(axis=1)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(means, [tail, 1 - tail])
    return {"mean_delta": float(values.mean()), "interval": [float(lower), float(upper)],
            "confidence": confidence, "block_length": block_length, "n_eras": len(values),
            "effective_blocks": len(values) / block_length,
            "n_resamples": n_resamples, "seed": seed,
            "bootstrap_positive_fraction": float(np.mean(means > 0))}
