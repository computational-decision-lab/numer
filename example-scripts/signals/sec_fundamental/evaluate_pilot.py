"""Evaluate the SEC feature pilot on a strictly point-in-time Signals sample.

The command is deliberately local-only.  It first restricts the Signals table to
the explicitly reviewed ticker-to-CIK mapping, builds features using the PIT
builder, then reports coverage and per-date rank correlation.  Five issuers are
useful for a pipeline smoke test but are not a powered tournament evaluation;
the report records that limitation instead of pooling rows as if they were
independent observations.

Example::

    PYTHONPATH=example-scripts/signals python evaluate_pilot.py \
      --signals raw/current-signals/signals-v3.1-validation.parquet \
      --metadata raw/sec-pilot/filing_documents.jsonl \
      --companyfacts-dir raw/sec-pilot/companyfacts \
      --mapping raw/sec-pilot/reviewed_mapping_pilot.csv \
      --output-dir raw/sec-pilot/evaluation
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

try:
    from .pit_features import build_features
except ImportError:  # pragma: no cover - direct script execution
    from pit_features import build_features


def _read_table(path: str | Path, *, columns: list[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path, columns=columns)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        frame = pd.read_json(path, lines=True)
        return frame[columns] if columns else frame
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        return frame[columns] if columns else frame
    raise ValueError(f"unsupported table format: {path}")


def _read_facts(path: str | Path) -> dict[str, Any]:
    root = Path(path)
    facts: dict[str, Any] = {}
    for file in sorted(root.glob("CIK*.json")):
        if file.name.endswith(".provenance.json"):
            continue
        with file.open(encoding="utf-8") as stream:
            facts[file.stem[-10:]] = json.load(stream)
    return facts


def _numeric_features(frame: pd.DataFrame) -> list[str]:
    excluded = ("source_", "document_sha256")
    return [
        str(column)
        for column in frame.columns
        if str(column).startswith("sec_")
        and not any(token in str(column) for token in excluded)
        and pd.api.types.is_numeric_dtype(frame[column])
    ]


def _spearman(left: pd.Series, right: pd.Series) -> float:
    values = pd.DataFrame({"left": left, "right": right}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 3 or values.left.nunique() < 2 or values.right.nunique() < 2:
        return math.nan
    return float(values.left.rank(method="average").corr(values.right.rank(method="average")))


def _era_scores(frame: pd.DataFrame, feature: str, target: str, *, min_rows: int) -> pd.Series:
    scores: dict[Any, float] = {}
    for era, group in frame.groupby("date", sort=True):
        group = group[[feature, target]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(group) >= min_rows:
            scores[era] = _spearman(group[feature], group[target])
    return pd.Series(scores, dtype="float64")


def _numerai_era_scores(frame: pd.DataFrame, feature: str, target: str, *, min_rows: int) -> pd.Series:
    try:
        from numerai_tools.scoring import numerai_corr
    except ImportError as error:  # pragma: no cover - depends on local extras
        raise RuntimeError("Numerai CORR evaluation requires numerai-tools") from error
    scores: dict[Any, float] = {}
    for era, group in frame.groupby("date", sort=True):
        group = group[[feature, target]].replace([np.inf, -np.inf], np.nan).dropna()
        if (
            len(group) < min_rows
            or group[feature].nunique() < 2
            or group[target].nunique() < 2
        ):
            continue
        result = numerai_corr(group[[feature]], group[target])
        value = float(result[feature])
        if np.isfinite(value):
            scores[era] = value
    return pd.Series(scores, dtype="float64")


def _churn(frame: pd.DataFrame, feature: str) -> float:
    values = frame[["numerai_ticker", "date", feature]].dropna().sort_values(["numerai_ticker", "date"])
    if values.empty:
        return math.nan
    ranks = values.groupby("date", sort=False)[feature].rank(pct=True)
    values = values.assign(_rank=ranks)
    previous = values.groupby("numerai_ticker", sort=False)["_rank"].shift(1)
    return float((values["_rank"] - previous).abs().dropna().mean())


def evaluate(
    signals: pd.DataFrame,
    metadata: pd.DataFrame,
    facts: dict[str, Any],
    mapping: pd.DataFrame,
    *,
    target: str,
    min_rows: int = 3,
    benchmark: pd.DataFrame | None = None,
    benchmark_column: str | None = None,
    prebuilt_features: pd.DataFrame | None = None,
    feature_whitelist: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build and score the mapped SEC subset without network access."""

    if target not in signals.columns and (prebuilt_features is None or target not in prebuilt_features.columns):
        raise ValueError(f"target column not found: {target}")
    mapping = mapping.copy()
    if "status" in mapping.columns and "mapping_status" not in mapping.columns:
        mapping["mapping_status"] = mapping["status"]
    if "mapping_status" not in mapping.columns:
        mapping["mapping_status"] = "valid"
    mapping["mapping_status"] = mapping["mapping_status"].fillna("unmapped").astype(str).str.lower()
    mapping.loc[mapping.mapping_status.eq("resolved"), "mapping_status"] = "valid"
    allowed = set(mapping.loc[mapping.mapping_status.eq("valid"), "numerai_ticker"].astype(str))
    signals = signals[signals["numerai_ticker"].astype(str).isin(allowed)].copy()
    signals["date"] = pd.to_datetime(signals["date"], utc=True, errors="coerce")
    if signals.empty:
        raise ValueError("no Signals rows remain after reviewed mapping filter")
    features = prebuilt_features.copy() if prebuilt_features is not None else build_features(signals, metadata, facts, mapping)
    features["date"] = pd.to_datetime(features["date"], utc=True, errors="coerce")
    if "numerai_ticker" not in features or target not in features:
        raise ValueError("feature input must contain numerai_ticker and the target column")
    if not set(features["numerai_ticker"].dropna().astype(str)).issubset(allowed):
        raise ValueError("prebuilt feature input contains tickers outside the reviewed mapping")
    feature_columns = _numeric_features(features)
    if feature_whitelist:
        requested = set(feature_whitelist)
        feature_columns = [feature for feature in feature_columns if feature in requested]
    if not feature_columns:
        raise ValueError("no numeric SEC features remain after filtering")
    rows: list[dict[str, Any]] = []
    benchmark_join = None
    if benchmark is not None:
        benchmark = benchmark.copy()
        benchmark["date"] = pd.to_datetime(benchmark["date"], utc=True, errors="coerce")
        keys = [key for key in ("date", "numerai_ticker", "id") if key in features.columns and key in benchmark.columns]
        if not keys:
            raise ValueError("benchmark must share date/numerai_ticker or id keys")
        benchmark_column = benchmark_column or next(
            (column for column in benchmark.columns if str(column).lower().startswith("benchmark")), None
        )
        if not benchmark_column:
            numeric = [column for column in benchmark.columns if pd.api.types.is_numeric_dtype(benchmark[column])]
            benchmark_column = numeric[-1] if numeric else None
        if not benchmark_column:
            raise ValueError("could not infer benchmark prediction column")
        benchmark_join = features[keys + [target]].merge(benchmark[keys + [benchmark_column]], on=keys, how="inner")
    for feature in feature_columns:
        scores = _era_scores(features, feature, target, min_rows=min_rows).dropna()
        row: dict[str, Any] = {
            "feature": feature,
            "rows_nonnull": int(features[feature].notna().sum()),
            "dates_nonnull": int(features.loc[features[feature].notna(), "date"].nunique()),
            "tickers_nonnull": int(features.loc[features[feature].notna(), "numerai_ticker"].nunique()),
            "spearman_eras": int(scores.size),
            "spearman_mean": float(scores.mean()) if not scores.empty else math.nan,
            "spearman_median": float(scores.median()) if not scores.empty else math.nan,
            "spearman_positive_rate": float((scores > 0).mean()) if not scores.empty else math.nan,
            "churn_mean_abs_rank_change": _churn(features, feature),
        }
        numerai_scores = _numerai_era_scores(features, feature, target, min_rows=min_rows)
        row["numerai_corr_eras"] = int(numerai_scores.size)
        row["numerai_corr_mean"] = float(numerai_scores.mean()) if not numerai_scores.empty else math.nan
        row["numerai_corr_median"] = float(numerai_scores.median()) if not numerai_scores.empty else math.nan
        row["numerai_corr_positive_rate"] = float((numerai_scores > 0).mean()) if not numerai_scores.empty else math.nan
        if benchmark_join is not None:
            try:
                from numerai_tools.scoring import correlation_contribution
            except ImportError as error:  # pragma: no cover - depends on local extras
                raise RuntimeError("--benchmark requires numerai-tools") from error
            scored = benchmark_join.merge(
                features[[*keys, feature]].dropna(subset=[feature]), on=keys, how="inner"
            )
            bmc_values: dict[Any, float] = {}
            for era, group in scored.groupby("date", sort=True):
                group = group[[feature, benchmark_column, target]].replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()
                if (
                    len(group) < min_rows
                    or group[feature].nunique() < 2
                    or group[benchmark_column].nunique() < 2
                    or group[target].nunique() < 2
                ):
                    continue
                try:
                    contribution = correlation_contribution(
                        group[[feature]], group[benchmark_column], group[target]
                    )
                except (ValueError, FloatingPointError):
                    continue
                value = float(contribution[feature])
                if np.isfinite(value):
                    bmc_values[era] = value
            bmc_scores = pd.Series(bmc_values, dtype="float64")
            row["bmc_proxy_mean"] = float(bmc_scores.mean()) if not bmc_scores.empty else math.nan
            row["bmc_proxy_eras"] = int(bmc_scores.size)
        rows.append(row)
    audit = {
        "input_rows": int(len(features)),
        "input_dates": int(features["date"].nunique()),
        "input_tickers": int(features["numerai_ticker"].nunique()),
        "feature_rows": int(len(features)),
        "mapped_rows": int(features["cik"].notna().sum()),
        "mapped_dates": int(features.loc[features["cik"].notna(), "date"].nunique()),
        "mapped_tickers": int(features.loc[features["cik"].notna(), "numerai_ticker"].nunique()),
        "point_in_time_rule": "available_at < prediction_date",
        "min_rows_per_date": min_rows,
        "target": target,
        "power_warning": "Five or fewer issuers cannot support a reliable tournament alpha claim; metrics are diagnostic only.",
    }
    return features, pd.DataFrame(rows).sort_values("numerai_corr_mean", ascending=False), audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", required=True)
    parser.add_argument("--metadata")
    parser.add_argument("--companyfacts-dir")
    parser.add_argument("--mapping")
    parser.add_argument("--features", help="prebuilt PIT features parquet; skips SEC feature generation")
    parser.add_argument("--target", default="target_jupiter_60")
    parser.add_argument("--benchmark")
    parser.add_argument("--benchmark-column")
    parser.add_argument("--feature", action="append", dest="feature_whitelist", help="SEC feature to score; repeatable")
    parser.add_argument("--min-rows", type=int, default=3)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    signals = _read_table(args.signals, columns=["numerai_ticker", "date", args.target])
    metadata = _read_table(args.metadata) if args.metadata else pd.DataFrame()
    mapping = _read_table(args.mapping) if args.mapping else pd.DataFrame()
    benchmark = _read_table(args.benchmark) if args.benchmark else None
    prebuilt = _read_table(args.features) if args.features else None
    if prebuilt is None and (not args.metadata or not args.companyfacts_dir or not args.mapping):
        parser.error("feature generation requires --metadata, --companyfacts-dir, and --mapping")
    features, metrics, audit = evaluate(
        signals,
        metadata,
        _read_facts(args.companyfacts_dir) if args.companyfacts_dir else {},
        mapping,
        target=args.target,
        min_rows=args.min_rows,
        benchmark=benchmark,
        benchmark_column=args.benchmark_column,
        prebuilt_features=prebuilt,
        feature_whitelist=args.feature_whitelist,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output / "features.parquet", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    (output / "audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(audit, sort_keys=True))
    print(metrics.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
