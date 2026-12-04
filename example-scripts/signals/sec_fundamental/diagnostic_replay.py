"""Run a fixed, chronological diagnostic replay for a mapped SEC cohort.

The replay intentionally makes no model-selection or submission decision. Its
scores are descriptive because the cohort is a selected research subset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numerai_tools.scoring import correlation_contribution, numerai_corr
from numerai_tools.signals import churn as numerai_signal_churn


GROWTH_FEATURES = [
    "sec_revenue_yoy",
    "sec_gross_profit_yoy",
    "sec_operating_income_yoy",
    "sec_net_income_yoy",
    "sec_operating_cash_flow_yoy",
]
PEER_FEATURES = [
    "sec_revenue_peer_rank",
    "sec_gross_profit_peer_rank",
    "sec_operating_income_peer_rank",
    "sec_net_income_peer_rank",
    "sec_operating_cash_flow_peer_rank",
    "sec_debt_peer_rank",
    "sec_shares_peer_rank",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audit_pit_sources(
    features: pd.DataFrame,
    peer_lineage_audit: dict[str, dict[str, int]] | None = None,
) -> dict[str, dict[str, object]]:
    """Audit every source timestamp and lineage input used by SEC features."""

    dates = pd.to_datetime(features["date"], utc=True, errors="coerce")
    report: dict[str, dict[str, object]] = {}

    def has_value(value: object) -> bool:
        if value is None or pd.isna(value):
            return False
        return str(value).strip().lower() not in {"", "<na>", "nan", "none"}

    for feature in features.columns:
        if not feature.startswith("sec_") or not pd.api.types.is_numeric_dtype(features[feature]):
            continue
        if feature.startswith("sec_event_"):
            time_columns = ["sec_event_source_available_at"]
            lineage_columns = [
                "sec_event_source_accession",
                "sec_event_source_uri",
                "sec_event_source_document_sha256",
            ]
            lineage_column = None
        else:
            suffix = next(
                (value for value in ("_peer_rank", "_value", "_yoy", "_qoq") if feature.endswith(value)),
                None,
            )
            if suffix is None:
                continue
            metric = feature[4 : -len(suffix)]
            if suffix == "_peer_rank":
                time_columns = [f"sec_{metric}_peer_rank_source_available_at"]
                lineage_columns = []
                lineage_column = f"sec_{metric}_peer_rank_source_lineage"
            elif suffix == "_value":
                time_columns = [f"sec_{metric}_source_available_at"]
                lineage_columns = [
                    f"sec_{metric}_source_accession",
                    f"sec_{metric}_source_uri",
                    f"sec_{metric}_source_companyfacts_uri",
                    f"sec_{metric}_source_companyfacts_snapshot_sha256",
                ]
                lineage_column = None
            else:
                time_columns = [
                    f"sec_{metric}_source_available_at",
                    f"sec_{metric}_{suffix[1:]}_prior_available_at",
                    f"sec_{metric}_{suffix[1:]}_source_available_at",
                ]
                lineage_columns = [
                    f"sec_{metric}_source_accession",
                    f"sec_{metric}_source_uri",
                    f"sec_{metric}_source_companyfacts_snapshot_sha256",
                    f"sec_{metric}_{suffix[1:]}_prior_accession",
                    f"sec_{metric}_{suffix[1:]}_prior_source_uri",
                    f"sec_{metric}_{suffix[1:]}_prior_companyfacts_snapshot_sha256",
                ]
                lineage_column = None

        populated = features[feature].notna()
        missing_time = pd.Series(False, index=features.index)
        non_strict_time = pd.Series(False, index=features.index)
        for column in time_columns:
            if column not in features:
                missing_time |= populated
                continue
            available = pd.to_datetime(features[column], utc=True, errors="coerce")
            missing_time |= populated & available.isna()
            non_strict_time |= populated & available.notna() & available.ge(dates)

        missing_lineage = pd.Series(False, index=features.index)
        for column in lineage_columns:
            if column not in features:
                missing_lineage |= populated
            else:
                missing_lineage |= populated & features[column].isna()
        peer_non_strict = 0
        peer_summary = peer_lineage_audit.get(feature) if lineage_column and peer_lineage_audit else None
        if lineage_column and peer_summary is None:
            if lineage_column not in features:
                missing_lineage |= populated
            else:
                # Small in-memory callers (including unit tests) may provide
                # lineage directly. Keep this fallback scoped to that input;
                # the large replay uses _audit_peer_rank_lineage above.
                for payload in pd.unique(features.loc[populated, lineage_column].dropna()):
                    payload_key = str(payload)
                    indexes = features.index[populated & features[lineage_column].eq(payload)]
                    for index in indexes:
                        payload_audit = _peer_payload_audit(payload_key, dates.at[index])
                        missing_lineage.at[index] |= not payload_audit["valid_lineage"]
                        missing_time.at[index] |= bool(payload_audit["missing_source_time"])
                        peer_non_strict += int(payload_audit["non_strict_source_time"])

        report[feature] = {
            "populated_values": int(populated.sum()),
            "source_time_columns": time_columns,
            "missing_source_time": int(missing_time.sum())
            + (peer_summary["missing_source_time"] if peer_summary else 0),
            "non_strict_source_time": int(non_strict_time.sum())
            + (peer_summary["non_strict_source_time"] if peer_summary else 0)
            + (peer_non_strict if peer_summary is None else 0),
            "missing_lineage": int(missing_lineage.sum())
            + (peer_summary["missing_lineage"] if peer_summary else 0),
        }
    return report


def _audit_peer_rank_lineage(features_path: Path) -> dict[str, dict[str, int]]:
    """Audit shared peer lineage in small Arrow batches without expanding JSON per asset."""

    schema = pq.read_schema(features_path)
    peer_features = [
        name
        for name in schema.names
        if name.startswith("sec_") and name.endswith("_peer_rank")
    ]
    if not peer_features:
        return {}

    lineage_columns = {
        feature: f"{feature}_source_lineage"
        for feature in peer_features
        if f"{feature}_source_lineage" in schema.names
    }
    columns = ["date", *peer_features, *lineage_columns.values()]
    totals = {
        feature: {
            "populated_values": 0,
            "missing_source_time": 0,
            "non_strict_source_time": 0,
            "missing_lineage": 0,
        }
        for feature in peer_features
    }
    # The payload is shared by ticker rows for a date/metric. Retain only one
    # payload and its parsed audit result per date/metric.
    summaries: dict[tuple[str, str], tuple[str, dict[str, object]]] = {}
    parquet = pq.ParquetFile(features_path)
    for batch in parquet.iter_batches(batch_size=128, columns=columns, use_threads=False):
        values = batch.to_pydict()
        row_count = len(values["date"])
        for feature in peer_features:
            feature_values = values[feature]
            lineage_column = lineage_columns.get(feature)
            lineage_values = values.get(lineage_column, [None] * row_count)
            feature_totals = totals[feature]
            for prediction_date, value, payload in zip(
                values["date"], feature_values, lineage_values
            ):
                if value is None or pd.isna(value):
                    continue
                feature_totals["populated_values"] += 1
                if not isinstance(payload, str) or not payload.strip():
                    feature_totals["missing_lineage"] += 1
                    continue

                date_key = str(prediction_date)
                cache_key = (feature, date_key)
                cached = summaries.get(cache_key)
                if cached is not None and payload != cached[0]:
                    feature_totals["missing_lineage"] += 1
                    continue
                if cached is None:
                    cached = (payload, _peer_payload_audit(payload, prediction_date))
                    summaries[cache_key] = cached
                payload_audit = cached[1]
                feature_totals["missing_lineage"] += int(not payload_audit["valid_lineage"])
                feature_totals["missing_source_time"] += int(payload_audit["missing_source_time"])
                feature_totals["non_strict_source_time"] += int(
                    payload_audit["non_strict_source_time"]
                )

    return totals


def _peer_payload_audit(payload: str, prediction_date: object) -> dict[str, object]:
    def has_value(value: object) -> bool:
        if value is None or pd.isna(value):
            return False
        return str(value).strip().lower() not in {"", "<na>", "nan", "none"}

    valid_lineage = True
    try:
        records = json.loads(payload)
    except (TypeError, ValueError):
        records = None
    if not isinstance(records, list) or not records:
        return {
            "valid_lineage": False,
            "missing_source_time": 1,
            "non_strict_source_time": 0,
        }

    available_values: list[object] = []
    for record in records:
        if not isinstance(record, dict) or not all(
            has_value(record.get(field))
            for field in ("accession", "source_uri", "companyfacts_snapshot_sha256")
        ):
            valid_lineage = False
        available_values.append(record.get("available_at") if isinstance(record, dict) else None)

    available = pd.to_datetime(available_values, utc=True, errors="coerce")
    prediction = pd.to_datetime(prediction_date, utc=True, errors="coerce")
    missing_time = int(available.isna().any() or pd.isna(prediction))
    non_strict = 0
    if not pd.isna(prediction):
        non_strict = int((available.notna() & (available >= prediction)).sum())
    return {
        "valid_lineage": valid_lineage,
        "missing_source_time": missing_time,
        "non_strict_source_time": non_strict,
    }


def _load(path: Path, columns: list[str], tickers: list[str] | None = None) -> pd.DataFrame:
    filters = [("numerai_ticker", "in", tickers)] if tickers else None
    frame = pd.read_parquet(path, columns=columns, filters=filters)
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="coerce")
    return frame


def _rank_composite(frame: pd.DataFrame, features: list[str], name: str) -> pd.Series:
    usable = [column for column in features if column in frame.columns]
    if not usable:
        raise ValueError(f"none of the required features are present for {name}")
    ranked = frame.groupby("date", sort=False)[usable].rank(pct=True)
    return ranked.mean(axis=1, skipna=True).rename(name)


def _corr(left: pd.Series, right: pd.Series) -> float:
    pair = pd.DataFrame({"prediction": left, "target": right}).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    if len(pair) < 3 or pair.prediction.nunique() < 2 or pair.target.nunique() < 2:
        return math.nan
    return float(pair.prediction.rank(method="average").corr(pair.target.rank(method="average")))


def _era_metrics(
    frame: pd.DataFrame,
    signal: str,
    benchmark: str,
    target: str,
    min_rows: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    columns = list(dict.fromkeys([signal, benchmark, target]))
    for date, group in frame.groupby("date", sort=True):
        group = group[columns].replace([np.inf, -np.inf], np.nan).dropna()
        if (
            len(group) < min_rows
            or group[signal].nunique() < 2
            or group[target].nunique() < 2
        ):
            continue

        signal_values = group[signal].reset_index(drop=True)
        target_values = group[target].reset_index(drop=True)
        corr = float(numerai_corr(signal_values.to_frame(signal), target_values)[signal])
        bmc = math.nan
        if signal != benchmark and group[benchmark].nunique() >= 2:
            try:
                bmc_result = correlation_contribution(
                    signal_values.to_frame(signal),
                    group[benchmark].reset_index(drop=True),
                    target_values,
                )
                bmc = float(bmc_result[signal])
            except (ValueError, FloatingPointError, ZeroDivisionError):
                pass

        rows.append(
            {
                "date": date,
                "signal": signal,
                "n_assets": len(group),
                "spearman": _corr(group[signal], group[target]),
                "numerai_corr": corr if np.isfinite(corr) else math.nan,
                "bmc_proxy": bmc if np.isfinite(bmc) else math.nan,
            }
        )
    return pd.DataFrame(rows)


def _churn_metrics(
    frame: pd.DataFrame,
    signals: list[str],
    min_assets: int,
) -> pd.DataFrame:
    """Calculate adjacent-date raw rank churn for a fixed cohort.

    This is a proxy only: Numerai applies its churn rule after the submitted
    signal's own neutralization and normalization steps.
    """

    rows: list[dict[str, object]] = []
    dates = sorted(frame["date"].dropna().unique())
    for signal in signals:
        values = frame[["date", "numerai_ticker", signal]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna(subset=[signal])
        by_date = {
            date: group.set_index("numerai_ticker")[signal]
            for date, group in values.groupby("date", sort=True)
        }
        for previous_date, current_date in zip(dates[:-1], dates[1:]):
            previous = by_date.get(previous_date)
            current = by_date.get(current_date)
            if previous is None or current is None:
                continue
            common = previous.index.intersection(current.index)
            if len(common) < min_assets:
                continue
            previous = previous.loc[common]
            current = current.loc[common]
            if previous.nunique() < 2 or current.nunique() < 2:
                continue
            rows.append(
                {
                    "date": current_date,
                    "signal": signal,
                    "n_assets": len(common),
                    "raw_rank_churn": float(numerai_signal_churn(previous, current)),
                }
            )
    return pd.DataFrame(rows)


def _summarize_churn(churn_scores: pd.DataFrame, *, split: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for signal, group in churn_scores.groupby("signal", sort=False):
        values = group["raw_rank_churn"].dropna().to_numpy(dtype="float64")
        rows.append(
            {
                "split": split,
                "signal": signal,
                "transitions": int(values.size),
                "mean_raw_rank_churn": float(values.mean()) if values.size else math.nan,
                "median_raw_rank_churn": float(np.median(values)) if values.size else math.nan,
                "p90_raw_rank_churn": float(np.quantile(values, 0.90)) if values.size else math.nan,
                "max_raw_rank_churn": float(values.max()) if values.size else math.nan,
            }
        )
    return pd.DataFrame(rows)


def _block_bootstrap_mean(
    values: np.ndarray,
    *,
    block_length: int,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0 or iterations <= 0:
        return math.nan, math.nan
    if values.size < block_length:
        return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))

    rng = np.random.default_rng(seed)
    blocks_needed = math.ceil(values.size / block_length)
    starts = np.arange(values.size)
    estimates = np.empty(iterations, dtype="float64")
    offsets = np.arange(block_length)
    for index in range(iterations):
        block_starts = rng.choice(starts, size=blocks_needed, replace=True)
        sample = values[(block_starts[:, None] + offsets) % values.size].ravel()[: values.size]
        estimates[index] = sample.mean()
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def _summarize(
    era_scores: pd.DataFrame,
    *,
    split: str,
    bootstrap_iterations: int,
    block_length: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for signal, group in era_scores.groupby("signal", sort=False):
        for metric in ("spearman", "numerai_corr", "bmc_proxy"):
            values = group[metric].dropna().to_numpy(dtype="float64")
            low, high = _block_bootstrap_mean(
                values,
                block_length=block_length,
                iterations=bootstrap_iterations,
                seed=20261104,
            )
            rows.append(
                {
                    "split": split,
                    "signal": signal,
                    "metric": metric,
                    "eras": int(values.size),
                    "mean": float(values.mean()) if values.size else math.nan,
                    "median": float(np.median(values)) if values.size else math.nan,
                    "positive_rate": float((values > 0).mean()) if values.size else math.nan,
                    "block_bootstrap_95_low": low,
                    "block_bootstrap_95_high": high,
                    "block_length_eras": block_length,
                }
            )
    return pd.DataFrame(rows)


def replay(
    *,
    features_path: Path,
    benchmark_path: Path,
    example_path: Path,
    output_dir: Path,
    cutoff_year: int = 2023,
    min_assets: int = 3,
    bootstrap_iterations: int = 2000,
    block_length: int = 4,
) -> dict[str, object]:
    schema = pq.read_schema(features_path)
    feature_columns = [
        name
        for name in schema.names
        if name.startswith("sec_") and not name.endswith("_source_lineage")
    ]
    features = pd.read_parquet(
        features_path,
        columns=["date", "numerai_ticker", "target_jupiter_60", *feature_columns],
    )
    features["date"] = pd.to_datetime(features["date"], utc=True, errors="coerce")
    required = {"date", "numerai_ticker", "target_jupiter_60"}
    if not required.issubset(features.columns):
        raise ValueError(f"features missing required columns: {sorted(required - set(features.columns))}")
    if features.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError("features contain duplicate date/ticker keys")

    peer_lineage_audit = _audit_peer_rank_lineage(features_path)
    source_time_audit = _audit_pit_sources(features, peer_lineage_audit)
    failing_sources = {
        feature: counts
        for feature, counts in source_time_audit.items()
        if counts["missing_source_time"]
        or counts["non_strict_source_time"]
        or counts["missing_lineage"]
    }
    if failing_sources:
        raise ValueError(f"PIT source-time audit failed: {failing_sources}")

    tickers = sorted(features["numerai_ticker"].dropna().astype(str).unique().tolist())
    benchmark = _load(
        benchmark_path,
        ["date", "numerai_ticker", "lgbm_jupiter_60"],
        tickers,
    ).rename(columns={"lgbm_jupiter_60": "benchmark_lgbm_jupiter_60"})
    example = _load(
        example_path,
        ["date", "numerai_ticker", "signal"],
        tickers,
    ).rename(columns={"signal": "example_signal"})
    if benchmark.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError("benchmark contains duplicate date/ticker keys")
    if example.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError("example predictions contain duplicate date/ticker keys")

    frame = features.merge(benchmark, on=["date", "numerai_ticker"], how="inner", validate="one_to_one")
    frame = frame.merge(example, on=["date", "numerai_ticker"], how="inner", validate="one_to_one")
    frame["sec_fundamental_growth_composite"] = _rank_composite(
        frame, GROWTH_FEATURES, "sec_fundamental_growth_composite"
    )
    frame["sec_peer_relative_composite"] = _rank_composite(
        frame, PEER_FEATURES, "sec_peer_relative_composite"
    )

    signals = [
        "example_signal",
        "benchmark_lgbm_jupiter_60",
        "sec_fundamental_growth_composite",
        "sec_peer_relative_composite",
        "sec_event_sentiment",
        "sec_event_guidance_per_1k",
        *[feature for feature in GROWTH_FEATURES if feature in frame.columns],
    ]
    signals = [signal for signal in signals if signal in frame.columns]

    if cutoff_year < 2020 or cutoff_year > 2026:
        raise ValueError("cutoff_year must be in [2020, 2026]")
    cutoff = pd.Timestamp(f"{cutoff_year}-01-01", tz="UTC")
    labeled_dates = sorted(frame.loc[frame.target_jupiter_60.notna(), "date"].unique())
    dev_dates = [date for date in labeled_dates if pd.Timestamp(date) < cutoff]
    test_dates = [date for date in labeled_dates if pd.Timestamp(date) >= cutoff]
    if not dev_dates or not test_dates:
        raise ValueError("fixed chronological split leaves an empty development or holdout period")

    all_scores: list[pd.DataFrame] = []
    for signal in signals:
        result = _era_metrics(
            frame,
            signal,
            "benchmark_lgbm_jupiter_60",
            "target_jupiter_60",
            min_assets,
        )
        all_scores.append(result)
    era_scores = pd.concat(all_scores, ignore_index=True) if all_scores else pd.DataFrame()
    era_scores["split"] = np.where(era_scores.date < cutoff, "development", "holdout")
    summaries = pd.concat(
        [
            _summarize(
                era_scores.loc[era_scores.split.eq(split)],
                split=split,
                bootstrap_iterations=bootstrap_iterations,
                block_length=block_length,
            )
            for split in ("development", "holdout")
        ],
        ignore_index=True,
    )
    churn_scores = _churn_metrics(frame, signals, min_assets)
    churn_scores["split"] = np.where(churn_scores.date < cutoff, "development", "holdout")
    churn_summary = pd.concat(
        [
            _summarize_churn(
                churn_scores.loc[churn_scores.split.eq(split)], split=split
            )
            for split in ("development", "holdout")
        ],
        ignore_index=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    era_scores.sort_values(["signal", "date"]).to_csv(output_dir / "era_scores.csv", index=False)
    summaries.to_csv(output_dir / "metrics.csv", index=False)
    churn_scores.sort_values(["signal", "date"]).to_csv(output_dir / "churn_eras.csv", index=False)
    churn_summary.to_csv(output_dir / "churn.csv", index=False)
    audit: dict[str, object] = {
        "status": "diagnostic_only_pit_audited",
        "claims": "No alpha claim; results describe only the selected SEC research cohort.",
        "target": "target_jupiter_60",
        "point_in_time_rule": "Every populated value, YoY/QoQ numerator and denominator, peer-rank constituent, and event feature must have source availability strictly before prediction date.",
        "split": {
            "rule": "fixed calendar split; 2019-2022 development and 2023-2026 holdout",
            "cutoff_year": cutoff_year,
            "cutoff_inclusive_for_holdout": cutoff.isoformat(),
            "development_dates": len(dev_dates),
            "holdout_dates": len(test_dates),
        },
        "sample": {
            "rows_after_three_way_inner_join": int(len(frame)),
            "labeled_rows": int(frame.target_jupiter_60.notna().sum()),
            "tickers": tickers,
            "ticker_count": len(tickers),
            "date_count": int(frame.date.nunique()),
            "date_min": frame.date.min().isoformat(),
            "date_max": frame.date.max().isoformat(),
            "minimum_assets_per_era": min_assets,
        },
        "metrics": {
            "spearman": "per-date rank correlation between prediction and target",
            "numerai_corr": "per-date official numerai_tools scoring function",
            "bmc_proxy": "per-date correlation_contribution against lgbm_jupiter_60; diagnostic proxy only",
            "uncertainty": (
                f"moving-block bootstrap of per-date means, block_length={block_length} eras, iterations={bootstrap_iterations}, seed=20261104"
                if bootstrap_iterations > 0
                else "disabled; point estimates only"
            ),
        },
        "churn": {
            "metric": "raw_rank_churn = 1 - Spearman correlation between adjacent-date signals on common assets",
            "interpretation": "proxy only; it is not official post-neutralization Neutral Churn",
            "minimum_assets_per_transition": min_assets,
            "summary_path": str(output_dir / "churn.csv"),
        },
        "pit_source_time_audit": source_time_audit,
        "peer_rank_lineage_audit": peer_lineage_audit,
        "inputs": {
            str(path): {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in (features_path, benchmark_path, example_path)
        },
        "code_sha256": _sha256(Path(__file__)),
    }
    (output_dir / "audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n", encoding="utf-8")
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--example-preds", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cutoff-year", type=int, default=2023)
    parser.add_argument("--min-assets", type=int, default=3)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--block-length", type=int, default=4)
    args = parser.parse_args(argv)
    audit = replay(
        features_path=args.features,
        benchmark_path=args.benchmark,
        example_path=args.example_preds,
        output_dir=args.output_dir,
        cutoff_year=args.cutoff_year,
        min_assets=args.min_assets,
        bootstrap_iterations=args.bootstrap_iterations,
        block_length=args.block_length,
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
