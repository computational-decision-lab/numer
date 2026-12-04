"""Bounded resource audit for the multi-horizon feature factory.

The full Unity medium contract is intentionally not materialized by this
command.  It measures a representative feature block on a bounded ticker/date
sample, estimates the corresponding full-panel memory, runtime and compressed
storage, and records whether the execution fits the explicit local budget.
The result is an execution-planning artifact, never predictive evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import tempfile
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from competition.multi_horizon_feature_factory import (
    DEFAULT_HORIZONS,
    DEFAULT_FAMILIES,
    _date_filter_value,
    eligible_numeric_features,
    generated_columns,
    generate_family_features,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "storage/datasets/v6.0/prepared/medium_development.parquet"
DEFAULT_FEATURES = ROOT / "storage/datasets/v6.0/features.json"
VERSION = "feature-factory-resource-benchmark-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_csv(value: str) -> list[str]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("value cannot be empty")
    return values


def _peak_rss_bytes() -> int:
    # Linux reports ru_maxrss in KiB; macOS reports bytes.  The workspace is
    # Linux, but keeping the conversion explicit avoids ambiguous manifests.
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value * 1024 if value < 10_000_000 else value


def _sample_panel(
    source: Path,
    features: Sequence[str],
    *,
    date_count: int,
    ticker_count: int,
) -> tuple[pd.DataFrame, int, int]:
    parquet = pq.ParquetFile(source)
    raw_dates = pq.read_table(source, columns=["date"]).column("date").unique().to_pylist()
    dates = pd.DatetimeIndex(pd.to_datetime(raw_dates, utc=True, errors="raise")).normalize().unique().sort_values()
    if len(dates) < date_count:
        raise ValueError(f"source has only {len(dates)} dates; requested {date_count}")
    selected_dates = dates[:date_count]
    # Include the first dates only for a bounded timing sample.  The benchmark
    # is not used for model fitting; long-window warmup is represented by the
    # source rows that fall inside this interval.
    date_type = parquet.schema_arrow.field("date").type
    frame = pd.read_parquet(
        source,
        columns=["numerai_ticker", "date", *features],
        filters=[
            ("date", ">=", _date_filter_value(selected_dates[0], date_type)),
            ("date", "<", _date_filter_value(selected_dates[-1] + pd.Timedelta(days=1), date_type)),
        ],
    )
    if frame.empty:
        raise ValueError("bounded resource sample is empty")
    tickers = sorted(frame["numerai_ticker"].astype(str).unique())[:ticker_count]
    frame = frame[frame["numerai_ticker"].astype(str).isin(tickers)].copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="raise")
    frame = frame.sort_values(["numerai_ticker", "date"], kind="mergesort").reset_index(drop=True)
    return frame, int(len(selected_dates)), int(len(tickers))


def benchmark(
    *,
    source: str | Path = DEFAULT_SOURCE,
    feature_manifest: str | Path = DEFAULT_FEATURES,
    feature_count: int = 16,
    date_count: int = 130,
    ticker_count: int = 256,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    families: Sequence[str] = DEFAULT_FAMILIES,
    memory_budget_gb: float = 8.0,
    disk_budget_gb: float = 20.0,
    runtime_budget_minutes: float = 60.0,
) -> dict[str, Any]:
    source = Path(source)
    audit = eligible_numeric_features(feature_manifest=feature_manifest, input_parquet=source)
    all_features = list(audit["eligible_features"])
    if feature_count < 1 or feature_count > len(all_features):
        raise ValueError(f"feature_count must be in [1, {len(all_features)}]")
    selected_features = all_features[:feature_count]
    frame, sampled_dates, sampled_tickers = _sample_panel(
        source,
        selected_features,
        date_count=date_count,
        ticker_count=ticker_count,
    )
    input_bytes = int(frame.memory_usage(index=True, deep=True).sum())
    start = time.perf_counter()
    result = generate_family_features(
        frame,
        selected_features,
        horizons=horizons,
        families=families,
        backend="auto",
    )
    elapsed = time.perf_counter() - start
    output_bytes = int(result.memory_usage(index=True, deep=True).sum())
    peak_rss = _peak_rss_bytes()

    with tempfile.TemporaryDirectory(prefix="numerai_factory_benchmark_") as temp_dir:
        sample_path = Path(temp_dir) / "sample.parquet"
        result.to_parquet(sample_path, compression="zstd", index=False)
        compressed_bytes = sample_path.stat().st_size

    source_pf = pq.ParquetFile(source)
    full_rows = int(source_pf.metadata.num_rows)
    full_feature_count = len(all_features)
    generated_per_feature = len(generated_columns([selected_features[0]], horizons, families))
    sample_columns = 2 + feature_count + feature_count * generated_per_feature
    full_columns = 2 + full_feature_count + full_feature_count * generated_per_feature
    row_scale = full_rows / max(1, len(frame))
    column_scale = full_columns / max(1, sample_columns)
    estimates = {
        "full_rows": full_rows,
        "full_feature_count": full_feature_count,
        "full_generated_columns": full_feature_count * generated_per_feature,
        "full_output_columns": full_columns,
        "estimated_peak_memory_bytes": int(max(peak_rss, output_bytes) * row_scale * column_scale),
        "estimated_output_memory_bytes": int(output_bytes * row_scale * column_scale),
        "estimated_compressed_storage_bytes": int(compressed_bytes * row_scale * column_scale),
        "estimated_runtime_seconds": float(elapsed * row_scale * full_feature_count / feature_count),
    }
    checks = {
        "memory_budget_bytes": int(memory_budget_gb * 1024**3),
        "disk_budget_bytes": int(disk_budget_gb * 1024**3),
        "runtime_budget_seconds": float(runtime_budget_minutes * 60),
        "memory_within_budget": estimates["estimated_peak_memory_bytes"] <= int(memory_budget_gb * 1024**3),
        "disk_within_budget": estimates["estimated_compressed_storage_bytes"] <= int(disk_budget_gb * 1024**3),
        "runtime_within_budget": estimates["estimated_runtime_seconds"] <= runtime_budget_minutes * 60,
    }
    status = "APPROVED_FOR_STAGED_RUN" if all(
        checks[key] for key in ("memory_within_budget", "disk_within_budget", "runtime_within_budget")
    ) else "BLOCKED_RESOURCE_BUDGET"
    return {
        "version": VERSION,
        "created_utc": _utc_now(),
        "source": {"path": str(source), "rows": full_rows, "sha256": _sha256(source)},
        "feature_contract": {
            "path": str(feature_manifest),
            "declared_count": audit["declared_count"],
            "eligible_numeric_count": audit["eligible_numeric_count"],
        },
        "sample": {
            "rows": int(len(frame)),
            "dates": sampled_dates,
            "tickers": sampled_tickers,
            "features": selected_features,
            "horizons_weeks": [int(value) for value in horizons],
            "families": list(families),
            "input_memory_bytes": input_bytes,
            "output_memory_bytes": output_bytes,
            "compressed_storage_bytes": int(compressed_bytes),
            "elapsed_seconds": float(elapsed),
            "peak_rss_bytes": peak_rss,
            "output_columns": int(len(result.columns)),
        },
        "estimates": estimates,
        "budget": checks,
        "status": status,
        "decision": (
            "Run one family and one feature block at a time; full materialization is outside the local budget."
            if status == "BLOCKED_RESOURCE_BUDGET"
            else "A staged materialization is within the declared budget; retain partial manifests and review before scaling."
        ),
    }


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_report(payload: dict[str, Any]) -> str:
    sample = payload["sample"]
    estimates = payload["estimates"]
    budget = payload["budget"]
    def gib(value: int | float) -> str:
        return f"{float(value) / 1024**3:.2f} GiB"
    lines = [
        "# Multi-Horizon Feature Factory Resource Benchmark",
        "",
        f"Status: `{payload['status']}`",
        "",
        "This is a bounded execution audit. It contains no target fitting, score, Alpha selection or production authorization.",
        "",
        f"- Sample: `{sample['rows']:,}` rows, `{sample['dates']}` dates, `{sample['tickers']}` tickers, `{len(sample['features'])}` features",
        f"- Families: `{', '.join(sample['families'])}`; horizons: `{', '.join(str(v) + 'w' for v in sample['horizons_weeks'])}`",
        f"- Sample runtime: `{sample['elapsed_seconds']:.2f}s`; output: `{sample['output_columns']}` columns; compressed: `{gib(sample['compressed_storage_bytes'])}`",
        "",
        "## Full-contract estimate",
        "",
        "| Quantity | Estimate | Budget check |",
        "|---|---:|---|",
        f"| Peak memory | {gib(estimates['estimated_peak_memory_bytes'])} | {'PASS' if budget['memory_within_budget'] else 'BLOCK'} |",
        f"| Compressed storage | {gib(estimates['estimated_compressed_storage_bytes'])} | {'PASS' if budget['disk_within_budget'] else 'BLOCK'} |",
        f"| Runtime | {estimates['estimated_runtime_seconds'] / 3600:.2f} hours | {'PASS' if budget['runtime_within_budget'] else 'BLOCK'} |",
        f"| Candidate columns | {estimates['full_output_columns']:,} | informational |",
        "",
        f"Decision: {payload['decision']}",
        "",
        "The estimate is intentionally conservative and linear in rows/features. A real staged run must still record tile hashes and partial manifests; it cannot be treated as predictive evidence.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--feature-count", type=int, default=16)
    parser.add_argument("--date-count", type=int, default=130)
    parser.add_argument("--ticker-count", type=int, default=256)
    parser.add_argument("--horizons", type=_parse_csv, default=list(DEFAULT_HORIZONS))
    parser.add_argument("--families", type=_parse_csv, default=list(DEFAULT_FAMILIES))
    parser.add_argument("--memory-budget-gb", type=float, default=8.0)
    parser.add_argument("--disk-budget-gb", type=float, default=20.0)
    parser.add_argument("--runtime-budget-minutes", type=float, default=60.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = benchmark(
        source=args.source,
        feature_manifest=args.features,
        feature_count=args.feature_count,
        date_count=args.date_count,
        ticker_count=args.ticker_count,
        horizons=[int(value) for value in args.horizons],
        families=args.families,
        memory_budget_gb=args.memory_budget_gb,
        disk_budget_gb=args.disk_budget_gb,
        runtime_budget_minutes=args.runtime_budget_minutes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": payload["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
