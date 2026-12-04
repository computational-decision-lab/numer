"""Bounded performance benchmark for the Unity historical feature factory.

The benchmark measures the causal implementation on a real local fixture but
does not select a model, open a consumed holdout, or claim predictive value.
It intentionally defaults to a bounded number of features so the generated
columns are not materialized at once for a 1M+ row table.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import time

import pandas as pd
import pyarrow.parquet as pq

from competition.historical_feature_factory import (
    _dataframe_sha256,
    _date_filter_value,
    _feature_columns_from_manifest,
    sha256_file,
    transform_history,
    write_temporal_feature_chunks,
)


ROOT = Path(__file__).resolve().parents[1]


def _distinct_parquet_values(path: Path, column: str) -> int:
    """Count distinct values with bounded batches instead of loading a column."""
    values: set[object] = set()
    for batch in pq.ParquetFile(path).iter_batches(columns=[column], batch_size=131_072):
        values.update(batch.column(0).to_pylist())
    return len(values)


def run_benchmark(
    input_path: Path,
    feature_manifest: Path,
    *,
    feature_set: str = "medium",
    feature_count: int = 16,
    backend: str = "binned_numba",
    short_window: int = 13,
    long_window: int = 52,
    min_periods: int | None = None,
) -> dict:
    features = _feature_columns_from_manifest(feature_manifest, feature_set)
    if feature_count < 1:
        raise ValueError("feature_count must be positive")
    selected = features[:feature_count]
    frame = pd.read_parquet(input_path, columns=["numerai_ticker", "date", *selected])
    started = time.perf_counter()
    transformed = transform_history(
        frame,
        selected,
        short_window=short_window,
        long_window=long_window,
        min_periods=min_periods,
        backend=backend,
    )
    elapsed = time.perf_counter() - started
    generated = len(selected) * 4
    output_bytes_estimate = len(frame) * generated * 8
    return {
        "version": "unity-history-benchmark-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path),
            "rows": int(len(frame)),
            "tickers": int(frame["numerai_ticker"].nunique()),
            "dates": int(frame["date"].nunique()),
        },
        "feature_set": feature_set,
        "declared_feature_count": len(features),
        "selected_feature_count": len(selected),
        "selected_features": selected,
        "generated_features": generated,
        "backend": backend,
        "short_window_weeks": short_window,
        "long_window_weeks": long_window,
        "window_rule": "current weekly era plus previous N-1 calendar weeks, selected by UTC date",
        "min_periods": min_periods if min_periods is not None else long_window,
        "elapsed_seconds": elapsed,
        "rows_per_second": len(frame) / elapsed if elapsed else None,
        "generated_columns_in_memory": int(len(transformed.columns) - len(frame.columns)),
        "estimated_full_generated_output_bytes": output_bytes_estimate,
        "output_finite_fraction": {
            column: float(transformed[column].notna().mean())
            for column in transformed.columns
            if "__" in column
        },
        "interpretation": "engineering benchmark only; no predictive selection or Alpha claim",
    }


def render_markdown(result: dict) -> str:
    return "\n".join(
        [
            "# Unity historical feature medium benchmark",
            "",
            f"Created UTC: `{result['created_utc']}`; read-only: `{result['read_only']}`.",
            "",
            f"Input `{result['input']['path']}`: {result['input']['rows']:,} rows, {result['input']['tickers']:,} tickers, {result['input']['dates']:,} dates.",
            f"Selected `{result['selected_feature_count']}` / `{result['declared_feature_count']}` `{result['feature_set']}` features; backend `{result['backend']}`; calendar-week windows `{result['short_window_weeks']}/{result['long_window_weeks']}`.",
            "",
            "| Measure | Value |",
            "|---|---:|",
            f"| Elapsed seconds | `{result['elapsed_seconds']:.3f}` |",
            f"| Rows/second | `{result['rows_per_second']:.0f}` |",
            f"| Generated columns in memory | `{result['generated_columns_in_memory']}` |",
            f"| Estimated output bytes for selected block | `{result['estimated_full_generated_output_bytes']:,}` |",
            "",
            "This is an implementation benchmark. It does not evaluate NCORR, BMC/NBMC, NMMC, model weights, or a consumed period.",
            "",
        ]
    )


def run_temporal_benchmark(
    input_path: Path,
    feature_manifest: Path,
    output_dir: Path,
    *,
    feature_set: str = "medium",
    feature_count: int = 16,
    dates_per_chunk: int = 52,
    backend: str = "binned_numba",
    short_window: int = 13,
    long_window: int = 52,
    min_periods: int | None = None,
    date_start: str | None = None,
    date_end: str | None = None,
) -> dict:
    features = _feature_columns_from_manifest(feature_manifest, feature_set)
    if feature_count < 1:
        raise ValueError("feature_count must be positive")
    selected = features[:feature_count]
    parquet = pq.ParquetFile(input_path)
    started = time.perf_counter()
    manifest = write_temporal_feature_chunks(
        input_path,
        output_dir,
        selected,
        keep_columns=["numerai_ticker", "date"],
        chunk_size_features=feature_count,
        dates_per_chunk=dates_per_chunk,
        short_window=short_window,
        long_window=long_window,
        min_periods=min_periods,
        dataset_version="v6.0",
        backend=backend,
        date_start=date_start,
        date_end=date_end,
    )
    elapsed = time.perf_counter() - started
    expected_rows = sum(manifest["expected_rows_per_feature_block"])
    output_rows = sum(chunk["output"]["rows"] for chunk in manifest["chunks"])
    expected_chunks = manifest["date_block_count"] * manifest["feature_block_count"]
    if output_rows != expected_rows or len(manifest["chunks"]) != expected_chunks:
        raise RuntimeError(
            f"temporal output coverage mismatch: rows {output_rows}/{expected_rows}, "
            f"chunks {len(manifest['chunks'])}/{expected_chunks}"
        )
    peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    date_column = pq.read_table(input_path, columns=["date"]).column("date").unique().to_pylist()
    date_count = len(date_column)
    return {
        "version": "unity-history-temporal-benchmark-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path),
            "rows": int(parquet.metadata.num_rows),
            "tickers": _distinct_parquet_values(input_path, "numerai_ticker"),
            "dates": date_count,
            "row_groups": int(parquet.metadata.num_row_groups),
        },
        "feature_set": feature_set,
        "declared_feature_count": len(features),
        "selected_feature_count": len(selected),
        "selected_features": selected,
        "generated_features": len(selected) * 4,
        "backend": backend,
        "dates_per_chunk": dates_per_chunk,
        "date_range": manifest["date_range"],
        "output_dir": str(output_dir),
        "output_rows": output_rows,
        "output_tiles": len(manifest["chunks"]),
        "output_manifest_sha256": sha256_file(output_dir / "manifest.json"),
        "elapsed_seconds": elapsed,
        "rows_per_second": output_rows / elapsed if elapsed else None,
        "process_peak_rss_bytes": peak_rss_bytes,
        "process_peak_rss_gib": peak_rss_bytes / (1024**3),
        "input_manifest": manifest,
        "interpretation": "engineering benchmark only; no predictive selection or Alpha claim",
    }


def render_temporal_markdown(result: dict) -> str:
    return "\n".join(
        [
            "# Unity historical feature temporal benchmark",
            "",
            f"Created UTC: `{result['created_utc']}`; read-only: `{result['read_only']}`.",
            "",
            f"Input `{result['input']['path']}`: {result['input']['rows']:,} rows, {result['input']['tickers']:,} tickers, {result['input']['dates']:,} dates, {result['input']['row_groups']:,} row groups.",
            f"Selected `{result['selected_feature_count']}` / `{result['declared_feature_count']}` `{result['feature_set']}` features; backend `{result['backend']}`; `{result['dates_per_chunk']}` dates per tile.",
            f"Output: {result['output_rows']:,} rows in {result['output_tiles']:,} tiles; manifest SHA-256 `{result['output_manifest_sha256']}`.",
            "",
            "| Measure | Value |",
            "|---|---:|",
            f"| Elapsed seconds | `{result['elapsed_seconds']:.3f}` |",
            f"| Rows/second | `{result['rows_per_second']:.0f}` |",
            f"| Process peak RSS | `{result['process_peak_rss_gib']:.3f} GiB` |",
            "",
            "This is an implementation benchmark. It does not evaluate NCORR, BMC/NBMC, NMMC, model weights, or a consumed period.",
            "",
        ]
    )


def verify_temporal_tiles(input_path: Path, temporal_output_dir: Path) -> dict:
    temporal_output_dir = Path(temporal_output_dir)
    manifest_path = temporal_output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parquet = pq.ParquetFile(input_path)
    id_col, date_col = manifest["join_key"]
    date_type = parquet.schema_arrow.field(date_col).type
    verified = []
    feature_block_ids = sorted({int(chunk["feature_block_index"]) for chunk in manifest["chunks"]})
    expected_rows_by_block = manifest["expected_rows_per_feature_block"]
    for feature_block_index in feature_block_ids:
        chunks = [
            chunk
            for chunk in manifest["chunks"]
            if int(chunk["feature_block_index"]) == feature_block_index
        ]
        if len(chunks) != int(manifest["date_block_count"]):
            raise RuntimeError(
                f"feature block {feature_block_index} has {len(chunks)} tiles; "
                f"expected {manifest['date_block_count']}"
            )
        for chunk in chunks:
            start = pd.Timestamp(chunk["target_date_start"], tz="UTC")
            end_exclusive = pd.Timestamp(chunk["target_date_end"], tz="UTC") + pd.Timedelta(days=1)
            expected = pd.read_parquet(
                input_path,
                engine="pyarrow",
                columns=[id_col, date_col],
                filters=[
                    (date_col, ">=", _date_filter_value(start, date_type)),
                    (date_col, "<", _date_filter_value(end_exclusive, date_type)),
                ],
            )
            actual_path = Path(chunk["output"]["path"])
            if not actual_path.is_absolute():
                actual_path = temporal_output_dir / actual_path
            actual = pd.read_parquet(actual_path, columns=[id_col, date_col])
            expected[date_col] = pd.to_datetime(expected[date_col], utc=True)
            actual[date_col] = pd.to_datetime(actual[date_col], utc=True)
            expected = expected.sort_values([id_col, date_col], kind="mergesort").reset_index(drop=True)
            actual = actual.sort_values([id_col, date_col], kind="mergesort").reset_index(drop=True)
            if expected.duplicated([id_col, date_col]).any():
                raise RuntimeError(f"source contains duplicate keys in {chunk['target_date_start']}..{chunk['target_date_end']}")
            if actual.duplicated([id_col, date_col]).any():
                raise RuntimeError(f"output contains duplicate keys in {chunk['target_date_start']}..{chunk['target_date_end']}")
            if len(expected) != len(actual) or not expected.equals(actual):
                raise RuntimeError(f"output key coverage mismatch in {chunk['target_date_start']}..{chunk['target_date_end']}")
            verified.append(
                {
                    "feature_block_index": feature_block_index,
                    "date_start": chunk["target_date_start"],
                    "date_end": chunk["target_date_end"],
                    "rows": int(len(actual)),
                    "key_sha256": _dataframe_sha256(actual),
                    "output_sha256": chunk["output"]["sha256"],
                }
            )
        verified_rows = sum(
            item["rows"] for item in verified if item["feature_block_index"] == feature_block_index
        )
        expected_rows = int(expected_rows_by_block[feature_block_index])
        if verified_rows != expected_rows:
            raise RuntimeError(
                f"verified row count for feature block {feature_block_index} "
                f"{verified_rows} differs from manifest {expected_rows}"
            )
    verified_rows = sum(chunk["rows"] for chunk in verified)
    return {
        "version": "unity-history-temporal-coverage-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"path": str(input_path), "sha256": sha256_file(input_path)},
        "temporal_output_dir": str(temporal_output_dir),
        "temporal_manifest_sha256": sha256_file(manifest_path),
        "join_key": [id_col, date_col],
        "verified_rows": verified_rows,
        "verified_tiles": len(verified),
        "verified_feature_blocks": len(feature_block_ids),
        "source_output_keys_match": True,
        "duplicate_keys": False,
        "tiles": verified,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "storage/datasets/v6.0/prepared/medium_frozen_fit_1024_per_date.parquet")
    parser.add_argument("--features", type=Path, default=ROOT / "storage/datasets/v6.0/features.json")
    parser.add_argument("--feature-set", default="medium")
    parser.add_argument("--feature-count", type=int, default=16)
    parser.add_argument("--backend", choices=["auto", "binned_numba", "reference"], default="binned_numba")
    parser.add_argument("--temporal", action="store_true", help="use bounded date tiles with staleness state carry")
    parser.add_argument("--dates-per-chunk", type=int, default=52)
    parser.add_argument("--date-start", default=None)
    parser.add_argument("--date-end", default=None)
    parser.add_argument("--verify-existing", action="store_true", help="verify row-key coverage for existing temporal tiles")
    parser.add_argument(
        "--coverage-report",
        type=Path,
        default=ROOT / "storage/architecture/unity_history_temporal_coverage_v1_20261106.json",
    )
    parser.add_argument(
        "--temporal-output-dir",
        type=Path,
        default=ROOT / "storage/architecture/unity_history_temporal_tiles_v1_20261106",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "storage/architecture/unity_history_medium_benchmark_v3_20261106.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "storage/architecture/unity_history_medium_benchmark_v3_20261106.md")
    args = parser.parse_args(argv)
    if args.verify_existing:
        result = verify_temporal_tiles(args.input, args.temporal_output_dir)
        args.coverage_report.parent.mkdir(parents=True, exist_ok=True)
        args.coverage_report.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps({"coverage_report": str(args.coverage_report), "verified_rows": result["verified_rows"], "verified_tiles": result["verified_tiles"]}, ensure_ascii=False))
        return 0
    if args.temporal:
        if args.temporal_output_dir.exists() and any(args.temporal_output_dir.iterdir()):
            raise SystemExit(f"refusing to overwrite non-empty temporal output: {args.temporal_output_dir}")
        result = run_temporal_benchmark(
            args.input,
            args.features,
            args.temporal_output_dir,
            feature_set=args.feature_set,
            feature_count=args.feature_count,
            dates_per_chunk=args.dates_per_chunk,
            backend=args.backend,
            date_start=args.date_start,
            date_end=args.date_end,
        )
        markdown = render_temporal_markdown(result)
    else:
        result = run_benchmark(
            args.input,
            args.features,
            feature_set=args.feature_set,
            feature_count=args.feature_count,
            backend=args.backend,
        )
        markdown = render_markdown(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(markdown, encoding="utf-8")
    print(json.dumps({"json": str(args.output), "markdown": str(args.markdown), "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
