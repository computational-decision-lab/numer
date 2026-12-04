"""Acquire v6.0 data and prepare bounded-memory, chronological Jupiter panels.

No models or predictive metrics run here. Dates in the locked holdout are only
checked for key/label validity and benchmark coverage. Signed URLs never enter
logs or manifests. Existing complete inputs and outputs are preserved.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests


VERSION = "v6.0"
ANCHOR = pd.Timestamp("2003-01-03")
FIT_END = "2023-09-29"
DEVELOPMENT_END = "2023-12-29"
HOLDOUT_START = "2024-01-05"
HOLDOUT_END = "2026-07-31"
RAW_NAMES = ("features.json", "train.parquet", "validation.parquet",
             "train_benchmark_models.parquet", "validation_benchmark_models.parquet")
BENCHMARK = "lgbm_jupiter_60"
TARGET = "target_jupiter_60"
ROOT = Path(__file__).resolve().parents[1]


def log(message):
    print(f"{datetime.now(timezone.utc).isoformat()} {message}", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_raw(path):
    if path.suffix == ".json":
        metadata = json.loads(path.read_text())
        if not metadata.get("feature_sets", {}).get("medium"):
            raise ValueError("Missing medium feature set")
        return {"feature_count_medium": len(metadata["feature_sets"]["medium"])}
    source = pq.ParquetFile(path)
    expected = {"date", "numerai_ticker"}
    expected.add(BENCHMARK if "benchmark" in path.name else TARGET)
    if not expected.issubset(source.schema.names):
        raise ValueError(f"Unexpected source schema for {path.name}")
    if not source.metadata.num_rows:
        raise ValueError(f"Empty source: {path.name}")
    return {"rows": source.metadata.num_rows, "columns": len(source.schema.names),
            "row_groups": source.num_row_groups}


def acquire_one(data_dir, name):
    destination = data_dir / name
    if destination.exists():
        metadata = validate_raw(destination)
        log(f"Reusing valid raw {name} ({destination.stat().st_size:,} bytes)")
    else:
        from numerapi import NumerAPI
        temporary = data_dir / f".{name}.{uuid.uuid4().hex}.download"
        for attempt in range(3):
            try:
                response = NumerAPI().raw_query(
                    "query($filename:String!){dataset(filename:$filename,tournament:8)}",
                    {"filename": f"{VERSION}/{name}"},
                )
                url = response["data"]["dataset"]
                with requests.get(url, stream=True, timeout=(30, 120)) as download:
                    download.raise_for_status()
                    expected = int(download.headers.get("Content-Length", 0))
                    written, last_report = 0, time.monotonic()
                    with temporary.open("wb") as output:
                        for chunk in download.iter_content(4 * 2**20):
                            if chunk:
                                output.write(chunk)
                                written += len(chunk)
                            if time.monotonic() - last_report > 30:
                                log(f"Downloading {name}: {written / 2**20:.1f} MiB")
                                last_report = time.monotonic()
                    if expected and written != expected:
                        raise ValueError("Incomplete download")
                # The temporary filename has no useful suffix; inspect by name.
                if name.endswith(".json"):
                    json.loads(temporary.read_text())["feature_sets"]["medium"]
                else:
                    pq.ParquetFile(temporary)
                if destination.exists():
                    raise FileExistsError("Destination appeared during download")
                temporary.rename(destination)
                metadata = validate_raw(destination)
                log(f"Downloaded {name}: {written:,} bytes")
                break
            except Exception as exc:
                # Exception messages from HTTP clients can contain signed URLs.
                log(f"Acquisition retry {attempt + 1}/3 for {name}: {type(exc).__name__}")
                if destination.exists() or attempt == 2:
                    raise RuntimeError(f"Acquisition failed for {name}: {type(exc).__name__}") from None
                time.sleep(attempt + 1)
    return {"source": f"{VERSION}/{name}", "bytes": destination.stat().st_size,
            "sha256": sha256(destination), **metadata}


def with_keys(frame):
    if frame[["date", "numerai_ticker"]].isna().any().any():
        raise ValueError("Missing source key")
    frame = frame.copy()
    dates = pd.to_datetime(frame.date, format="%Y-%m-%d")
    offset = (dates - ANCHOR).dt.days
    if (offset % 7 != 0).any():
        raise ValueError("Source dates are not on the expected Friday weekly grid")
    frame["id"] = frame.date + ":" + frame.numerai_ticker
    frame["era"] = (offset // 7 + 1).astype("int32")
    if frame.id.duplicated().any():
        raise ValueError("Duplicate date/ticker source keys")
    return frame


def sample_per_date(frame, rows_per_date):
    """Stable target-independent sample; caller provides complete dates."""
    hashes = pd.util.hash_pandas_object(frame[["date", "numerai_ticker"]], index=False)
    return (frame.assign(_sample_hash=hashes.to_numpy())
            .sort_values(["date", "_sample_hash", "numerai_ticker"])
            .groupby("date", sort=False).head(rows_per_date)
            .drop(columns="_sample_hash"))


class Writer:
    def __init__(self, path):
        self.path, self.writer = path, None
        self.counts, self.rows = {}, 0
        self.feature_ranges = {}

    def write(self, frame):
        if frame.empty:
            return
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, table.schema, compression="zstd")
        elif table.schema != self.writer.schema:
            table = table.cast(self.writer.schema)
        self.writer.write_table(table)
        self.rows += len(frame)
        for date, count in frame.groupby("date").size().items():
            self.counts[date] = self.counts.get(date, 0) + int(count)

    def close(self):
        if self.writer is None:
            raise ValueError(f"No rows written for {self.path.name}")
        self.writer.close()
        return {"file": self.path.name, "rows": self.rows, "dates": len(self.counts),
                "first_date": min(self.counts), "last_date": max(self.counts),
                "rows_by_date": self.counts, "bytes": self.path.stat().st_size,
                "sha256": sha256(self.path)}


def prepare(data_dir, source_manifest, rows_per_date=1024):
    final = data_dir / "prepared"
    if final.exists():
        manifest = json.loads((final / "manifest.json").read_text())
        if manifest.get("status") != "complete" or manifest["rows_per_date"] != rows_per_date:
            raise ValueError("Existing prepared directory has a different/incomplete manifest; preserved")
        if manifest["sources"] != source_manifest:
            raise ValueError("Existing prepared data uses different sources; preserved")
        for output in manifest["outputs"].values():
            path = final / output["file"]
            if pq.ParquetFile(path).metadata.num_rows != output["rows"] or sha256(path) != output["sha256"]:
                raise ValueError(f"Existing output validation failed: {path.name}; preserved")
        log(f"Reusing verified prepared dataset {final}")
        return final, manifest

    temporary = data_dir / f".prepared-{uuid.uuid4().hex}"
    temporary.mkdir()
    metadata = json.loads((data_dir / "features.json").read_text())
    features = metadata["feature_sets"]["medium"]
    source_schema = pq.ParquetFile(data_dir / "train.parquet").schema_arrow
    numeric_features = [feature for feature in features
                        if pa.types.is_integer(source_schema.field(feature).type)
                        or pa.types.is_floating(source_schema.field(feature).type)]
    categorical_features = sorted(set(features).difference(numeric_features))
    names = {"development": "medium_development.parquet",
             "frozen_fit": "medium_frozen_fit.parquet",
             "frozen_fit_sample": "medium_frozen_fit_1024_per_date.parquet",
             "holdout_locked": "medium_holdout_locked.parquet",
             "benchmarks": "benchmark_models.parquet"}
    writers = {key: Writer(temporary / name) for key, name in names.items()}
    manifest = {"status": "building", "created_utc": datetime.now(timezone.utc).isoformat(),
                "data_version": VERSION, "feature_set": "medium", "feature_count": len(features),
                "features": features, "target": TARGET, "benchmark": BENCHMARK,
                "fit_end": FIT_END, "development_end": DEVELOPMENT_END,
                "holdout_start": HOLDOUT_START, "holdout_end": HOLDOUT_END,
                "era_anchor": str(ANCHOR.date()), "embargo_eras": 13,
                "rows_per_date": rows_per_date, "sampling": "smallest stable pandas hash of date/ticker per date",
                "sources": source_manifest, "coverage": {}, "invalid_labels_by_date": {},
                "source_feature_ranges": {}, "categorical_features": categorical_features,
                "outputs": {}}
    for split in ("train", "validation"):
        bench = with_keys(pd.read_parquet(data_dir / f"{split}_benchmark_models.parquet"))
        if (split == "train" and bench.date.ge("2019-01-04").any()) or (split == "validation" and bench.date.lt("2019-01-04").any()):
            raise ValueError("Train and validation benchmark date ranges must be disjoint")
        bench = bench.loc[bench.date <= HOLDOUT_END, ["id", "era", "date", "numerai_ticker", BENCHMARK]]
        if not np.isfinite(bench[BENCHMARK].to_numpy()).all():
            raise ValueError(f"Nonfinite {split} benchmark values")
        writers["benchmarks"].write(bench)
        bench = bench.set_index("id", verify_integrity=True)
        source = pq.ParquetFile(data_dir / f"{split}.parquet")
        columns = ["date", "numerai_ticker", "data_type", TARGET, *features]
        last_date = None
        missing_by_date, matched_by_date = {}, {}
        for group_index in range(source.num_row_groups):
            frame = source.read_row_group(group_index, columns=columns).to_pandas()
            frame = with_keys(frame.loc[frame.data_type == split])
            if frame.empty:
                continue
            if (split == "train" and frame.date.ge("2019-01-04").any()) or (split == "validation" and frame.date.lt("2019-01-04").any()):
                raise ValueError("Train and validation feature date ranges must be disjoint")
            if last_date is not None and frame.date.min() <= last_date:
                raise ValueError("Feature row groups overlap dates; per-date sampling requires a carry buffer")
            last_date = frame.date.max()
            # Preserve integer feature storage and document actual normalization ranges.
            for feature in numeric_features:
                values = frame[feature].to_numpy()
                low, high = float(values.min()), float(values.max())
                prior = manifest["source_feature_ranges"].get(feature, [low, high])
                manifest["source_feature_ranges"][feature] = [min(low, prior[0]), max(high, prior[1])]
            frame = frame.loc[frame.date <= HOLDOUT_END].copy()
            if frame.empty:
                continue
            valid = np.isfinite(frame[TARGET].to_numpy()) & frame[TARGET].between(0, 1).to_numpy()
            invalid_counts = frame.loc[~valid].groupby("date").size()
            manifest["invalid_labels_by_date"].update({date: int(count) for date, count in invalid_counts.items()})
            frame = frame.loc[valid].copy()
            matches = frame.id.isin(bench.index)
            if (frame.date.ge("2019-01-04") & ~matches).any():
                raise ValueError("Intended 2019+ evaluation benchmark coverage is below 100%")
            if matches.any():
                aligned = bench.loc[frame.loc[matches, "id"]]
                if not np.array_equal(aligned.era.to_numpy(), frame.loc[matches, "era"].to_numpy()):
                    raise ValueError("Benchmark era mismatch by source key")
            missing_by_date.update({date: int(count) for date, count in frame.loc[~matches].groupby("date").size().items()})
            matched_by_date.update({date: int(count) for date, count in frame.loc[matches].groupby("date").size().items()})
            frame = frame[["id", "era", "date", "numerai_ticker", "data_type", TARGET, *features]]
            writers["development"].write(frame.loc[frame.date <= DEVELOPMENT_END])
            fit = frame.loc[frame.date <= FIT_END]
            writers["frozen_fit"].write(fit)
            writers["frozen_fit_sample"].write(sample_per_date(fit, rows_per_date))
            writers["holdout_locked"].write(frame.loc[frame.date.between(HOLDOUT_START, HOLDOUT_END)])
            log(f"Prepared {split} group {group_index + 1}/{source.num_row_groups}: {len(frame):,} valid rows through {frame.date.max()}")
        manifest["coverage"][split] = {
            "matched_rows": sum(matched_by_date.values()), "missing_rows": sum(missing_by_date.values()),
            "matched_rows_by_date": matched_by_date, "missing_rows_by_date": missing_by_date,
            "missing_pre2006_rows": sum(count for date, count in missing_by_date.items() if date < "2006-01-06"),
            "evaluation_2019_onward_coverage": 1.0,
        }
        del bench
    for key, writer in writers.items():
        manifest["outputs"][key] = writer.close()
    manifest["feature_dtypes"] = {feature: str(pq.ParquetFile(temporary / names["development"]).schema_arrow.field(feature).type)
                                  for feature in features}
    manifest["status"] = "complete"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2))
    temporary.rename(final)
    log(f"Preparation complete: {final}")
    return final, manifest


def prepare_production_sample(prepared_dir):
    """Store mature labels for a later frozen-parameter refit, without fitting.

    Reuse the existing all-date frozen-fit sample, then add 2023Q4 and the
    locked period using exactly the same target-independent sampling rule.
    The original validation artifacts and manifest remain immutable.
    """
    prepared_dir = Path(prepared_dir)
    manifest = json.loads((prepared_dir / "manifest.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Complete prepared data is required")
    source_keys = ("frozen_fit_sample", "development", "holdout_locked")
    source_hashes = {key: manifest["outputs"][key]["sha256"] for key in source_keys}
    output = prepared_dir / "production_fit_sample.parquet"
    metadata_path = prepared_dir / "production_fit_manifest.json"
    if output.exists() or metadata_path.exists():
        if not output.exists() or not metadata_path.exists():
            raise ValueError("Incomplete existing production sample preserved")
        metadata = json.loads(metadata_path.read_text())
        if metadata["sources"] != source_hashes or metadata["sha256"] != sha256(output):
            raise ValueError("Existing production sample source/hash mismatch; preserved")
        return output, metadata
    temporary = prepared_dir / f".production_fit_sample-{uuid.uuid4().hex}.parquet"
    writer = Writer(temporary)
    previous_date = None
    for key in source_keys:
        source = pq.ParquetFile(prepared_dir / manifest["outputs"][key]["file"])
        date_index = source.schema.names.index("date")
        for group_index in range(source.num_row_groups):
            stats = source.metadata.row_group(group_index).column(date_index).statistics
            if key == "development" and stats and stats.has_min_max and stats.max <= FIT_END:
                continue
            frame = source.read_row_group(group_index).to_pandas()
            if key == "development":
                frame = frame.loc[frame.date > FIT_END]
            if frame.empty:
                continue
            if previous_date is not None and frame.date.min() <= previous_date:
                raise ValueError("Production sample sources overlap dates")
            previous_date = frame.date.max()
            if key != "frozen_fit_sample":
                frame = sample_per_date(frame, manifest["rows_per_date"])
            writer.write(frame)
        log(f"Production sample added {key}; cumulative rows={writer.rows:,}")
    metadata = writer.close()
    if max(metadata["rows_by_date"].values()) > manifest["rows_per_date"] or metadata["last_date"] > HOLDOUT_END:
        raise ValueError("Production sample violates date/row limits")
    metadata.update(file=output.name, sources=source_hashes,
                    rows_per_date=manifest["rows_per_date"], target=TARGET,
                    sampling=manifest["sampling"], use="Frozen-parameter refit only after one locked evaluation; no new tuning",
                    created_utc=datetime.now(timezone.utc).isoformat())
    metadata_temporary = prepared_dir / f".production_fit_manifest-{uuid.uuid4().hex}.json"
    metadata_temporary.write_text(json.dumps(metadata, indent=2))
    temporary.rename(output)
    metadata_temporary.rename(metadata_path)
    log(f"Production sample complete: {output} ({metadata['rows']:,} rows)")
    return output, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "storage/datasets/v6.0",
        help="directory for downloaded inputs and prepared panels; use a volume with sufficient free space",
    )
    parser.add_argument("--rows-per-date", type=int, default=1024)
    parser.add_argument("--download-workers", type=int, default=2)
    parser.add_argument("--production-only", action="store_true", help="Add the production sample to an already complete preparation")
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    if args.rows_per_date < 1 or not 1 <= args.download_workers <= 4:
        raise ValueError("rows-per-date must be positive; download-workers must be 1..4")
    if args.production_only:
        output, metadata = prepare_production_sample(data_dir / "prepared")
        print(json.dumps({"file": str(output), **{key: metadata[key] for key in ("rows", "dates", "first_date", "last_date", "bytes", "sha256")}}, indent=2), flush=True)
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(data_dir).free < 10 * 2**30:
        raise ValueError("At least 10 GiB of free space is required")
    source_manifest = {}
    with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
        futures = {pool.submit(acquire_one, data_dir, name): name for name in RAW_NAMES}
        for future in as_completed(futures):
            source_manifest[futures[future]] = future.result()
    log("All five raw sources acquired and SHA256 verified; starting streaming preparation")
    final, manifest = prepare(data_dir, source_manifest, args.rows_per_date)
    print(json.dumps({"directory": str(final), "outputs": {key: {k: value[k] for k in ("file", "rows", "dates", "first_date", "last_date", "bytes")}
                    for key, value in manifest["outputs"].items()}, "coverage": {key: {k: value[k] for k in ("matched_rows", "missing_rows", "missing_pre2006_rows")}
                    for key, value in manifest["coverage"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
