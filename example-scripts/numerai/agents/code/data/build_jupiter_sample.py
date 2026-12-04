"""Project remote v6 data into a bounded, reproducible local Jupiter sample.

Only selected Parquet column chunks are fetched. Raw multi-GB source files are
never downloaded to disk. Signed URLs are deliberately excluded from manifests.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import shutil
import time
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numerapi import NumerAPI


class ProjectedFile(io.RawIOBase):
    def __init__(self, remote, ranges, chunks):
        self.remote = remote
        self.ranges = ranges
        self.chunks = chunks
        self.starts = [r[0] for r in ranges]
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (
            self.position + offset if whence == 1 else self.remote.size + offset
        )
        return self.position

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Unbounded remote reads are prohibited")
        i = bisect.bisect_right(self.starts, self.position) - 1
        if i >= 0 and self.position + size <= self.ranges[i][1]:
            start = self.position - self.ranges[i][0]
            out = self.chunks[i][start:start + size]
        else:
            self.remote.seek(self.position)
            out = self.remote.read(size)
        self.position += len(out)
        return out


def projected_group(fs, url, remote, metadata, group, columns):
    rg = metadata.row_group(group)
    names = {rg.column(i).path_in_schema: i for i in range(rg.num_columns)}
    ranges = []
    for name in columns:
        col = rg.column(names[name])
        start = col.dictionary_page_offset or col.data_page_offset
        ranges.append((start, start + col.total_compressed_size))
    merged = []
    for start, end in sorted(ranges):
        if merged and start - merged[-1][1] <= 8192:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    for attempt in range(3):
        try:
            chunks = fs.cat_ranges(
                [url] * len(merged), [r[0] for r in merged],
                [r[1] for r in merged], batch_size=12, on_error="raise",
            )
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    if any(len(chunk) != end - start for chunk, (start, end) in zip(chunks, merged)):
        raise IOError("Server did not honor a bounded byte-range request")
    source = ProjectedFile(remote, merged, chunks)
    pf = pq.ParquetFile(source, metadata=metadata, pre_buffer=False)
    frame = pf.read_row_group(group, columns=columns, use_threads=False).to_pandas()
    return frame, sum(len(c) for c in chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("numerai/v6.0/jupiter_cpu"))
    parser.add_argument("--rows-per-date", type=int, default=2048)
    parser.add_argument("--train-date-step", type=int, default=4)
    parser.add_argument("--round", type=int, default=None, help="Pin the Numerai dataset round for reproducibility")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output_dir).free < 800 * 2**20:
        raise RuntimeError("At least 800 MiB free disk is required before sampling")
    napi = NumerAPI()
    round_num = args.round if args.round is not None else napi.get_current_round()
    query = "query($filename:String!,$round:Int){dataset(filename:$filename,round:$round,tournament:8)}"
    meta_path = args.output_dir.parent / "features.json"
    if not meta_path.exists():
        napi.download_dataset("v6.0/features.json", str(meta_path), round_num=round_num)
    features = json.loads(meta_path.read_text())["feature_sets"]["medium"]
    fs = fsspec.filesystem("http", block_size=65536, cache_type="none")
    manifest = {"data_version": "v6.0", "round": round_num, "feature_set": "medium", "features": features,
                "rows_per_date": args.rows_per_date, "train_date_step": args.train_date_step,
                "sampling": "smallest pandas stable hash of (numerai_ticker, date) per date; independent of target",
                "source_files": [], "created_utc": pd.Timestamp.now(tz="UTC").isoformat()}
    for split in ("train", "validation"):
        destination = args.output_dir / f"{split}.parquet"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing sample: {destination}")
        filename = f"v6.0/{split}.parquet"
        url = napi.raw_query(query, {"filename": filename, "round": round_num})["data"]["dataset"]
        pieces, downloaded = [], 0
        with fs.open(url, "rb", block_size=65536, cache_type="none") as remote:
            pf = pq.ParquetFile(remote)
            metadata = pf.metadata
            columns = ["numerai_ticker", "date", "data_type", "target_jupiter_20", "target_jupiter_60", *features]
            print(f"{filename}: source={remote.size / 2**30:.3f} GiB, rows={metadata.num_rows}, projecting {len(features)} features", flush=True)
            for group in range(pf.num_row_groups):
                frame, size = projected_group(fs, url, remote, metadata, group, columns)
                downloaded += size
                if split == "train":
                    week = ((pd.to_datetime(frame.date) - pd.Timestamp("2003-01-03")).dt.days // 7)
                    frame = frame.loc[week % args.train_date_step == 0].copy()
                frame = frame.loc[frame.data_type == split].copy()
                frame["_hash"] = pd.util.hash_pandas_object(frame[["numerai_ticker", "date"]], index=False).to_numpy()
                frame = frame.sort_values(["date", "_hash"]).groupby("date", sort=False).head(args.rows_per_date).drop(columns="_hash")
                pieces.append(frame)
                print(f"  group {group + 1}/{pf.num_row_groups}: retained={len(frame):,}, projected network={downloaded / 2**20:.1f} MiB", flush=True)
            source_info = {"file": filename, "source_bytes": remote.size, "source_rows": metadata.num_rows,
                           "row_groups": pf.num_row_groups, "projected_chunk_bytes": downloaded}
        sample = pd.concat(pieces, ignore_index=True)
        sample["id"] = sample.date + ":" + sample.numerai_ticker
        sample["era"] = ((pd.to_datetime(sample.date) - pd.Timestamp("2003-01-03")).dt.days // 7 + 1).astype("int32")
        if sample.id.duplicated().any():
            raise ValueError("Duplicate ticker/date keys in sample")
        sample.to_parquet(destination, index=False, compression="zstd")
        source_info.update(sample_rows=len(sample), sample_dates=sample.date.nunique(),
                           first_date=sample.date.min(), last_date=sample.date.max(),
                           saved_bytes=destination.stat().st_size,
                           sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
        manifest["source_files"].append(source_info)
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(json.dumps(source_info), flush=True)
    for split in ("train", "validation"):
        filename = f"v6.0/{split}_benchmark_models.parquet"
        url = napi.raw_query(query, {"filename": filename, "round": round_num})["data"]["dataset"]
        with fs.open(url, "rb", block_size=65536, cache_type="none") as remote:
            source_bytes = remote.size
            frame = pq.ParquetFile(remote).read().to_pandas()
        sample_keys = pd.read_parquet(args.output_dir / f"{split}.parquet", columns=["id", "era", "date", "numerai_ticker"])
        aligned = sample_keys.merge(frame, on=["date", "numerai_ticker"], how="inner", validate="one_to_one")
        aligned.to_parquet(args.output_dir / f"{split}_benchmark.parquet", index=False, compression="zstd")
        manifest["source_files"].append({"file": filename, "source_bytes": source_bytes,
                                         "matched_sample_rows": len(aligned), "benchmark": "lgbm_jupiter_60"})
        print(f"{filename}: aligned {len(aligned):,} sampled keys", flush=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
