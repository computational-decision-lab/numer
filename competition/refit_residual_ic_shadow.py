"""Build and fit a sampled full-mature residual-IC Challenger for shadow use.

The feature recipe must come from the full-mature fold-local selector. Training
uses a deterministic per-date ID-hash subset of the existing target-independent
sample, then exports a portable SHADOW_ONLY bundle. It cannot upload or submit
predictions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition.fold_local_residual_ic_selection import BASE_PARAMS
from competition.deterministic_sampling import (
    DEFAULT_SAMPLING_SEED,
    HASH_SAMPLING_VERSION,
    normalize_sampling_dates,
    select_per_date_hash_keys,
    selected_ids_sha256,
)
from competition.portable_predict import export_lgbm, make_predict, save_bundle


DEFAULT_MANIFEST = ROOT / "local_research/full_mature_residual_ic_selection_20261109/manifests/final_mature_k512.json"
DEFAULT_SAMPLE = ROOT / "storage/datasets/v6.0/prepared/production_fit_sample.parquet"
DEFAULT_TRAIN = ROOT / "storage/datasets/v6.0/train.parquet"
DEFAULT_VALIDATION = ROOT / "storage/datasets/v6.0/validation.parquet"
DEFAULT_FEATURES = ROOT / "example-scripts/numerai/v6.0/features.json"
TARGET = "target_jupiter_60"
CUTOFF = "2026-07-31"
VERSION = "full-mature-residual-ic-shadow-v2"
LOW_MEMORY_PARAMS = {
    **BASE_PARAMS,
    "n_estimators": 120,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 250,
    "max_bin": 63,
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_frozen_recipe(
    manifest_path: str | Path,
    features_path: str | Path = DEFAULT_FEATURES,
) -> tuple[dict[str, Any], list[str]]:
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    content = dict(payload)
    declared_manifest_hash = content.pop("manifest_sha256", None)
    if not declared_manifest_hash or canonical_sha256(content) != declared_manifest_hash:
        raise ValueError("full-mature feature manifest hash mismatch")
    if payload.get("status") != "SHADOW_ONLY":
        raise ValueError("feature recipe is not marked SHADOW_ONLY")
    if payload.get("selection_eligible") is not False or payload.get("production_promotion") is not False:
        raise ValueError("feature recipe has an invalid promotion status")
    if payload.get("submission_performed") is not False or payload.get("stake_performed") is not False:
        raise ValueError("feature recipe contains an invalid submission status")
    if payload.get("fit_end_date") != CUTOFF:
        raise ValueError("feature recipe maturity cutoff must be 2026-07-31")
    features = [str(value) for value in payload.get("feature_order", [])]
    if len(features) != int(payload.get("feature_count", -1)) or len(features) != 512 or len(features) != len(set(features)):
        raise ValueError("expected a unique ordered K=512 feature list")
    feature_hash = hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest()
    if feature_hash != payload.get("feature_sha256"):
        raise ValueError("ordered feature-list hash mismatch")
    metadata = json.loads(Path(features_path).read_text(encoding="utf-8"))
    allowed = set(metadata.get("feature_sets", {}).get("all", [])) - {"feature_country"}
    if not set(features).issubset(allowed):
        raise ValueError("feature recipe contains unknown or nonnumeric Unity features")
    contract = payload.get("input_contract") or {}
    expected_features_hash = payload.get("features_json_sha256") or contract.get("features_json_sha256")
    if expected_features_hash != sha256_file(features_path):
        raise ValueError("feature metadata hash differs from the selection recipe")
    return payload, features


def materialize_training_panel(
    *,
    output_path: str | Path,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    sample_path: str | Path = DEFAULT_SAMPLE,
    train_path: str | Path = DEFAULT_TRAIN,
    validation_path: str | Path = DEFAULT_VALIDATION,
    features_path: str | Path = DEFAULT_FEATURES,
) -> dict[str, Any]:
    """Join frozen sample keys to 512 raw features in bounded row-group reads."""
    output = Path(output_path).resolve()
    sidecar = output.with_suffix(output.suffix + ".manifest.json")
    partial = output.with_suffix(output.suffix + ".partial")
    if output.exists() or sidecar.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite existing training panel: {output}")
    recipe, features = load_frozen_recipe(manifest_path, features_path)
    sample_file = Path(sample_path)
    sample = pd.read_parquet(
        sample_file,
        columns=["id", "date", "numerai_ticker", "data_type", TARGET],
    )
    sample["date"] = pd.to_datetime(sample["date"], errors="raise").dt.strftime("%Y-%m-%d")
    if sample.empty or sample["id"].isna().any() or sample["id"].duplicated().any():
        raise ValueError("training sample must have unique, nonempty IDs")
    if sample["date"].gt(CUTOFF).any():
        raise ValueError("training sample contains dates beyond the mature cutoff")
    if not np.isfinite(sample[TARGET].to_numpy(dtype=np.float64)).all() or not sample[TARGET].between(0, 1).all():
        raise ValueError("training sample contains invalid or immature target values")
    expected_id = sample["date"].astype(str) + ":" + sample["numerai_ticker"].astype(str)
    if not expected_id.equals(sample["id"].astype(str)):
        raise ValueError("sample IDs do not match date:ticker keys")

    sample_ids = set(sample["id"].astype(str))
    sample_split = dict(zip(sample["id"].astype(str), sample["data_type"].astype(str), strict=True))
    sample_target = dict(zip(sample["id"].astype(str), sample[TARGET].astype(float), strict=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    seen: set[str] = set()
    rows_written = 0
    dates: list[str] = []
    sources = [(Path(train_path), "train"), (Path(validation_path), "validation")]
    try:
        for source_path, expected_split in sources:
            parquet = pq.ParquetFile(source_path)
            required = {"date", "numerai_ticker", "data_type", TARGET, *features}
            missing = sorted(required.difference(parquet.schema.names))
            if missing:
                raise ValueError(f"{source_path} misses required columns: {missing[:10]}")
            for row_group in range(parquet.num_row_groups):
                key_table = parquet.read_row_group(
                    row_group, columns=["date", "numerai_ticker", "data_type"]
                )
                keys = key_table.to_pandas()
                dates_in_group = pd.to_datetime(keys["date"], errors="raise").dt.strftime("%Y-%m-%d")
                ids = dates_in_group + ":" + keys["numerai_ticker"].astype(str)
                wanted = (
                    ids.isin(sample_ids)
                    & keys["data_type"].astype(str).eq(expected_split)
                    & dates_in_group.le(CUTOFF)
                )
                positions = np.flatnonzero(wanted.to_numpy())
                if not len(positions):
                    continue
                selected_ids = ids.iloc[positions].astype(str).tolist()
                if seen.intersection(selected_ids):
                    raise ValueError("raw data contains duplicate sampled IDs")
                if any(sample_split[item] != expected_split for item in selected_ids):
                    raise ValueError("sample/raw train-validation split mismatch")
                table = parquet.read_row_group(
                    row_group,
                    columns=["date", "numerai_ticker", TARGET, *features],
                ).take(pa.array(positions, type=pa.int64()))
                selected = table.to_pandas()
                targets = selected[TARGET].to_numpy(dtype=np.float64)
                expected_targets = np.fromiter((sample_target[item] for item in selected_ids), dtype=np.float64)
                if not np.isfinite(targets).all() or not np.allclose(targets, expected_targets, rtol=0, atol=1e-7):
                    raise ValueError("raw target differs from the mature sample target")
                selected.insert(0, "id", selected_ids)
                selected["date"] = pd.to_datetime(selected["date"], errors="raise").dt.strftime("%Y-%m-%d")
                selected = selected[["id", "date", "numerai_ticker", TARGET, *features]]
                out_table = pa.Table.from_pandas(selected, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(partial, out_table.schema, compression="zstd")
                elif not out_table.schema.equals(writer.schema, check_metadata=False):
                    raise ValueError("training panel schema changed between source row groups")
                writer.write_table(out_table)
                seen.update(selected_ids)
                rows_written += len(selected)
                dates.extend(selected["date"].drop_duplicates().astype(str).tolist())
                del key_table, keys, table, selected, out_table
        if writer is None:
            raise ValueError("no sample keys matched the raw mature feature sources")
    except Exception:
        if writer is not None:
            writer.close()
        partial.unlink(missing_ok=True)
        raise
    else:
        writer.close()

    missing_ids = sample_ids.difference(seen)
    if missing_ids or rows_written != len(sample):
        partial.unlink(missing_ok=True)
        raise ValueError(f"sample support mismatch: matched {rows_written}/{len(sample)}; unmatched={sorted(missing_ids)[:5]}")
    partial.replace(output)
    payload = {
        "version": "residual-ic-training-panel-v1",
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": "residual_ic_k512_full_mature",
        "target": TARGET,
        "data_version": "v6.0",
        "maturity_cutoff": CUTOFF,
        "rows": rows_written,
        "dates": len(set(dates)),
        "first_date": min(dates),
        "last_date": max(dates),
        "feature_count": len(features),
        "feature_names": features,
        "feature_sha256": hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest(),
        "selection_manifest": str(Path(manifest_path).resolve()),
        "selection_manifest_sha256": sha256_file(manifest_path),
        "selection_manifest_contract_sha256": recipe["manifest_sha256"],
        "sample_path": str(sample_file.resolve()),
        "sample_sha256": sha256_file(sample_file),
        "sources": {str(path.resolve()): sha256_file(path) for path, _ in sources},
        "training_sampling": "existing target-independent 1,024 securities per date sample; not the full 6.97M-row universe",
        "selection_eligible": False,
        "production_authorized": False,
        "submission_performed": False,
        "output_path": str(output),
        "output_sha256": sha256_file(output),
    }
    sidecar.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load_hash_sampled_panel(
    panel_path: str | Path,
    *,
    features: list[str],
    rows_per_date: int = 256,
    sampling_seed: int = DEFAULT_SAMPLING_SEED,
    batch_size: int = 8192,
    selection_manifest_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Verify keys/hash first, then materialize only selected rows in batches.

    Features are read in bounded Arrow batches and filtered before conversion
    to pandas. The key-only pass defines selection independently of targets;
    the second pass still checks every panel label, including unselected rows.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not features or len(features) != len(set(features)):
        raise ValueError("features must be a nonempty unique list")
    panel_file = Path(panel_path)
    sidecar = panel_file.with_suffix(panel_file.suffix + ".manifest.json")
    contract = json.loads(sidecar.read_text(encoding="utf-8"))
    sidecar_hash = sha256_file(sidecar)
    if contract.get("status") != "complete" or contract.get("target") != TARGET or contract.get("data_version") != "v6.0":
        raise ValueError("training panel status, target or data-version contract mismatch")
    if contract.get("feature_names") != features or contract.get("feature_count") != len(features) or contract.get("maturity_cutoff") != CUTOFF:
        raise ValueError("training panel feature or maturity contract mismatch")
    feature_hash = hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest()
    if contract.get("feature_sha256") != feature_hash:
        raise ValueError("training panel feature hash mismatch")
    if selection_manifest_path is not None and contract.get("selection_manifest_sha256") != sha256_file(selection_manifest_path):
        raise ValueError("training panel was built from a different frozen recipe")
    initial_stat = panel_file.stat()
    panel_hash = sha256_file(panel_file)
    if not contract.get("output_sha256") or panel_hash != contract["output_sha256"]:
        raise ValueError("training panel file hash mismatch")
    parquet = pq.ParquetFile(panel_file)
    required = {"id", "date", "numerai_ticker", TARGET, *features}
    if not required.issubset(parquet.schema_arrow.names):
        raise ValueError("training panel is missing required keys, labels or features")
    if parquet.metadata.num_rows != contract.get("rows"):
        raise ValueError("training panel row count differs from sidecar")

    key_columns = ["id", "date", "numerai_ticker"]
    keys = pd.concat(
        [batch.to_pandas() for batch in parquet.iter_batches(batch_size=batch_size, columns=key_columns)],
        ignore_index=True,
    ) if parquet.metadata.num_rows else pd.DataFrame(columns=key_columns)
    # The sampler validates all IDs/dates before selecting any rows.
    selection = select_per_date_hash_keys(keys, rows_per_date, sampling_seed)
    keys["date"] = normalize_sampling_dates(keys["date"])
    if keys["numerai_ticker"].isna().any() or not keys["numerai_ticker"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("training panel ticker keys must be non-null, nonempty strings")
    if not keys["id"].eq(keys["date"] + ":" + keys["numerai_ticker"]).all():
        raise ValueError("training panel IDs do not match date:ticker keys")
    if keys["date"].max() > CUTOFF:
        raise ValueError("training panel exceeds mature target cutoff")
    actual_support = (len(keys), keys["date"].nunique(), keys["date"].min(), keys["date"].max())
    declared_support = (contract.get("rows"), contract.get("dates"), contract.get("first_date"), contract.get("last_date"))
    if actual_support != declared_support:
        raise ValueError("training panel row/date support differs from sidecar")
    expected_counts = keys.groupby("date").size().clip(upper=rows_per_date)
    if not selection.groupby("date").size().equals(expected_counts):
        raise ValueError("sample count or date coverage mismatch")

    wanted_ids = set(selection["id"])
    selected_chunks = []
    offset = 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["id", TARGET, *features]):
        batch_ids = batch.column("id").to_pandas()
        if batch_ids.tolist() != keys["id"].iloc[offset:offset + len(batch)].tolist():
            raise ValueError("training panel keys changed between selection and feature loading")
        offset += len(batch)
        labels = batch.column(TARGET).to_numpy(zero_copy_only=False).astype(np.float64)
        if not np.isfinite(labels).all() or ((labels < 0) | (labels > 1)).any():
            raise ValueError("training panel labels are invalid")
        positions = np.flatnonzero(batch_ids.isin(wanted_ids).to_numpy())
        if len(positions):
            selected_chunks.append(batch.take(pa.array(positions, type=pa.int64())).to_pandas())
    if offset != len(keys) or not selected_chunks:
        raise ValueError("training panel row count changed or no sampled rows were loaded")
    values = pd.concat(selected_chunks, ignore_index=True)
    if len(values) != len(selection) or values["id"].duplicated().any() or set(values["id"]) != wanted_ids:
        raise ValueError("loaded sample key/count mismatch")
    selected_keys = keys.set_index("id").loc[selection["id"]].reset_index()
    values = values.set_index("id").loc[selection["id"]].reset_index(drop=True)
    frame = pd.concat([selected_keys, values], axis=1)
    final_stat = panel_file.stat()
    if (initial_stat.st_dev, initial_stat.st_ino, initial_stat.st_size, initial_stat.st_mtime_ns) != (final_stat.st_dev, final_stat.st_ino, final_stat.st_size, final_stat.st_mtime_ns) or sha256_file(sidecar) != sidecar_hash:
        raise ValueError("training panel or sidecar changed while loading")
    sampling = {
        "sampling_version": HASH_SAMPLING_VERSION,
        "sampling_seed": int(sampling_seed),
        "selected_ids_sha256": selected_ids_sha256(selection),
        "selected_rows": len(frame),
        "selected_dates": int(frame["date"].nunique()),
        "rows_per_date": int(rows_per_date),
        "source_rows": len(keys),
        "panel_sha256": panel_hash,
        "panel_manifest_sha256": sidecar_hash,
        "row_order": "date ascending, SHA256 ascending, id ascending",
        "label_independent": True,
        "all_panel_labels_validated": True,
        "feature_read_batch_size": batch_size,
    }
    return frame, contract, sampling


def fit_shadow_bundle(
    *,
    panel_path: str | Path,
    output_dir: str | Path,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    features_path: str | Path = DEFAULT_FEATURES,
    rows_per_date: int = 256,
    sampling_seed: int = DEFAULT_SAMPLING_SEED,
    batch_size: int = 8192,
) -> dict[str, Any]:
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output directory: {output}")
    recipe, features = load_frozen_recipe(manifest_path, features_path)
    panel_file = Path(panel_path)
    frame, panel_contract, sampling = load_hash_sampled_panel(
        panel_file, features=features, rows_per_date=rows_per_date,
        sampling_seed=sampling_seed, batch_size=batch_size,
        selection_manifest_path=manifest_path,
    )
    import lightgbm as lgb

    params = dict(LOW_MEMORY_PARAMS)
    model = lgb.LGBMRegressor(**params)
    started = datetime.now(timezone.utc)
    labels = frame[TARGET].to_numpy(dtype=np.float32)
    model.fit(frame[features], labels)
    component = export_lgbm(model, features)
    metadata: dict[str, Any] = {
        "version": VERSION,
        "status": "SHADOW_ONLY",
        "production_authorized": False,
        "submission_performed": False,
        "stake_performed": False,
        "candidate": "residual_ic_k512_full_mature",
        "input_contract": "raw_feature_subset_v1",
        "target": TARGET,
        "data_version": "v6.0",
        "maturity_cutoff": CUTOFF,
        "training_panel": str(panel_file.resolve()),
        "training_panel_sha256": sampling["panel_sha256"],
        "training_panel_manifest_sha256": sampling["panel_manifest_sha256"],
        "training_rows": int(len(frame)),
        "training_rows_before_memory_cap": sampling["source_rows"],
        "rows_per_date_memory_cap": int(rows_per_date),
        "training_first_date": str(frame["date"].min()),
        "training_last_date": str(frame["date"].max()),
        "feature_count": len(features),
        "feature_names": features,
        "feature_names_sha256": hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest(),
        "selection_manifest": str(Path(manifest_path).resolve()),
        "selection_manifest_sha256": sha256_file(manifest_path),
        "selection_manifest_contract_sha256": recipe["manifest_sha256"],
        "model_params": params,
        "fit_started_utc": started.isoformat(),
        "selection_evidence": "consumed historical development; shadow-only candidate",
        "sampling": sampling,
        "sampling_version": sampling["sampling_version"],
        "sampling_seed": sampling["sampling_seed"],
        "selected_ids_sha256": sampling["selected_ids_sha256"],
        "source_panel_sampling": panel_contract["training_sampling"],
        "champion_unchanged": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    bundle_dir = output / "inference_bundle"
    save_bundle([component], [1.0], bundle_dir, metadata=metadata)
    predict = make_predict([component], [1.0])
    fixture = frame.loc[frame["date"].isin(sorted(frame["date"].unique())[-2:]), ["date", "numerai_ticker", *features]].copy()
    # Keep date/ticker in the index only. Duplicating the index levels as
    # columns makes Parquet restore a RangeIndex, which breaks clean hosted
    # parity checks even though the in-memory predictor output is correct.
    fixture = fixture.set_index(["date", "numerai_ticker"], drop=True)
    expected = predict(fixture, None)
    # Preserve the exact date/ticker MultiIndex used by the predictor. Numerai
    # requires prediction rows to stay aligned with the input index.
    fixture.to_parquet(output / "golden_features.parquet")
    expected.to_parquet(output / "golden_predictions.parquet")
    metadata["golden_rows"] = int(len(fixture))
    metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["bundle_manifest"] = str((bundle_dir / "bundle.json").resolve())
    metadata["bundle_sha256"] = sha256_file(bundle_dir / "bundle.json")
    (output / "shadow_challenger.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    materialize = sub.add_parser("materialize")
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    materialize.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    materialize.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    materialize.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    materialize.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    fit = sub.add_parser("fit")
    fit.add_argument("--panel", type=Path, required=True)
    fit.add_argument("--output-dir", type=Path, required=True)
    fit.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    fit.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    fit.add_argument("--rows-per-date", type=int, default=256)
    fit.add_argument("--sampling-seed", type=int, default=DEFAULT_SAMPLING_SEED)
    fit.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    if args.command == "materialize":
        result = materialize_training_panel(
            output_path=args.output,
            manifest_path=args.manifest,
            sample_path=args.sample,
            train_path=args.train,
            validation_path=args.validation,
            features_path=args.features,
        )
        print(json.dumps({key: result[key] for key in ("output_path", "rows", "dates", "feature_count", "output_sha256")}, ensure_ascii=False))
    else:
        result = fit_shadow_bundle(
            panel_path=args.panel,
            output_dir=args.output_dir,
            manifest_path=args.manifest,
            features_path=args.features,
            rows_per_date=args.rows_per_date,
            sampling_seed=args.sampling_seed,
            batch_size=args.batch_size,
        )
        print(json.dumps({key: result[key] for key in ("candidate", "status", "training_rows", "feature_count", "bundle_sha256")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
