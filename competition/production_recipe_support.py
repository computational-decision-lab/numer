"""Exact support and bounded-memory matrices for a 1,024/date diagnostic.

No model fitting, submission or production mutation is implemented here.
The original mature panel remains immutable. Missing fold0 columns are stored
in a separate key-checked panel and joined by ID without adopting join order.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition import full_support_recipe_diagnostic as p0

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "storage/experiments/old_k512_refit_shadow_20261112/training_panel_attempt2.parquet"
SAMPLE = ROOT / "storage/datasets/v6.0/prepared/production_fit_sample.parquet"
RAW_TRAIN = ROOT / "storage/datasets/v6.0/train.parquet"
RAW_VALIDATION = ROOT / "storage/datasets/v6.0/validation.parquet"
P0_DIR = ROOT / "local_research/full_support_recipe_20261112"
TARGET = "target_jupiter_60"
KEY_COLUMNS = ["id", "date", "numerai_ticker", "era", TARGET]
SOURCE_HASHES = {
    "panel": "ce0f385e2abc5a88af0a3193d5c01c0ddea8185e82d1e52f7c767e1d462e3664",
    "sample": "f5af7c41431bda8d48d948695cc89df3fd3fdd8bcea5b3ee2283ad508edd75f5",
    "train": "58c1667a07323b072a12dca1924ec90a6c0adfe2c1100cd2b052930c3ed6f4ce",
    "validation": "f213c392fdd079691b4aedffcac0b0c9daaa631d986aa708a16e07774ba755c9",
}
FOLD_BOUNDS = {0: (822, 836, 939), 1: (926, 940, 1096)}
EXPECTED_COUNTS = {0: (841728, 106496), 1: (948224, 160768)}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def normalize_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate values before normalizing pandas string storage types."""
    required = {"id", "date", "numerai_ticker", TARGET}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError("empty support or missing key/target columns")
    result = frame.copy()
    for name in ("id", "date", "numerai_ticker"):
        if result[name].isna().any() or not result[name].map(
                lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{name} must contain nonempty strings")
        result[name] = result[name].astype(object)
    dates = pd.to_datetime(result.date, format="%Y-%m-%d", errors="raise")
    if not dates.dt.strftime("%Y-%m-%d").eq(result.date).all():
        raise ValueError("date values must be canonical YYYY-MM-DD strings")
    offsets = (dates - pd.Timestamp("2003-01-03")).dt.days
    if (offsets < 0).any() or (offsets % 7).ne(0).any():
        raise ValueError("keys are outside the expected weekly grid")
    eras = (offsets // 7 + 1).astype("int64")
    if "era" in result and not np.array_equal(result.era.to_numpy(), eras.to_numpy()):
        raise ValueError("era does not match the date grid")
    result["era"] = eras
    if result.id.duplicated().any() or not result.id.eq(result.date + ":" + result.numerai_ticker).all():
        raise ValueError("duplicate ID or inconsistent date/ticker ID")
    target = result[TARGET].to_numpy(dtype=np.float64)
    if not np.isfinite(target).all() or ((target < 0) | (target > 1)).any():
        raise ValueError("targets must be finite mature values in [0, 1]")
    return result[KEY_COLUMNS].reset_index(drop=True)


def load_parent_keys(*, panel_path: Path = PANEL, sample_path: Path = SAMPLE,
                     verify_hashes: bool = True) -> pd.DataFrame:
    """Use panel physical order and require exact frozen parent membership."""
    if verify_hashes:
        for role, path in (("panel", panel_path), ("sample", sample_path)):
            if sha256_file(path) != SOURCE_HASHES[role]:
                raise ValueError(f"frozen {role} source hash changed")
    panel = normalize_keys(pd.read_parquet(panel_path,
        columns=["id", "date", "numerai_ticker", TARGET], use_threads=False))
    sample = normalize_keys(pd.read_parquet(sample_path, columns=KEY_COLUMNS, use_threads=False))
    if len(panel) != len(sample):
        raise ValueError("mature panel and sample row counts differ")
    aligned = sample.set_index("id").reindex(panel.id)
    if aligned.isna().any().any():
        raise ValueError("mature panel and frozen sample membership differ")
    for column in KEY_COLUMNS[1:]:
        if not np.array_equal(panel[column].to_numpy(), aligned[column].to_numpy()):
            raise ValueError(f"mature panel and sample {column} differ")
    if verify_hashes:
        counts = panel.groupby("era").size()
        if len(panel) != 1260544 or counts.index.tolist() != list(range(1, 1232)) or not counts.eq(1024).all():
            raise ValueError("mature parent support differs from 1,231 weekly 1,024-row dates")
    return panel


def select_fold_support(parent: pd.DataFrame, *, fold: int,
                        validation_dates: list[str], selection_era_max: int,
                        rows_per_date: int = 1024) -> dict[str, Any]:
    """Expand training to every parent week through the fixed as-of cutoff."""
    parent = normalize_keys(parent)
    train_end, valid_start, valid_end = FOLD_BOUNDS[fold]
    expected_dates = [(pd.Timestamp("2003-01-03") + pd.Timedelta(weeks=era - 1)).strftime("%Y-%m-%d")
                      for era in range(valid_start, valid_end + 1)]
    if sorted(set(validation_dates)) != expected_dates:
        raise ValueError("legacy validation date support changed")
    if selection_era_max > train_end or selection_era_max + 13 >= valid_start:
        raise ValueError("feature selection violates chronological cutoff/embargo")
    train = parent.loc[parent.era.le(train_end)].reset_index(drop=True)
    valid = parent.loc[parent.date.isin(expected_dates)].reset_index(drop=True)
    for frame, eras, label in ((train, list(range(1, train_end + 1)), "train"),
                               (valid, list(range(valid_start, valid_end + 1)), "validation")):
        counts = frame.groupby("era").size()
        if counts.index.tolist() != eras or not counts.eq(rows_per_date).all():
            raise ValueError(f"{label} does not have exact weekly support and rows per date")
    if train.era.max() + 13 >= valid.era.min() or set(train.id).intersection(valid.id):
        raise ValueError("training and validation overlap or violate embargo")
    return {"train_keys": train, "validation_keys": valid, "contract": {
        "fold": fold, "train_rows": len(train), "validation_rows": len(valid),
        "train_dates": int(train.date.nunique()), "validation_dates": int(valid.date.nunique()),
        "train_era_min": 1, "train_era_max": train_end,
        "validation_era_min": valid_start, "validation_era_max": valid_end,
        "selection_era_max": selection_era_max, "embargo_eras": 13,
        "rows_per_date": rows_per_date,
        "train_first_date": str(train.date.min()), "train_last_date": str(train.date.max()),
        "validation_first_date": str(valid.date.min()), "validation_last_date": str(valid.date.max()),
        "train_ordered_ids_sha256": p0.ordered_ids_hash(train.id),
        "validation_ordered_ids_sha256": p0.ordered_ids_hash(valid.id),
        "row_order": "mature panel source physical order; no additional sampling",
        "fold0_cutoff_note": "fold0 dense model training ends at era822; frozen feature selection ends at era821",
    }}


def prepare_fold_support(fold: int, *, panel_path: Path = PANEL,
                         sample_path: Path = SAMPLE, p0_dir: Path = P0_DIR,
                         verify_hashes: bool = True) -> dict[str, Any]:
    parent = load_parent_keys(panel_path=panel_path, sample_path=sample_path, verify_hashes=verify_hashes)
    manifest_path = p0_dir / "frozen" / f"p0_fold{fold}_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    unsigned = dict(manifest)
    declared = unsigned.pop("manifest_sha256", None)
    if p0.canonical_hash(unsigned) != declared or manifest.get("fold") != fold or manifest.get("target") != TARGET:
        raise ValueError("frozen P0 fold feature manifest changed")
    features = [item["feature"] for item in manifest["selected_features"]]
    if len(features) != 512 or len(set(features)) != 512 or manifest.get("feature_count") != 512:
        raise ValueError("frozen fold requires 512 unique ordered features")
    valid_path = p0_dir / "frozen" / f"fold{fold}_validation_keys.parquet"
    old_valid = pd.read_parquet(valid_path, columns=["date"], use_threads=False)
    result = select_fold_support(parent, fold=fold, validation_dates=old_valid.date.unique().tolist(),
                                 selection_era_max=int(manifest["selection_era_max"]))
    if (len(result["train_keys"]), len(result["validation_keys"])) != EXPECTED_COUNTS[fold]:
        raise ValueError("frozen production fold counts changed")
    result["features"] = features
    result["contract"].update({"feature_count": 512,
        "feature_order_sha256": p0.ordered_ids_hash(features),
        "feature_manifest_sha256": declared, "feature_manifest_file_sha256": sha256_file(manifest_path),
        "legacy_validation_keys_sha256": sha256_file(valid_path),
        "panel_sha256": sha256_file(panel_path), "sample_sha256": sha256_file(sample_path),
        "period_status": "consumed_development_diagnostic", "selection_eligible": False,
        "production_promotion": False, "submission_performed": False})
    return result


def _write_extra_features(output_path: Path, *, keys: pd.DataFrame,
                          features: list[str], source_paths: list[Path],
                          source_hashes: dict[str, str]) -> dict[str, Any]:
    """Materialize a small source projection on exact support; preserve partials."""
    output_path = Path(output_path)
    sidecar = output_path.with_suffix(output_path.suffix + ".manifest.json")
    partial = output_path.with_suffix(output_path.suffix + ".partial")
    if any(path.exists() for path in (output_path, sidecar, partial)):
        raise FileExistsError("refusing to overwrite an existing extra-feature panel/attempt")
    keys = normalize_keys(keys)
    if not features or len(set(features)) != len(features):
        raise ValueError("extra features must be a nonempty unique ordered list")
    index = pd.Index(keys.id)
    expected = keys.set_index("id")
    seen = np.zeros(len(keys), dtype=bool)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    ordered_ids: list[str] = []
    try:
        for source_path in source_paths:
            reader = pq.ParquetFile(source_path)
            for feature in features:
                if reader.schema_arrow.field(feature).type not in (pa.int8(), pa.float32()):
                    raise ValueError("extra feature must retain its native int8/float32 type")
            columns = ["date", "numerai_ticker", TARGET, *features]
            for batch in reader.iter_batches(columns=columns, batch_size=8192, use_threads=False):
                frame = batch.to_pandas()
                if frame[["date", "numerai_ticker"]].isna().any().any():
                    raise ValueError("raw source keys contain nulls")
                frame["id"] = frame.date.astype(str) + ":" + frame.numerai_ticker.astype(str)
                positions = index.get_indexer(frame.id)
                keep = positions >= 0
                if not keep.any():
                    continue
                frame = frame.loc[keep].copy()
                positions = positions[keep]
                normalized = normalize_keys(frame)
                if seen[positions].any() or len(set(positions.tolist())) != len(positions):
                    raise ValueError("duplicate matched raw keys")
                aligned = expected.loc[normalized.id]
                for column in KEY_COLUMNS[1:]:
                    if not np.array_equal(normalized[column].to_numpy(), aligned[column].to_numpy()):
                        raise ValueError(f"raw source support/target mismatch: {column}")
                if np.isinf(frame[features].to_numpy(dtype=np.float32)).any():
                    raise ValueError("extra features contain infinity")
                seen[positions] = True
                ordered_ids.extend(normalized.id.tolist())
                table = pa.Table.from_pandas(frame[["id", "date", "numerai_ticker", TARGET, *features]], preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
                writer.write_table(table)
        if not seen.all() or writer is None:
            raise ValueError(f"extra feature source coverage incomplete: {int(seen.sum())}/{len(keys)}")
        if ordered_ids != keys.id.tolist():
            raise ValueError("extra-feature raw physical order differs from mature panel")
    finally:
        if writer is not None:
            writer.close()
    for path, digest in source_hashes.items():
        if sha256_file(path) != digest:
            raise ValueError("raw source changed during extra-feature materialization")
    payload = {"version": "production-recipe-extra-features-v1", "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(), "rows": len(keys),
        "dates": int(keys.date.nunique()), "first_date": str(keys.date.min()), "last_date": str(keys.date.max()),
        "feature_names": features, "feature_count": len(features),
        "feature_order_sha256": p0.ordered_ids_hash(features),
        "ordered_ids_sha256": p0.ordered_ids_hash(keys.id), "source_hashes": source_hashes,
        "output_sha256": sha256_file(partial), "target": TARGET,
        "selection_eligible": False, "production_promotion": False, "submission_performed": False,
        "native_nan_preserved": True}
    partial.rename(output_path)
    _write_json(sidecar, payload)
    return payload


def materialize_missing_feature_panel(output_path: Path, *, panel_path: Path = PANEL,
        sample_path: Path = SAMPLE, train_path: Path = RAW_TRAIN,
        validation_path: Path = RAW_VALIDATION, p0_dir: Path = P0_DIR,
        max_era: int = 1096) -> dict[str, Any]:
    if max_era != 1096:
        raise ValueError("only the frozen consumed development cutoff1096 is permitted")
    parent = load_parent_keys(panel_path=panel_path, sample_path=sample_path)
    available = set(pq.ParquetFile(panel_path).schema_arrow.names)
    features: list[str] = []
    for fold in (0, 1):
        manifest = json.loads((p0_dir / "frozen" / f"p0_fold{fold}_manifest.json").read_text())
        unsigned = dict(manifest)
        digest = unsigned.pop("manifest_sha256", None)
        if digest != p0.canonical_hash(unsigned) or manifest.get("fold") != fold:
            raise ValueError("frozen feature manifest changed")
        for item in manifest["selected_features"]:
            if item["feature"] not in available and item["feature"] not in features:
                features.append(item["feature"])
    if len(features) != 46:
        raise ValueError("expected exactly46 missing fold0 features")
    sources = {str(Path(path).resolve()): SOURCE_HASHES[role]
               for role, path in (("train", train_path), ("validation", validation_path))}
    for path, digest in sources.items():
        if sha256_file(path) != digest:
            raise ValueError("frozen raw source hash mismatch")
    return _write_extra_features(output_path, keys=parent.loc[parent.era.le(max_era)],
                                features=features, source_paths=[train_path, validation_path],
                                source_hashes=sources)


def load_feature_matrix(keys: pd.DataFrame, features: list[str], *, panel_path: Path = PANEL,
                        extra_path: Path | None = None, batch_size: int = 8192) -> np.ndarray:
    """One F-contiguous float32 matrix; every cell checked against frozen IDs."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be positive")
    keys = normalize_keys(keys)
    if not features or len(set(features)) != len(features):
        raise ValueError("features must be nonempty and unique")
    panel_names = set(pq.ParquetFile(panel_path).schema_arrow.names)
    missing = [feature for feature in features if feature not in panel_names]
    if missing and extra_path is None:
        raise ValueError("missing feature columns require the immutable extra panel")
    inputs = [(Path(panel_path), [f for f in features if f in panel_names])]
    if missing:
        sidecar = Path(extra_path).with_suffix(Path(extra_path).suffix + ".manifest.json")
        metadata = json.loads(sidecar.read_text())
        if metadata.get("status") != "complete" or metadata.get("output_sha256") != sha256_file(extra_path):
            raise ValueError("extra feature panel hash/sidecar mismatch")
        if not set(missing).issubset(metadata.get("feature_names", [])):
            raise ValueError("extra feature panel misses requested features")
        inputs.append((Path(extra_path), missing))
    matrix = np.empty((len(keys), len(features)), dtype=np.float32, order="F")
    index = pd.Index(keys.id)
    destination_columns = {name: position for position, name in enumerate(features)}
    for path, names in inputs:
        if not names:
            continue
        seen = np.zeros(len(keys), dtype=bool)
        reader = pq.ParquetFile(path)
        for feature in names:
            if reader.schema_arrow.field(feature).type not in (pa.int8(), pa.float32()):
                raise ValueError("native input dtype must be int8/float32")
        for batch in reader.iter_batches(columns=["id", "date", "numerai_ticker", TARGET, *names],
                                         batch_size=batch_size, use_threads=False):
            frame = batch.to_pandas()
            positions = index.get_indexer(frame.id)
            keep = positions >= 0
            if not keep.any():
                continue
            frame, positions = frame.loc[keep], positions[keep]
            normalized = normalize_keys(frame)
            if seen[positions].any() or len(set(positions.tolist())) != len(positions):
                raise ValueError("duplicate source row on requested matrix support")
            expected = keys.iloc[positions]
            for column in KEY_COLUMNS:
                if not np.array_equal(normalized[column].to_numpy(), expected[column].to_numpy()):
                    raise ValueError(f"matrix key/target mismatch: {column}")
            seen[positions] = True
            for name in names:
                values = frame[name].to_numpy(dtype=np.float32)
                if np.isinf(values).any():
                    raise ValueError("infinite feature value")
                matrix[positions, destination_columns[name]] = values
        if not seen.all():
            raise ValueError("matrix input does not cover all frozen requested keys")
    return matrix
