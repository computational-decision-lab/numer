"""Refit a fixed feature-family Challenger for read-only shadow evaluation.

The feature choice and LightGBM recipe are frozen from a consumed-period
diagnostic. This module refits that recipe on the existing per-date sampled
mature-label keys through 2026-07-31. It never uploads or submits predictions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.portable_predict import export_lgbm, save_bundle


ROOT = Path(__file__).resolve().parents[1]
FEATURE_MANIFEST = ROOT / "local_research/feature_family_full_confirmation_20261109/feature_manifest.json"
TRAINING_SAMPLE = ROOT / "storage/datasets/v6.0/prepared/production_fit_sample.parquet"
TRAIN_SOURCE = ROOT / "storage/datasets/v6.0/train.parquet"
VALIDATION_SOURCE = ROOT / "storage/datasets/v6.0/validation.parquet"
TRAINING_CONFIG = ROOT / "local_research/feature_family_full_confirmation_20261109/configs/all_minus_constitution_full.json"
TARGET = "target_jupiter_60"
MATURITY_CUTOFF = "2026-07-31"
CANDIDATE = "all_minus_constitution_full"
VERSION = "feature-family-shadow-challenger-v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_payload(path: str | Path = FEATURE_MANIFEST) -> tuple[list[str], dict[str, Any]]:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("group_removed") != "constitution":
        raise ValueError("feature manifest is not the all-minus-constitution candidate")
    selected = [str(value) for value in payload.get("selected_features", [])]
    declared_hash = hashlib.sha256(
        json.dumps(selected, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("candidate feature list must be nonempty and unique")
    if declared_hash != payload.get("selected_features_sha256"):
        raise ValueError("candidate feature-list hash does not match its manifest")
    features = [feature for feature in selected if feature != "feature_country"]
    if len(features) != 688 or "feature_country" in features:
        raise ValueError(f"expected 688 numeric candidate features, found {len(features)}")
    return features, payload


def _source_id(date_values: pd.Series, ticker_values: pd.Series) -> pd.Series:
    return date_values.astype(str) + ":" + ticker_values.astype(str)


def materialize_training_panel(
    *,
    output_path: str | Path,
    sample_path: str | Path = TRAINING_SAMPLE,
    train_path: str | Path = TRAIN_SOURCE,
    validation_path: str | Path = VALIDATION_SOURCE,
    feature_manifest_path: str | Path = FEATURE_MANIFEST,
    maturity_cutoff: str = MATURITY_CUTOFF,
) -> dict[str, Any]:
    """Join the fixed mature sample keys to all 688 candidate raw features."""
    output = Path(output_path)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing panel: {output}")
    cutoff = pd.Timestamp(maturity_cutoff).date().isoformat()
    features, feature_payload = _feature_payload(feature_manifest_path)
    sample_file = Path(sample_path)
    sample = pd.read_parquet(
        sample_file,
        columns=["id", "date", "numerai_ticker", "data_type", TARGET],
    )
    sample["date"] = pd.to_datetime(sample["date"], errors="raise").dt.strftime("%Y-%m-%d")
    if sample.empty or sample["id"].isna().any() or sample["id"].duplicated().any():
        raise ValueError("mature training sample keys must be nonempty and unique")
    if (sample["date"] > cutoff).any():
        raise ValueError("mature training sample includes dates beyond the cutoff")
    if not np.isfinite(sample[TARGET].to_numpy(dtype=float)).all():
        raise ValueError("mature training sample contains nonfinite target values")
    if not sample[TARGET].between(0, 1).all():
        raise ValueError("mature training sample targets must lie in [0, 1]")
    expected_id = _source_id(sample["date"], sample["numerai_ticker"])
    if not expected_id.equals(sample["id"].astype(str)):
        raise ValueError("mature sample IDs do not match date:ticker keys")

    sample_ids = set(sample["id"].astype(str))
    sample_types = dict(zip(sample["id"].astype(str), sample["data_type"].astype(str), strict=True))
    sample_targets = dict(zip(sample["id"].astype(str), sample[TARGET].astype(float), strict=True))
    seen: set[str] = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    writer: pq.ParquetWriter | None = None
    rows_written = 0
    date_min: str | None = None
    date_max: str | None = None
    sources = [(Path(train_path), "train"), (Path(validation_path), "validation")]
    try:
        for source_path, source_type in sources:
            parquet = pq.ParquetFile(source_path)
            required = {"date", "numerai_ticker", "data_type", TARGET, *features}
            missing = sorted(required.difference(parquet.schema.names))
            if missing:
                raise ValueError(f"{source_path} misses required columns: {missing[:10]}")
            source_columns = ["date", "numerai_ticker", "data_type", TARGET, *features]
            for row_group in range(parquet.num_row_groups):
                keys = parquet.read_row_group(
                    row_group,
                    columns=["date", "numerai_ticker", "data_type"],
                ).to_pandas()
                dates = pd.to_datetime(keys["date"], errors="raise").dt.strftime("%Y-%m-%d")
                ids = _source_id(dates, keys["numerai_ticker"])
                type_match = keys["data_type"].astype(str).eq(source_type)
                date_match = dates.le(cutoff)
                wanted = ids.isin(sample_ids) & type_match & date_match
                positions = np.flatnonzero(wanted.to_numpy())
                if not len(positions):
                    continue
                selected_ids = ids.iloc[positions].astype(str).tolist()
                duplicate = seen.intersection(selected_ids)
                if duplicate:
                    raise ValueError(f"duplicate training source key: {next(iter(duplicate))}")
                for item in selected_ids:
                    if sample_types[item] != source_type:
                        raise ValueError(f"sample/source split mismatch for {item}")
                table = parquet.read_row_group(row_group, columns=source_columns)
                selected = table.take(pa.array(positions, type=pa.int64())).to_pandas()
                source_targets = selected[TARGET].to_numpy(dtype=float)
                sample_target_values = np.asarray([sample_targets[item] for item in selected_ids], dtype=float)
                if not np.allclose(source_targets, sample_target_values, rtol=0, atol=1e-7):
                    raise ValueError("raw source target differs from the mature sample target")
                selected["id"] = selected_ids
                selected["date"] = pd.to_datetime(selected["date"], errors="raise").dt.strftime("%Y-%m-%d")
                selected = selected[["id", "date", "numerai_ticker", TARGET, *features]]
                table_out = pa.Table.from_pandas(selected, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(partial, table_out.schema, compression="zstd")
                elif not table_out.schema.equals(writer.schema, check_metadata=False):
                    raise ValueError("training panel schema changed between source row groups")
                writer.write_table(table_out)
                seen.update(selected_ids)
                rows_written += len(selected)
                this_min, this_max = selected["date"].min(), selected["date"].max()
                date_min = this_min if date_min is None else min(date_min, this_min)
                date_max = this_max if date_max is None else max(date_max, this_max)
                del keys, selected, table, table_out
        if writer is None:
            raise ValueError("no mature sample keys matched the raw sources")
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
        raise ValueError(
            f"training sample coverage mismatch: matched {rows_written}/{len(sample)}; "
            f"unmatched examples={sorted(missing_ids)[:5]}"
        )
    partial.replace(output)
    payload = {
        "version": "feature-family-training-panel-v1",
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": CANDIDATE,
        "target": TARGET,
        "data_version": "v6.0",
        "maturity_cutoff": cutoff,
        "rows": rows_written,
        "first_date": date_min,
        "last_date": date_max,
        "feature_count": len(features),
        "feature_names": features,
        "feature_names_sha256": hashlib.sha256(
            json.dumps(features, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "selected_manifest_sha256": feature_payload["selected_features_sha256"],
        "selected_manifest_path": str(Path(feature_manifest_path).resolve()),
        "selected_manifest_file_sha256": sha256_file(feature_manifest_path),
        "sample_path": str(sample_file.resolve()),
        "sample_sha256": sha256_file(sample_file),
        "sources": {str(path.resolve()): sha256_file(path) for path, _ in sources},
        "output_path": str(output.resolve()),
        "output_sha256": sha256_file(output),
        "sampling": "pre-existing target-independent 1,024 securities/date production sample keys",
        "selection_eligible": False,
        "production_authorized": False,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def fit_shadow_bundle(
    *,
    output_dir: str | Path,
    training_panel: str | Path,
    feature_manifest_path: str | Path = FEATURE_MANIFEST,
    config_path: str | Path = TRAINING_CONFIG,
) -> dict[str, Any]:
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output directory: {output}")
    features, _ = _feature_payload(feature_manifest_path)
    panel_path = Path(training_panel)
    panel_manifest_path = panel_path.with_suffix(panel_path.suffix + ".manifest.json")
    panel_manifest = json.loads(panel_manifest_path.read_text(encoding="utf-8"))
    if panel_manifest.get("candidate") != CANDIDATE or panel_manifest.get("feature_names") != features:
        raise ValueError("training panel feature contract differs from frozen candidate")
    if panel_manifest.get("last_date", "9999") > MATURITY_CUTOFF:
        raise ValueError("training panel exceeds the mature-label cutoff")
    frame = pd.read_parquet(panel_path)
    if frame.empty or frame["id"].duplicated().any():
        raise ValueError("training panel must be nonempty with unique IDs")
    if frame["date"].max() > MATURITY_CUTOFF:
        raise ValueError("training panel contains labels beyond the maturity cutoff")
    labels = frame[TARGET].to_numpy(dtype=np.float64)
    if not np.isfinite(labels).all() or ((labels < 0) | (labels > 1)).any():
        raise ValueError("training panel labels must be finite and in [0, 1]")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    params = config["model"]["params"]
    try:
        import lightgbm as lgb
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("lightgbm is required to fit the shadow challenger") from exc
    model = lgb.LGBMRegressor(**params)
    started = datetime.now(timezone.utc)
    model.fit(frame[features], labels)
    component = export_lgbm(model, features)
    metadata = {
        "version": VERSION,
        "created_utc": started.isoformat(),
        "status": "SHADOW_ONLY",
        "production_authorized": False,
        "submission_performed": False,
        "candidate": CANDIDATE,
        "input_contract": "raw_feature_subset_v1",
        "target": TARGET,
        "data_version": "v6.0",
        "maturity_cutoff": MATURITY_CUTOFF,
        "training_panel": str(panel_path.resolve()),
        "training_panel_sha256": sha256_file(panel_path),
        "training_panel_manifest_sha256": sha256_file(panel_manifest_path),
        "training_rows": int(len(frame)),
        "training_first_date": str(frame["date"].min()),
        "training_last_date": str(frame["date"].max()),
        "feature_count": len(features),
        "feature_names": features,
        "feature_names_sha256": hashlib.sha256(
            json.dumps(features, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "selected_feature_manifest": str(Path(feature_manifest_path).resolve()),
        "selected_feature_manifest_sha256": sha256_file(feature_manifest_path),
        "training_config": str(Path(config_path).resolve()),
        "training_config_sha256": sha256_file(config_path),
        "model_params": params,
        "selection_evidence": "consumed development confirmation; prospective shadow only",
        "champion_unchanged": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    bundle_dir = output / "inference_bundle"
    save_bundle([component], [1.0], bundle_dir, metadata=metadata)
    metadata["bundle_manifest"] = str((bundle_dir / "bundle.json").resolve())
    metadata["bundle_sha256"] = sha256_file(bundle_dir / "bundle.json")
    metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (output / "shadow_challenger.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    materialize = subparsers.add_parser("materialize")
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--sample", type=Path, default=TRAINING_SAMPLE)
    materialize.add_argument("--train", type=Path, default=TRAIN_SOURCE)
    materialize.add_argument("--validation", type=Path, default=VALIDATION_SOURCE)
    materialize.add_argument("--feature-manifest", type=Path, default=FEATURE_MANIFEST)
    materialize.add_argument("--maturity-cutoff", default=MATURITY_CUTOFF)
    fit = subparsers.add_parser("fit")
    fit.add_argument("--training-panel", type=Path, required=True)
    fit.add_argument("--output-dir", type=Path, required=True)
    fit.add_argument("--feature-manifest", type=Path, default=FEATURE_MANIFEST)
    fit.add_argument("--config", type=Path, default=TRAINING_CONFIG)
    args = parser.parse_args(argv)
    if args.command == "materialize":
        payload = materialize_training_panel(
            output_path=args.output,
            sample_path=args.sample,
            train_path=args.train,
            validation_path=args.validation,
            feature_manifest_path=args.feature_manifest,
            maturity_cutoff=args.maturity_cutoff,
        )
        print(json.dumps({key: payload[key] for key in ("output_path", "rows", "first_date", "last_date", "feature_count", "output_sha256")}, ensure_ascii=False))
    else:
        payload = fit_shadow_bundle(
            output_dir=args.output_dir,
            training_panel=args.training_panel,
            feature_manifest_path=args.feature_manifest,
            config_path=args.config,
        )
        print(json.dumps({key: payload[key] for key in ("candidate", "status", "training_rows", "training_last_date", "bundle_sha256")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
