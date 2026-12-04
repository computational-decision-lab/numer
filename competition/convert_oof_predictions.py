"""Convert legacy ``id/era`` prediction artifacts into the audited OOF store.

The research runners predate :mod:`competition.oof_store` and write compact
prediction files with an ``id`` and ``era``.  This adapter joins those files to
the exact development benchmark support to recover the canonical date and
ticker keys, verifies targets against the prepared source panel, and writes
immutable diagnostic stores.  The default governance status is deliberately
selection-ineligible because the source period is already consumed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from competition.oof_store import sha256_file, write_oof_store


TARGET = "target_jupiter_60"
BENCHMARK = "lgbm_jupiter_60"
DATASET_VERSION = "v6.0"
DEFAULT_EXPERIMENT_ID = "multi_horizon_alpha_v1_20261107"


@dataclass(frozen=True)
class PredictionSpec:
    model_id: str
    input_path: str
    experiment_id: str
    feature_schema_source: str


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _schema_hash(source: str | Path, *, model_id: str) -> str:
    source = Path(source)
    payload = {
        "model_id": model_id,
        "schema_source": str(source.resolve()),
        "schema_sha256": sha256_file(source) if source.is_file() else str(source),
    }
    return _canonical_hash(payload)


@lru_cache(maxsize=8)
def _read_target_table(source_path: str, target_col: str) -> pd.Series:
    source = pd.read_parquet(source_path, columns=["id", target_col])
    if source["id"].duplicated().any():
        raise ValueError(f"target source contains duplicate ids: {source_path}")
    source = source.set_index("id")[target_col]
    values = pd.to_numeric(source, errors="raise").astype("float64")
    if not np.isfinite(values.to_numpy()).all() or not values.between(0, 1).all():
        raise ValueError("target source contains nonfinite or out-of-range targets")
    return values


def _read_targets(source_path: str | Path, ids: pd.Index, target_col: str) -> pd.Series:
    source = _read_target_table(str(Path(source_path).resolve()), target_col)
    missing = ids.difference(source.index)
    if len(missing):
        raise ValueError(f"target source is missing {len(missing)} prediction ids")
    return source.loc[ids]


@lru_cache(maxsize=8)
def _read_benchmark_table(benchmark_path: str, benchmark_col: str) -> pd.DataFrame:
    benchmark = pd.read_parquet(
        benchmark_path,
        columns=["id", "era", "date", "numerai_ticker", benchmark_col],
    )
    if benchmark["id"].duplicated().any():
        raise ValueError("benchmark contains duplicate ids")
    return benchmark


def convert_prediction_file(
    spec: PredictionSpec,
    *,
    benchmark_path: str | Path,
    target_source_path: str | Path | None,
    output_path: str | Path,
    maturity_cutoff: str | pd.Timestamp,
    data_snapshot_hash: str,
    target_col: str = TARGET,
    benchmark_col: str = BENCHMARK,
    dataset_version: str = DATASET_VERSION,
    governance_status: str = "consumed_development_2019_2023",
    selection_eligible: bool = False,
    overwrite: bool = False,
) -> dict[str, object]:
    """Convert one legacy prediction file and write one audited store."""
    prediction_path = Path(spec.input_path)
    predictions = pd.read_parquet(prediction_path)
    required = {"id", "era", target_col, "prediction", "cv_fold"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"{prediction_path} missing columns: {missing}")
    if predictions.empty or predictions["id"].duplicated().any():
        raise ValueError(f"{prediction_path} is empty or has duplicate ids")
    if not np.isfinite(pd.to_numeric(predictions["prediction"], errors="raise")).all():
        raise ValueError(f"{prediction_path} has nonfinite predictions")

    benchmark = _read_benchmark_table(str(Path(benchmark_path).resolve()), benchmark_col)
    if benchmark["id"].isin(predictions["id"]).sum() != len(predictions):
        missing_count = int((~predictions["id"].isin(benchmark["id"])).sum())
        raise ValueError(f"benchmark does not cover all predictions; missing={missing_count}")
    aligned = predictions.merge(benchmark, on="id", how="left", validate="one_to_one", suffixes=("", "_benchmark"))
    if aligned[["era_benchmark", "date", "numerai_ticker", benchmark_col]].isna().any().any():
        raise ValueError(f"benchmark alignment has missing values for {prediction_path}")
    if not np.array_equal(aligned["era"].astype(str), aligned["era_benchmark"].astype(str)):
        raise ValueError(f"era mismatch between prediction and benchmark: {prediction_path}")

    targets = pd.to_numeric(aligned[target_col], errors="raise").astype("float64")
    if not np.isfinite(targets.to_numpy()).all() or not targets.between(0, 1).all():
        raise ValueError(f"{prediction_path} has nonfinite or out-of-range targets")
    if target_source_path is not None:
        source_targets = _read_targets(target_source_path, pd.Index(aligned["id"]), target_col)
        if not np.allclose(targets.to_numpy(), source_targets.to_numpy(), rtol=0, atol=0):
            raise ValueError(f"prediction targets disagree with target source: {prediction_path}")

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(aligned["date"], format="mixed", errors="raise", utc=True),
            "numerai_ticker": aligned["numerai_ticker"].astype(str),
            "era": pd.to_numeric(aligned["era"], errors="raise").astype("int64"),
            "model_id": spec.model_id,
            "model_version": f"legacy-{sha256_file(prediction_path)[:16]}",
            "alpha_id": f"alpha_{spec.model_id}",
            "experiment_id": spec.experiment_id,
            "validation_fold": aligned["cv_fold"].map(lambda value: f"fold_{int(value)}"),
            "prediction": pd.to_numeric(aligned["prediction"], errors="raise").astype("float64"),
            "target": targets,
            "target_name": target_col,
            "dataset_version": dataset_version,
            "data_snapshot_hash": data_snapshot_hash,
            "feature_schema_hash": _schema_hash(spec.feature_schema_source, model_id=spec.model_id),
            "benchmark_prediction": pd.to_numeric(aligned[benchmark_col], errors="raise").astype("float64"),
        }
    )
    if frame.duplicated(["date", "numerai_ticker", "model_id", "model_version"]).any():
        raise ValueError(f"canonical OOF keys are duplicated: {prediction_path}")
    manifest = write_oof_store(
        frame,
        output_path,
        maturity_cutoff=maturity_cutoff,
        governance_status=governance_status,
        selection_eligible=selection_eligible,
        overwrite=overwrite,
        provenance_note=(
            "Converted from a legacy cross-fitted prediction artifact. "
            "Dates overlap consumed 2019-2023 development and remain diagnostic only."
        ),
    )
    manifest["source_prediction"] = {
        "path": str(prediction_path.resolve()),
        "sha256": sha256_file(prediction_path),
        "rows": int(len(predictions)),
        "legacy_columns": list(predictions.columns),
    }
    manifest_path = Path(output_path).with_suffix(Path(output_path).suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def default_specs(root: str | Path = ".") -> list[PredictionSpec]:
    root = Path(root)
    lgbm_dir = root / "storage/experiments/multi_horizon_alpha_v1_20261107"
    ridge_dir = lgbm_dir / "ridge_model_comparison_v1"
    market_dir = lgbm_dir / "market_state_v1"
    lgbm_names = [
        "raw_control",
        "hist_rank_4w",
        "hist_rank_13w",
        "hist_rank_26w",
        "hist_rank_52w",
        "hist_rank_104w",
        "hist_rank_4w_plus_13w",
        "hist_rank_13w_plus_26w",
        "hist_rank_26w_plus_52w",
        "hist_rank_52w_plus_104w",
    ]
    specs = [
        PredictionSpec(
            model_id=f"lgbm_{name}",
            input_path=str(lgbm_dir / "predictions" / f"{name}.parquet"),
            experiment_id=DEFAULT_EXPERIMENT_ID,
            feature_schema_source=str(
                root / "storage/datasets/v6.0/features.json"
                if name == "raw_control"
                else lgbm_dir / "configs" / f"{name}.json"
            ),
        )
        for name in lgbm_names
    ]
    ridge_names = ["ridge_raw_control", "ridge_hist_rank_4w_plus_13w", "ridge_hist_rank_13w_plus_26w", "ridge_hist_rank_26w_plus_52w", "ridge_hist_rank_52w_plus_104w"]
    specs.extend(
        PredictionSpec(
            model_id=name,
            input_path=str(ridge_dir / "predictions" / f"{name}.parquet"),
            experiment_id="ridge_model_comparison_v1",
            feature_schema_source=str(ridge_dir / "configs" / f"{name}.json"),
        )
        for name in ridge_names
    )
    for name in ("market_breadth", "market_correlation", "market_dispersion", "market_drift"):
        specs.append(
            PredictionSpec(
                model_id=name,
                input_path=str(market_dir / "predictions" / f"{name}.parquet"),
                experiment_id="market_state_v1",
                feature_schema_source=str(market_dir / "configs" / f"{name}.json"),
            )
        )
    return specs


def _parse_spec(raw: str) -> PredictionSpec:
    parts = raw.split("=", 1)
    if len(parts) != 2:
        raise ValueError(f"spec must be MODEL_ID=PATH: {raw}")
    model_id, path = (part.strip() for part in parts)
    if not model_id or not path:
        raise ValueError(f"spec must be MODEL_ID=PATH: {raw}")
    return PredictionSpec(model_id, path, DEFAULT_EXPERIMENT_ID, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--target-source", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-snapshot-hash", required=True)
    parser.add_argument("--maturity-cutoff", required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--spec", action="append", default=None, help="MODEL_ID=PATH; repeat to override defaults")
    parser.add_argument("--models", nargs="*", default=None, help="subset of default model ids; useful for bounded batches")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.spec:
        specs = [_parse_spec(raw) for raw in args.spec]
    else:
        specs = default_specs(args.root)
        if args.models:
            requested = set(args.models)
            specs = [spec for spec in specs if spec.model_id in requested]
            missing = requested.difference(spec.model_id for spec in specs)
            if missing:
                raise ValueError(f"unknown default model ids: {sorted(missing)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for spec in specs:
        input_path = Path(spec.input_path)
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
        output_path = args.output_dir / f"{spec.model_id}.parquet"
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(f"refusing to overwrite {output_path}; pass --overwrite explicitly")
        records.append(
            convert_prediction_file(
                spec,
                benchmark_path=args.benchmark,
                target_source_path=args.target_source,
                output_path=output_path,
                maturity_cutoff=args.maturity_cutoff,
                data_snapshot_hash=args.data_snapshot_hash,
                overwrite=args.overwrite,
            )
        )
    summary = {
        "conversion_version": "oof-conversion-v1",
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "governance_status": "consumed_development_2019_2023",
        "selection_eligible": False,
        "target": TARGET,
        "dataset_version": DATASET_VERSION,
        "benchmark": str(args.benchmark.resolve()),
        "target_source": str(args.target_source.resolve()) if args.target_source else None,
        "data_snapshot_hash": args.data_snapshot_hash,
        "maturity_cutoff": (
            pd.Timestamp(args.maturity_cutoff).tz_localize("UTC").isoformat()
            if pd.Timestamp(args.maturity_cutoff).tzinfo is None
            else pd.Timestamp(args.maturity_cutoff).tz_convert("UTC").isoformat()
        ),
        "stores": [
            {
                "model_id": spec.model_id,
                "input_path": str(Path(spec.input_path).resolve()),
                "output_path": str((args.output_dir / f"{spec.model_id}.parquet").resolve()),
                "rows": record["rows"],
                "dates": record["dates"],
                "tickers": record["tickers"],
                "sha256": record["sha256"],
            }
            for spec, record in zip(specs, records)
        ],
        "note": "Diagnostic stores reproduce consumed development OOF; they are not fresh evidence and cannot authorize promotion.",
    }
    (args.output_dir / "conversion_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "stores": len(records), "rows_each": records[0]["rows"] if records else 0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
