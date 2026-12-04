"""Validated, overwrite-protected snapshots for cross-fitted Numerai predictions.

The store deliberately treats predictions as data products.  A row is valid
only when it identifies its date, security, model/version, experiment and data
snapshot.  This prevents a meta learner from silently consuming in-sample
predictions or mixing incompatible target contracts.  It does not calculate
official NMMC; scoring remains the responsibility of the central scoring
adapter once the official inputs are available.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


OOF_SCHEMA_VERSION = "oof-prediction-store-v1"
KEY_COLUMNS = ("date", "numerai_ticker", "model_id", "model_version")
REQUIRED_COLUMNS = (
    *KEY_COLUMNS,
    "experiment_id",
    "validation_fold",
    "prediction",
    "target_name",
    "dataset_version",
    "data_snapshot_hash",
    "feature_schema_hash",
)
OPTIONAL_COLUMNS = ("target", "benchmark_prediction", "prediction_available_at", "era", "alpha_id")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text(value: object, name: str) -> str:
    if value is None or pd.isna(value):
        raise ValueError(f"{name} contains null values")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{name} contains empty values")
    return text


def validate_oof_frame(frame: pd.DataFrame, *, require_target: bool = True) -> pd.DataFrame:
    """Validate and canonicalize one model's OOF prediction frame."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("OOF frame must be a nonempty pandas DataFrame")
    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"OOF frame missing required columns: {missing}")
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], format="mixed", errors="raise", utc=True)
    if result["date"].isna().any():
        raise ValueError("date contains null values")
    for column in (*KEY_COLUMNS[1:], "experiment_id", "target_name", "dataset_version", "data_snapshot_hash", "feature_schema_hash"):
        result[column] = result[column].map(lambda value, name=column: _text(value, name))
    if "alpha_id" in result:
        result["alpha_id"] = result["alpha_id"].map(lambda value: _text(value, "alpha_id"))
    result["validation_fold"] = result["validation_fold"].map(lambda value: _text(value, "validation_fold"))
    result["prediction"] = pd.to_numeric(result["prediction"], errors="raise").astype("float64")
    if not np.isfinite(result["prediction"].to_numpy()).all():
        raise ValueError("prediction must contain only finite values")
    if "target" in result:
        result["target"] = pd.to_numeric(result["target"], errors="coerce").astype("float64")
        if require_target and result["target"].isna().any():
            raise ValueError("target contains missing values in an evaluation OOF store")
        if result["target"].notna().any() and not result.loc[result["target"].notna(), "target"].between(0, 1).all():
            raise ValueError("target values must be in [0, 1]")
    elif require_target:
        raise ValueError("target is required for an evaluation OOF store")
    if "benchmark_prediction" in result:
        result["benchmark_prediction"] = pd.to_numeric(result["benchmark_prediction"], errors="raise").astype("float64")
        if not np.isfinite(result["benchmark_prediction"].to_numpy()).all():
            raise ValueError("benchmark_prediction must contain only finite values")
    if "era" in result:
        result["era"] = pd.to_numeric(result["era"], errors="raise").astype("int64")
        if result["era"].isna().any():
            raise ValueError("era contains missing values")
    if result.duplicated(list(KEY_COLUMNS)).any():
        duplicates = result.loc[result.duplicated(list(KEY_COLUMNS), keep=False), list(KEY_COLUMNS)]
        raise ValueError(f"duplicate OOF keys: {duplicates.head(3).to_dict(orient='records')}")
    return result.sort_values(list(KEY_COLUMNS), kind="mergesort").reset_index(drop=True)


def reject_consumed_periods(frame: pd.DataFrame, periods_path: str | Path) -> None:
    """Reject rows in periods marked consumed for model selection."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required to read consumed periods") from exc
    payload = yaml.safe_load(Path(periods_path).read_text(encoding="utf-8")) or {}
    for period in payload.get("periods", []):
        if period.get("status") not in {"consumed_for_development_and_selection", "revealed_locked_do_not_reuse"}:
            continue
        start = pd.Timestamp(period["start"], tz="UTC")
        end = pd.Timestamp(period["end"], tz="UTC")
        mask = frame["date"].between(start, end, inclusive="both")
        if mask.any():
            sample = frame.loc[mask, "date"].iloc[0].date().isoformat()
            raise ValueError(f"OOF rows overlap consumed period {period['id']} (example date {sample})")


def _normalize_maturity_cutoff(maturity_cutoff: str | pd.Timestamp) -> pd.Timestamp:
    cutoff = pd.Timestamp(maturity_cutoff)
    if cutoff.tzinfo is None:
        return cutoff.tz_localize("UTC")
    return cutoff.tz_convert("UTC")


def reject_unmatured_targets(frame: pd.DataFrame, maturity_cutoff: str | pd.Timestamp) -> None:
    """Reject prediction dates whose labels are not known to be mature.

    The cutoff is deliberately explicit rather than inferred from a nominal
    60-business-day horizon.  Numerai label availability can depend on the
    active round, data delay and the exact target contract, so callers must
    obtain the cutoff from a dated maturity audit or current round contract.
    """
    cutoff = _normalize_maturity_cutoff(maturity_cutoff)
    if frame["date"].gt(cutoff).any():
        sample = frame.loc[frame["date"].gt(cutoff), "date"].min().date().isoformat()
        raise ValueError(
            "OOF rows contain target dates after the explicit maturity cutoff "
            f"{cutoff.date().isoformat()} (example date {sample})"
        )


def write_oof_store(
    frame: pd.DataFrame,
    output_path: str | Path,
    *,
    periods_path: str | Path | None = None,
    maturity_cutoff: str | pd.Timestamp | None = None,
    require_target: bool = True,
    overwrite: bool = False,
    governance_status: str = "unclassified",
    selection_eligible: bool = False,
    provenance_note: str | None = None,
) -> dict:
    """Validate and persist one OOF snapshot plus manifest.

    Existing outputs are protected by default; replacing one requires the
    caller to opt in with ``overwrite=True``.
    """
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite OOF store: {output_path}")
    if require_target and maturity_cutoff is None:
        raise ValueError("evaluation OOF stores require an explicit target maturity cutoff")
    validated = validate_oof_frame(frame, require_target=require_target)
    if periods_path is not None:
        reject_consumed_periods(validated, periods_path)
    if maturity_cutoff is not None:
        reject_unmatured_targets(validated, maturity_cutoff)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validated.to_parquet(output_path, index=False)
    manifest = {
        "schema_version": OOF_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "path": str(output_path),
        "sha256": sha256_file(output_path),
        "rows": int(len(validated)),
        "dates": int(validated["date"].nunique()),
        "tickers": int(validated["numerai_ticker"].nunique()),
        "models": sorted(validated["model_id"].unique().tolist()),
        "model_versions": sorted(validated["model_version"].unique().tolist()),
        "target_names": sorted(validated["target_name"].unique().tolist()),
        "alpha_ids": sorted(validated["alpha_id"].unique().tolist()) if "alpha_id" in validated else [],
        "columns": list(validated.columns),
        "require_target": require_target,
        "consumed_periods_gate": str(periods_path) if periods_path else None,
        "target_maturity_cutoff": _normalize_maturity_cutoff(maturity_cutoff).isoformat() if maturity_cutoff is not None else None,
        "key": list(KEY_COLUMNS),
        "in_sample_predictions_allowed": False,
        "governance_status": str(governance_status),
        "selection_eligible": bool(selection_eligible),
        "provenance_note": provenance_note,
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def merge_oof_stores(paths: Sequence[str | Path], *, require_target: bool = True) -> pd.DataFrame:
    """Read audited model stores and reject key collisions or immature labels."""
    if not paths:
        raise ValueError("at least one OOF path is required")
    frames = []
    for raw_path in paths:
        path = Path(raw_path)
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        if not manifest_path.is_file():
            raise ValueError(f"OOF store manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != OOF_SCHEMA_VERSION:
            raise ValueError(f"unsupported OOF manifest schema: {manifest.get('schema_version')}")
        if bool(manifest.get("require_target")) != require_target:
            raise ValueError(f"OOF target requirement does not match manifest: {path}")
        if manifest.get("sha256") != sha256_file(path):
            raise ValueError(f"OOF store hash does not match manifest: {path}")
        frame = validate_oof_frame(pd.read_parquet(path), require_target=require_target)
        if require_target:
            cutoff = manifest.get("target_maturity_cutoff")
            if not cutoff:
                raise ValueError(f"OOF store manifest has no target maturity cutoff: {path}")
            reject_unmatured_targets(frame, cutoff)
        if len(frame) != manifest.get("rows"):
            raise ValueError(f"OOF row count does not match manifest: {path}")
        frames.append(frame)
    merged = pd.concat(frames, ignore_index=True)
    return validate_oof_frame(merged, require_target=require_target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--periods", type=Path, default=None)
    parser.add_argument(
        "--maturity-cutoff",
        default=None,
        help="UTC date through which target labels are explicitly mature; omit only for non-evaluation stores",
    )
    parser.add_argument("--allow-missing-target", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    frame = pd.read_parquet(args.input)
    manifest = write_oof_store(
        frame,
        args.output,
        periods_path=args.periods,
        maturity_cutoff=args.maturity_cutoff,
        require_target=not args.allow_missing_target,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
