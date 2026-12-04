"""Immutable point-in-time feature snapshots with explicit lineage.

The store keeps wide feature values separate from a long-form lineage table.
Every feature used by a research or production run must be named in lineage,
carry a source hash and calculation version, and be available strictly before
the prediction date.  This module is a storage and governance boundary; it
does not infer missing SEC mappings or claim Classic-wide coverage.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

import pandas as pd


PIT_STORE_SCHEMA_VERSION = "pit-feature-store-v1"
KEY_COLUMNS = ("numerai_ticker", "date")
LINEAGE_COLUMNS = (
    "feature_id",
    "feature_name",
    "feature_family",
    "source",
    "feature_version",
    "source_hash",
    "calculation_version",
    "knowledge_cutoff",
)
FRAME_METADATA_COLUMNS = {
    "numerai_ticker",
    "date",
    "available_at",
    "prediction_timestamp",
    "source_snapshot_hash",
}
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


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


def _hash(value: object, name: str) -> str:
    text = _text(value, name).lower()
    if not _SHA256_RE.fullmatch(text):
        raise ValueError(f"{name} must be a 64-character SHA-256 hex digest")
    return text


def _utc_series(series: pd.Series, name: str) -> pd.Series:
    result = pd.to_datetime(series, format="mixed", errors="raise", utc=True)
    if result.isna().any():
        raise ValueError(f"{name} contains null values")
    return result


def validate_lineage_frame(lineage: pd.DataFrame) -> pd.DataFrame:
    """Validate and canonicalize one long-form feature lineage table."""
    if not isinstance(lineage, pd.DataFrame) or lineage.empty:
        raise ValueError("lineage must be a nonempty pandas DataFrame")
    missing = [column for column in LINEAGE_COLUMNS if column not in lineage.columns]
    if missing:
        raise ValueError(f"lineage missing required columns: {missing}")
    result = lineage.loc[:, list(LINEAGE_COLUMNS)].copy()
    for column in LINEAGE_COLUMNS:
        if column == "source_hash":
            result[column] = result[column].map(lambda value: _hash(value, column))
        elif column == "knowledge_cutoff":
            result[column] = _utc_series(result[column], column)
        else:
            result[column] = result[column].map(lambda value, name=column: _text(value, name))
    if result["feature_id"].duplicated().any():
        raise ValueError("lineage contains duplicate feature_id values")
    if result["feature_name"].duplicated().any():
        raise ValueError("lineage contains duplicate feature_name values")
    return result.sort_values("feature_name", kind="mergesort").reset_index(drop=True)


def _feature_columns(frame: pd.DataFrame, feature_columns: Sequence[str] | None) -> list[str]:
    if feature_columns is None:
        columns = [column for column in frame.columns if column not in FRAME_METADATA_COLUMNS]
    else:
        columns = [str(column) for column in feature_columns]
    if not columns:
        raise ValueError("at least one feature column is required")
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"feature frame missing declared columns: {missing}")
    if len(set(columns)) != len(columns):
        raise ValueError("feature_columns contains duplicates")
    return columns


def validate_feature_frame(
    frame: pd.DataFrame,
    lineage: pd.DataFrame,
    *,
    feature_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Validate a wide feature frame against its lineage table.

    ``available_at`` is compared with the prediction timestamp.  If the input
    has no explicit ``prediction_timestamp`` column, the UTC midnight of
    ``date`` is used, matching the Unity/SEC contract's
    ``available_at < prediction_date`` rule.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("feature frame must be a nonempty pandas DataFrame")
    missing = [column for column in (*KEY_COLUMNS, "available_at") if column not in frame.columns]
    if missing:
        raise ValueError(f"feature frame missing required columns: {missing}")
    result = frame.copy()
    result["date"] = _utc_series(result["date"], "date")
    result["available_at"] = _utc_series(result["available_at"], "available_at")
    if "prediction_timestamp" in result.columns:
        prediction_time = _utc_series(result["prediction_timestamp"], "prediction_timestamp")
    else:
        prediction_time = result["date"].dt.normalize()
    if result[list(KEY_COLUMNS)].isna().any().any():
        raise ValueError("feature frame contains null key values")
    result["numerai_ticker"] = result["numerai_ticker"].map(lambda value: _text(value, "numerai_ticker"))
    if result.duplicated(list(KEY_COLUMNS)).any():
        duplicate = result.loc[result.duplicated(list(KEY_COLUMNS), keep=False), list(KEY_COLUMNS)].head(3)
        raise ValueError(f"feature frame contains duplicate keys: {duplicate.to_dict(orient='records')}")
    if (result["available_at"] >= prediction_time).any():
        sample = result.loc[result["available_at"] >= prediction_time, ["numerai_ticker", "date", "available_at"]].iloc[0]
        raise ValueError(
            "feature frame contains future or same-timestamp information "
            f"for {sample['numerai_ticker']} on {sample['date'].date().isoformat()}"
        )
    canonical_lineage = validate_lineage_frame(lineage)
    if canonical_lineage["knowledge_cutoff"].max() >= prediction_time.min():
        raise ValueError("lineage knowledge_cutoff must be earlier than every prediction timestamp")
    columns = _feature_columns(result, feature_columns)
    known = set(canonical_lineage["feature_name"])
    missing_lineage = sorted(set(columns).difference(known))
    if missing_lineage:
        raise ValueError(f"features missing lineage records: {missing_lineage}")
    return (
        result.sort_values(list(KEY_COLUMNS), kind="mergesort").reset_index(drop=True),
        canonical_lineage,
        columns,
    )


def read_feature_store(
    output_path: str | Path,
    *,
    require_selection_eligible: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read and fully verify a stored feature snapshot.

    Verification covers the manifest, both file hashes, row/date/ticker counts,
    declared feature names and the same strict point-in-time rule used during
    writing.  It intentionally does not infer universe coverage or promote a
    research snapshot.
    """
    output = Path(output_path)
    lineage_path = output.with_suffix(output.suffix + ".lineage.parquet")
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    for path in (output, lineage_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != PIT_STORE_SCHEMA_VERSION:
        raise ValueError(f"unsupported PIT feature-store schema: {manifest.get('schema_version')}")
    if manifest.get("sha256") != sha256_file(output):
        raise ValueError(f"feature store hash does not match manifest: {output}")
    if manifest.get("lineage_sha256") != sha256_file(lineage_path):
        raise ValueError(f"lineage hash does not match manifest: {lineage_path}")
    selection_eligible = bool(manifest.get("selection_eligible", False))
    if require_selection_eligible is not None and selection_eligible != require_selection_eligible:
        raise ValueError("feature-store selection_eligible flag does not match the requested policy")
    frame = pd.read_parquet(output)
    lineage = pd.read_parquet(lineage_path)
    validated, canonical_lineage, columns = validate_feature_frame(
        frame,
        lineage,
        feature_columns=manifest.get("feature_columns"),
    )
    if len(validated) != manifest.get("rows"):
        raise ValueError("feature-store row count does not match manifest")
    if int(validated["date"].nunique()) != manifest.get("dates"):
        raise ValueError("feature-store date count does not match manifest")
    if int(validated["numerai_ticker"].nunique()) != manifest.get("tickers"):
        raise ValueError("feature-store ticker count does not match manifest")
    if columns != list(manifest.get("feature_columns") or []):
        raise ValueError("feature-store feature columns do not match manifest")
    if len(canonical_lineage) != manifest.get("feature_count"):
        raise ValueError("feature-store lineage count does not match manifest")
    return validated, canonical_lineage, manifest


def write_feature_store(
    frame: pd.DataFrame,
    lineage: pd.DataFrame,
    output_path: str | Path,
    *,
    source_snapshot_hash: str,
    feature_columns: Sequence[str] | None = None,
    overwrite: bool = False,
    governance_status: str = "research_only",
    selection_eligible: bool = False,
    provenance_note: str | None = None,
) -> dict[str, Any]:
    """Write an overwrite-protected feature snapshot and lineage sidecar."""
    output = Path(output_path)
    lineage_path = output.with_suffix(output.suffix + ".lineage.parquet")
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if not overwrite and any(path.exists() for path in (output, lineage_path, manifest_path)):
        raise FileExistsError(f"refusing to overwrite PIT feature store: {output}")
    snapshot_hash = _hash(source_snapshot_hash, "source_snapshot_hash")
    validated, canonical_lineage, columns = validate_feature_frame(
        frame, lineage, feature_columns=feature_columns
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    partials = [
        output.with_suffix(output.suffix + ".partial"),
        lineage_path.with_suffix(lineage_path.suffix + ".partial"),
        manifest_path.with_suffix(manifest_path.suffix + ".partial"),
    ]
    if any(path.exists() for path in partials):
        raise FileExistsError(f"refusing to overwrite partial PIT feature store: {output}")
    validated.to_parquet(partials[0], index=False)
    canonical_lineage.to_parquet(partials[1], index=False)
    manifest = {
        "schema_version": PIT_STORE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "path": str(output),
        "lineage_path": str(lineage_path),
        "sha256": sha256_file(partials[0]),
        "lineage_sha256": sha256_file(partials[1]),
        "rows": int(len(validated)),
        "dates": int(validated["date"].nunique()),
        "tickers": int(validated["numerai_ticker"].nunique()),
        "feature_columns": columns,
        "feature_count": len(columns),
        "source_snapshot_hash": snapshot_hash,
        "point_in_time_rule": "available_at < prediction_timestamp_or_date_midnight",
        "available_at_min": validated["available_at"].min().isoformat(),
        "available_at_max": validated["available_at"].max().isoformat(),
        "selection_eligible": bool(selection_eligible),
        "governance_status": str(governance_status),
        "provenance_note": provenance_note,
        "immutable_inputs": True,
    }
    partials[2].write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    partials[0].replace(output)
    partials[1].replace(lineage_path)
    partials[2].replace(manifest_path)
    manifest["sha256"] = sha256_file(output)
    manifest["lineage_sha256"] = sha256_file(lineage_path)
    # The hashes are unchanged by the rename; rewrite the final manifest with
    # the canonical output hashes rather than the temporary-path hashes.
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write", "verify"), nargs="?", default="write")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--lineage", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-snapshot-hash", required=True)
    parser.add_argument("--feature-columns", nargs="*", default=None)
    parser.add_argument("--governance-status", default="research_only")
    parser.add_argument("--selection-eligible", action="store_true")
    parser.add_argument("--provenance-note", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "verify":
        _, _, manifest = read_feature_store(args.output)
        print(json.dumps({"path": str(args.output), "schema_version": manifest["schema_version"], "verified": True}, ensure_ascii=False))
        return 0
    if args.input is None or args.lineage is None:
        parser.error("write requires --input and --lineage")
    manifest = write_feature_store(
        pd.read_parquet(args.input),
        pd.read_parquet(args.lineage),
        args.output,
        source_snapshot_hash=args.source_snapshot_hash,
        feature_columns=args.feature_columns,
        overwrite=args.overwrite,
        governance_status=args.governance_status,
        selection_eligible=args.selection_eligible,
        provenance_note=args.provenance_note,
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
