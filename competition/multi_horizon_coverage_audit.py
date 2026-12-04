"""Audit causal history-rank coverage for a completed multi-horizon run.

The audit is deliberately separate from model scoring.  It verifies that the
rank-tile manifest is complete, that every tile has the exact sample support,
and that missing history is reported at both cell and row level for each input
horizon.  It never selects a candidate or changes a production model.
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


VERSION = "multi-horizon-coverage-audit-v1"
TARGET = "target_jupiter_60"
DEFAULT_HORIZONS = (4, 13, 26, 52, 104)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _key_digest(frame: pd.DataFrame, *, preserve_order: bool = False) -> str:
    required = {"numerai_ticker", "date"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"support frame is missing key columns: {missing}")
    keys = frame[["numerai_ticker", "date"]].copy()
    keys["numerai_ticker"] = keys["numerai_ticker"].astype("string")
    keys["date"] = pd.to_datetime(keys["date"], utc=True, errors="raise")
    if keys.duplicated().any():
        raise ValueError("support frame contains duplicate ticker/date keys")
    if not preserve_order:
        keys = keys.sort_values(["date", "numerai_ticker"], kind="mergesort").reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(keys, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _sample_keys(sample_path: Path) -> pd.DataFrame:
    sample = pd.read_parquet(sample_path, columns=["id", "date"])
    sample["date"] = pd.to_datetime(sample["date"], utc=True, errors="raise")
    sample["numerai_ticker"] = sample["id"].astype("string").str.split(":", n=1).str[1]
    if sample["numerai_ticker"].isna().any():
        raise ValueError("sample ids must contain a numerai_ticker after ':'")
    if sample["id"].duplicated().any():
        raise ValueError("sample contains duplicate ids")
    return sample[["id", "numerai_ticker", "date"]].sort_values(
        ["date", "numerai_ticker"], kind="mergesort"
    ).reset_index(drop=True)


def _rank_columns(tile: dict[str, Any], horizon: int) -> list[str]:
    columns = [str(column) for column in tile.get("generated_columns", [])]
    suffix = f"__hist_rank_{int(horizon)}w"
    return [column for column in columns if column.endswith(suffix)]


def _coverage_entry(
    *,
    horizon: int,
    valid_cells: int,
    total_cells: int,
    rows_with_any: int,
    rows_with_all: int,
    rows: int,
    feature_coverages: Sequence[float],
) -> dict[str, Any]:
    return {
        "horizon_weeks": int(horizon),
        "feature_count": int(len(feature_coverages)),
        "valid_cells": int(valid_cells),
        "total_cells": int(total_cells),
        "cell_coverage": float(valid_cells / total_cells) if total_cells else 0.0,
        "rows": int(rows),
        "rows_with_any_valid_rank": int(rows_with_any),
        "row_any_coverage": float(rows_with_any / rows) if rows else 0.0,
        "rows_with_all_valid_ranks": int(rows_with_all),
        "row_all_coverage": float(rows_with_all / rows) if rows else 0.0,
        "feature_coverage_min": float(np.min(feature_coverages)) if feature_coverages else 0.0,
        "feature_coverage_mean": float(np.mean(feature_coverages)) if feature_coverages else 0.0,
        "feature_coverage_median": float(np.median(feature_coverages)) if feature_coverages else 0.0,
        "feature_coverage_max": float(np.max(feature_coverages)) if feature_coverages else 0.0,
        "features_below_50pct": int(sum(value < 0.5 for value in feature_coverages)),
        "features_below_80pct": int(sum(value < 0.8 for value in feature_coverages)),
        "features_below_95pct": int(sum(value < 0.95 for value in feature_coverages)),
    }


def audit_coverage(
    *,
    tile_manifest_path: str | Path,
    sample_path: str | Path,
    feature_manifest_path: str | Path | None = None,
    oof_prediction_path: str | Path | None = None,
    expected_horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> dict[str, Any]:
    """Return a hash-checked, cell- and row-level coverage audit."""
    manifest_path = Path(tile_manifest_path)
    sample_path = Path(sample_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    horizons = tuple(dict.fromkeys(int(value) for value in expected_horizons))
    if manifest.get("status") != "complete":
        raise ValueError("rank tile manifest is not complete")
    if manifest.get("target") != TARGET:
        raise ValueError(f"unexpected target in tile manifest: {manifest.get('target')}")
    tiles = list(manifest.get("tiles", []))
    features = list(manifest.get("features", []))
    sample = _sample_keys(sample_path)
    sample_digest = _key_digest(sample, preserve_order=True)
    expected_rows = len(sample)
    if not features:
        raise ValueError("tile manifest has no feature universe")
    if len(features) != len(set(features)):
        raise ValueError("tile manifest contains duplicate features")
    if int(manifest.get("sample_rows", -1)) != expected_rows:
        raise ValueError("manifest sample row count does not match the sample parquet")

    oof_ids: set[str] | None = None
    oof_mask: np.ndarray | None = None
    oof_info: dict[str, Any] | None = None
    if oof_prediction_path is not None:
        oof_path = Path(oof_prediction_path)
        oof = pd.read_parquet(oof_path, columns=["id", "era"])
        oof["id"] = oof["id"].astype("string")
        if oof[["id", "era"]].duplicated().any() or oof["id"].duplicated().any():
            raise ValueError("OOF prediction support contains duplicate ids")
        oof_ids = set(oof["id"].tolist())
        sample_ids = set(sample["id"].astype("string").tolist())
        missing_ids = sorted(oof_ids.difference(sample_ids))
        if missing_ids:
            raise ValueError(f"OOF prediction ids are absent from the sample: {missing_ids[:5]}")
        oof_mask = sample["id"].astype("string").isin(oof_ids).to_numpy(dtype=bool)
        if int(oof_mask.sum()) != len(oof):
            raise ValueError("OOF prediction support is not an exact unique subset of the sample")
        oof_digest_frame = oof[["id", "era"]].sort_values(["era", "id"], kind="mergesort").reset_index(drop=True)
        oof_digest = hashlib.sha256(
            pd.util.hash_pandas_object(oof_digest_frame, index=False).to_numpy(dtype=np.uint64).tobytes()
        ).hexdigest()
        oof_info = {
            "path": str(oof_path),
            "sha256": sha256_file(oof_path),
            "rows": int(len(oof)),
            "eras": int(oof["era"].nunique()),
            "support_key_sha256": oof_digest,
            "exact_unique_subset_of_sample": True,
        }
    tiled_features = [str(feature) for tile in tiles for feature in tile.get("features", [])]
    if len(tiled_features) != len(features) or set(tiled_features) != set(features):
        raise ValueError("tile feature blocks do not cover the manifest universe exactly once")

    feature_manifest_info: dict[str, Any] | None = None
    if feature_manifest_path is not None:
        feature_path = Path(feature_manifest_path)
        feature_payload = json.loads(feature_path.read_text(encoding="utf-8"))
        declared = [str(value) for value in feature_payload["feature_sets"]["medium"]]
        numeric_declared = [value for value in declared if value != "feature_country"]
        feature_manifest_info = {
            "path": str(feature_path),
            "sha256": sha256_file(feature_path),
            "declared_medium_count": len(declared),
            "declared_numeric_medium_count": len(numeric_declared),
            "numeric_universe_match": numeric_declared == features,
            "missing_from_tiles": sorted(set(numeric_declared).difference(features)),
            "extra_in_tiles": sorted(set(features).difference(numeric_declared)),
        }

    tile_rows: list[dict[str, Any]] = []
    cohort_rows = {"full_sample": expected_rows}
    if oof_mask is not None:
        cohort_rows["oof_evaluation"] = int(oof_mask.sum())
    totals = {
        cohort: {
            horizon: {
                "valid_cells": 0,
                "total_cells": 0,
                "row_any_mask": np.zeros(row_count, dtype=bool),
                "row_all_mask": np.ones(row_count, dtype=bool),
                "feature_valid": np.zeros(len(features), dtype=np.int64),
            }
            for horizon in horizons
        }
        for cohort, row_count in cohort_rows.items()
    }
    support_digests: set[str] = set()
    feature_index = {feature: index for index, feature in enumerate(features)}
    for tile in tiles:
        tile_path = Path(tile["path"])
        if not tile_path.is_file():
            raise FileNotFoundError(f"rank tile is missing: {tile_path}")
        actual_hash = sha256_file(tile_path)
        if actual_hash != tile.get("sha256"):
            raise ValueError(f"rank tile hash mismatch: {tile_path}")
        frame = pd.read_parquet(tile_path)
        if len(frame) != expected_rows:
            raise ValueError(f"rank tile row count mismatch: {tile_path}")
        if int(tile.get("rows", -1)) != expected_rows:
            raise ValueError(f"rank tile manifest row count mismatch: {tile_path}")
        digest = _key_digest(frame[["numerai_ticker", "date"]], preserve_order=True)
        support_digests.add(digest)
        if digest != sample_digest:
            raise ValueError(f"rank tile support does not match sample: {tile_path}")
        tile_entry: dict[str, Any] = {
            "path": str(tile_path),
            "feature_block": int(tile["feature_block"]),
            "sha256": actual_hash,
            "rows": int(len(frame)),
            "support_key_sha256": digest,
            "features": list(tile.get("features", [])),
        }
        for horizon in horizons:
            columns = _rank_columns(tile, horizon)
            if len(columns) != len(tile.get("features", [])):
                raise ValueError(f"tile rank column count mismatch for {horizon}w: {tile_path}")
            values = frame[columns].to_numpy(dtype=np.float64, copy=False)
            valid = np.isfinite(values)
            for cohort, row_mask in (("full_sample", None), ("oof_evaluation", oof_mask)):
                if cohort not in totals:
                    continue
                cohort_valid = valid if row_mask is None else valid[row_mask]
                stats = totals[cohort][horizon]
                stats["valid_cells"] += int(cohort_valid.sum())
                stats["total_cells"] += int(cohort_valid.size)
                stats["row_any_mask"] |= cohort_valid.any(axis=1)
                stats["row_all_mask"] &= cohort_valid.all(axis=1)
                for feature, column in zip(tile.get("features", []), range(cohort_valid.shape[1])):
                    stats["feature_valid"][feature_index[feature]] += int(cohort_valid[:, column].sum())
            tile_entry[f"{horizon}w"] = {
                "columns": len(columns),
                "valid_cells": int(valid.sum()),
                "total_cells": int(valid.size),
                "cell_coverage": float(valid.mean()) if valid.size else 0.0,
                "rows_with_any_valid_rank": int(valid.any(axis=1).sum()),
                "rows_with_all_valid_ranks": int(valid.all(axis=1).sum()),
            }
        tile_rows.append(tile_entry)

    if len(support_digests) != 1:
        raise ValueError("rank tiles do not share one exact support key digest")
    coverage_by_cohort: dict[str, list[dict[str, Any]]] = {}
    feature_coverage: dict[str, dict[str, dict[str, float]]] = {}
    for cohort, cohort_total in totals.items():
        coverage_by_cohort[cohort] = []
        feature_coverage[cohort] = {}
        row_count = cohort_rows[cohort]
        for horizon in horizons:
            stats = cohort_total[horizon]
            per_feature = (stats["feature_valid"] / row_count).tolist()
            coverage_by_cohort[cohort].append(_coverage_entry(
                horizon=horizon,
                valid_cells=stats["valid_cells"],
                total_cells=stats["total_cells"],
                rows_with_any=int(stats["row_any_mask"].sum()),
                rows_with_all=int(stats["row_all_mask"].sum()),
                rows=row_count,
                feature_coverages=per_feature,
            ))
            for feature, value in zip(features, per_feature):
                feature_coverage[cohort].setdefault(feature, {})[f"{horizon}w"] = float(value)

    sample_dates = pd.DatetimeIndex(sample["date"].unique()).sort_values()

    payload = {
        "version": VERSION,
        "created_utc": _utc_now(),
        "target": TARGET,
        "evidence_scope": "consumed 2019-2023 development diagnostic; coverage audit only",
        "selection_status": "diagnostic_only_no_production_promotion",
        "tile_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "status": manifest.get("status"),
            "tile_count": len(tiles),
            "feature_count": len(features),
            "horizons_weeks": list(horizons),
            "sample_rows": expected_rows,
            "sample_dates": int(manifest.get("sample_dates", 0)),
            "output_hash": manifest.get("output_hash"),
        },
        "sample": {
            "path": str(sample_path),
            "sha256": sha256_file(sample_path),
            "rows": expected_rows,
            "date_start": sample_dates[0].date().isoformat(),
            "date_end": sample_dates[-1].date().isoformat(),
            "date_count": int(len(sample_dates)),
            "support_key_sha256": sample_digest,
        },
        "oof_predictions": oof_info,
        "feature_manifest": feature_manifest_info,
        "support_check": {
            "sample_bidirectional_key_match": True,
            "tile_support_digest_count": len(support_digests),
            "all_tiles_same_support": True,
            "all_tiles_expected_row_count": all(row["rows"] == expected_rows for row in tile_rows),
            "oof_prediction_support_is_exact_unique_subset": oof_info["exact_unique_subset_of_sample"] if oof_info else None,
        },
        "coverage": coverage_by_cohort["full_sample"],
        "oof_coverage": coverage_by_cohort.get("oof_evaluation"),
        "feature_coverage": feature_coverage,
        "tiles": tile_rows,
    }
    return payload


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Multi-Horizon Rank Coverage Audit",
        "",
        f"Created UTC: `{payload['created_utc']}`",
        "",
        "This audit checks the completed full-universe rank tiles used by the Unity v6 multi-horizon diagnostic. It reports missing historical context separately from model performance; it does not select, promote, upload or submit a candidate.",
        "",
        f"- Target: `{payload['target']}` (input lookback windows only).",
        f"- Tile count: `{payload['tile_manifest']['tile_count']}`; numeric features: `{payload['tile_manifest']['feature_count']}`; input rows: `{payload['sample']['rows']:,}` across `{payload['sample']['date_count']}` dates (`{payload['sample']['date_start']}` to `{payload['sample']['date_end']}`).",
        f"- Exact support key match: `{payload['support_check']['sample_bidirectional_key_match']}`; all tiles share support: `{payload['support_check']['all_tiles_same_support']}`.",
        "- Evidence scope: consumed 2019-2023 development diagnostic; no fresh holdout.",
        "",
        "## Full Input-Sample Coverage",
        "",
        "Cell coverage is the fraction of finite rank values across all feature/date/ticker cells. Row-any coverage is the fraction of rows with at least one finite rank. Row-all coverage is the fraction of rows with finite ranks for every feature in that horizon.",
        "",
        "| Horizon | Features | Valid cells | Cell coverage | Rows with any | Row-any | Rows with all | Row-all | Feature min | Feature median | Feature max |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["coverage"]:
        lines.append(
            f"| {row['horizon_weeks']}w | {row['feature_count']} | {row['valid_cells']:,}/{row['total_cells']:,} | {row['cell_coverage']:.2%} | {row['rows_with_any_valid_rank']:,}/{row['rows']:,} | {row['row_any_coverage']:.2%} | {row['rows_with_all_valid_ranks']:,}/{row['rows']:,} | {row['row_all_coverage']:.2%} | {row['feature_coverage_min']:.2%} | {row['feature_coverage_median']:.2%} | {row['feature_coverage_max']:.2%} |"
        )
    if payload.get("oof_coverage"):
        lines += [
            "",
            f"The OOF coverage below is measured on the exact `{payload['oof_predictions']['rows']:,}` unique ids in `{payload['oof_predictions']['path']}`; it is the evaluation-period cohort and should be used when interpreting the OOF metrics.",
            "",
            "| Horizon | OOF valid cells | OOF cell coverage | OOF rows with any | Row-any | OOF rows with all | Row-all |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in payload["oof_coverage"]:
            lines.append(
                f"| {row['horizon_weeks']}w | {row['valid_cells']:,}/{row['total_cells']:,} | {row['cell_coverage']:.2%} | {row['rows_with_any_valid_rank']:,}/{row['rows']:,} | {row['row_any_coverage']:.2%} | {row['rows_with_all_valid_ranks']:,}/{row['rows']:,} | {row['row_all_coverage']:.2%} |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        "Longer windows require more history before a rank is defined. A higher BMC proxy at a longer horizon must therefore be weighed against its lower coverage and the same-support missing-value behavior. Coverage alone is not evidence of predictive value, and BMC proxy is not official NMMC.",
        "",
        "The 104-week horizon is retained as a research diagnostic, but its lower coverage requires a support-controlled follow-up before any comparison can be treated as evidence that the longer window is better. All five candidates remain `RESEARCH`; no production or submission action is authorized.",
        "",
        "## Provenance",
        "",
        f"- Rank tile manifest: `{payload['tile_manifest']['path']}` (SHA-256 `{payload['tile_manifest']['sha256']}`).",
        f"- Sample: `{payload['sample']['path']}` (SHA-256 `{payload['sample']['sha256']}`).",
    ]
    if payload.get("feature_manifest"):
        feature = payload["feature_manifest"]
        lines.append(
            f"- Feature contract: `{feature['path']}` (SHA-256 `{feature['sha256']}`); declared numeric medium fields `{feature['declared_numeric_medium_count']}`, tile fields `{payload['tile_manifest']['feature_count']}`, exact match `{feature['numeric_universe_match']}`."
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--oof-predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    payload = audit_coverage(
        tile_manifest_path=args.manifest,
        sample_path=args.sample,
        feature_manifest_path=args.features,
        oof_prediction_path=args.oof_predictions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown = args.markdown or args.output.with_suffix(".md")
    markdown.write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "markdown": str(markdown), "status": "complete"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
