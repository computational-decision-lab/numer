"""Causal multi-horizon feature generation for the Alpha Discovery Engine.

The factory is deliberately separate from model training.  It turns a frozen
Unity/SEC/market panel into auditable feature tiles and records the exact
feature universe, horizons, families and source hash used for the run.  Every
transform uses the current observation and earlier observations for the same
security only.  The official prediction target is never changed by a
lookback horizon.

The implementation has two useful boundaries:

* :func:`generate_family_features` is a small, testable reference transform
  for research fixtures and feature blocks.
* :func:`write_feature_tiles` processes a large parquet panel by feature and
  date blocks, preserving memory bounds and writing immutable manifests.

This module does not train a model, choose a feature, upload a pickle, submit
predictions or alter the production Champion.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.historical_feature_factory import (
    _DAY_NS,
    _date_filter_value,
    _update_staleness_for_block,
    sha256_file,
    transform_history,
)


VERSION = "multi-horizon-feature-factory-v1"
DEFAULT_HORIZONS = (4, 13, 26, 52, 104)
DEFAULT_FAMILIES = ("temporal", "trend_momentum", "stability_decay")
FAMILY_TRANSFORMS: Mapping[str, tuple[str, ...]] = {
    "temporal": (
        "hist_rank",
        "rolling_mean",
        "rolling_std",
        "weeks_since_high",
        "weeks_since_low",
    ),
    "trend_momentum": (
        "mean_delta",
        "slope",
        "acceleration",
        "reversal",
        "persistence",
    ),
    "stability_decay": (
        "staleness",
        "rolling_volatility",
        "missing_rate",
    ),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalize_horizons(horizons: Iterable[int]) -> tuple[int, ...]:
    values = tuple(dict.fromkeys(int(value) for value in horizons))
    if not values or any(value < 1 for value in values):
        raise ValueError("horizons must contain positive integers")
    return values


def _normalize_families(families: Iterable[str]) -> tuple[str, ...]:
    values = tuple(dict.fromkeys(str(value) for value in families))
    unknown = sorted(set(values).difference(FAMILY_TRANSFORMS))
    if not values or unknown:
        raise ValueError(f"families must be nonempty and known; unknown={unknown}")
    return values


def generated_columns(
    features: Sequence[str],
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    families: Sequence[str] = DEFAULT_FAMILIES,
) -> list[str]:
    """Return deterministic output columns for a feature/family selection."""
    features = list(features)
    horizons = _normalize_horizons(horizons)
    families = _normalize_families(families)
    if not features or len(set(features)) != len(features):
        raise ValueError("features must be nonempty and unique")
    columns: list[str] = []
    for horizon in horizons:
        short = max(1, horizon // 4)
        for feature in features:
            if "hist_rank" in FAMILY_TRANSFORMS.get("temporal", ()) and "temporal" in families:
                columns.append(f"{feature}__hist_rank_{horizon}w")
            if "rolling_mean" in FAMILY_TRANSFORMS.get("temporal", ()) and "temporal" in families:
                columns.append(f"{feature}__rolling_mean_{horizon}w")
            if "rolling_std" in FAMILY_TRANSFORMS.get("temporal", ()) and "temporal" in families:
                columns.append(f"{feature}__rolling_std_{horizon}w")
            if "weeks_since_high" in FAMILY_TRANSFORMS.get("temporal", ()) and "temporal" in families:
                columns.append(f"{feature}__weeks_since_high_{horizon}w")
            if "weeks_since_low" in FAMILY_TRANSFORMS.get("temporal", ()) and "temporal" in families:
                columns.append(f"{feature}__weeks_since_low_{horizon}w")
            if "mean_delta" in FAMILY_TRANSFORMS.get("trend_momentum", ()) and "trend_momentum" in families:
                columns.append(f"{feature}__mean_delta_{short}_{horizon}w")
            if "slope" in FAMILY_TRANSFORMS.get("trend_momentum", ()) and "trend_momentum" in families:
                columns.append(f"{feature}__slope_{horizon}w")
            if "acceleration" in FAMILY_TRANSFORMS.get("trend_momentum", ()) and "trend_momentum" in families:
                columns.append(f"{feature}__acceleration_{short}_{horizon}w")
            if "reversal" in FAMILY_TRANSFORMS.get("trend_momentum", ()) and "trend_momentum" in families:
                columns.append(f"{feature}__reversal_{short}_{horizon}w")
            if "persistence" in FAMILY_TRANSFORMS.get("trend_momentum", ()) and "trend_momentum" in families:
                columns.append(f"{feature}__persistence_{horizon}w")
            if "rolling_volatility" in FAMILY_TRANSFORMS.get("stability_decay", ()) and "stability_decay" in families:
                columns.append(f"{feature}__rolling_volatility_{horizon}w")
            if "missing_rate" in FAMILY_TRANSFORMS.get("stability_decay", ()) and "stability_decay" in families:
                columns.append(f"{feature}__missing_rate_{horizon}w")
        if "stability_decay" in families and horizon == horizons[0]:
            if "staleness" in FAMILY_TRANSFORMS["stability_decay"]:
                columns.extend(f"{feature}__staleness_w" for feature in features)
    return columns


def eligible_numeric_features(
    *,
    feature_manifest: str | Path,
    input_parquet: str | Path,
    feature_set: str = "medium",
    excluded_features: Iterable[str] = ("feature_country",),
) -> dict[str, Any]:
    """Resolve the declared feature set against the physical parquet schema."""
    manifest_path = Path(feature_manifest)
    input_path = Path(input_parquet)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared = [str(value) for value in payload.get("feature_sets", {}).get(feature_set, [])]
    if not declared:
        raise ValueError(f"feature set {feature_set!r} is missing or empty")
    schema = pq.ParquetFile(input_path).schema_arrow
    fields = {field.name: field for field in schema}
    excluded = {str(value) for value in excluded_features}
    missing = [feature for feature in declared if feature not in fields]
    present = [feature for feature in declared if feature in fields and feature not in excluded]
    non_numeric = [
        feature
        for feature in present
        if not (pa.types.is_integer(fields[feature].type) or pa.types.is_floating(fields[feature].type))
    ]
    eligible = [feature for feature in present if feature not in non_numeric]
    return {
        "version": VERSION,
        "created_utc": _utc_now(),
        "feature_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "input": {"path": str(input_path), "sha256": sha256_file(input_path)},
        "feature_set": feature_set,
        "excluded_features": sorted(excluded),
        "declared_count": len(declared),
        "present_count": len(present),
        "eligible_numeric_count": len(eligible),
        "missing_features": missing,
        "non_numeric_features": non_numeric,
        "eligible_features": eligible,
        "selection_status": "contract_audit_only",
    }


def _window_indices(days: np.ndarray, index: int, horizon: int) -> tuple[int, int]:
    cutoff = int(days[index] - (horizon - 1) * 7)
    start = int(np.searchsorted(days, cutoff, side="left"))
    return start, index + 1


def _stats_for_series(values: pd.Series, dates: pd.Series, horizons: Sequence[int], min_periods: int | None) -> dict[str, np.ndarray]:
    """Reference causal statistics for one ticker and one base feature."""
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    days = pd.to_datetime(dates, utc=True).array.asi8 // _DAY_NS
    finite = np.isfinite(numeric)
    finite_indices = np.flatnonzero(finite)
    first_day = int(days[finite_indices[0]]) if len(finite_indices) else None
    outputs: dict[str, np.ndarray] = {}
    for horizon in horizons:
        short = max(1, horizon // 4)
        names = {
            "rolling_mean": f"rolling_mean_{horizon}w",
            "rolling_std": f"rolling_std_{horizon}w",
            "weeks_since_low": f"weeks_since_low_{horizon}w",
            "slope": f"slope_{horizon}w",
            "acceleration": f"acceleration_{short}_{horizon}w",
            "reversal": f"reversal_{short}_{horizon}w",
            "persistence": f"persistence_{horizon}w",
            "rolling_volatility": f"rolling_volatility_{horizon}w",
            "missing_rate": f"missing_rate_{horizon}w",
        }
        for name in names.values():
            outputs[name] = np.full(len(numeric), np.nan, dtype=np.float64)

        for index, current in enumerate(numeric):
            if not finite[index] or first_day is None:
                continue
            start, end = _window_indices(days, index, horizon)
            window = numeric[start:end]
            valid = window[np.isfinite(window)]
            mature = int(days[index] - first_day) >= (horizon - 1) * 7
            minimum = horizon if min_periods is None else min(int(min_periods), horizon)
            if not mature or len(valid) < minimum:
                continue
            outputs[names["rolling_mean"]][index] = float(valid.mean())
            std = float(valid.std(ddof=0))
            outputs[names["rolling_std"]][index] = std
            outputs[names["rolling_volatility"]][index] = std
            outputs[names["missing_rate"]][index] = float(1.0 - len(valid) / len(window))
            low_positions = np.flatnonzero(np.isfinite(window) & (window == np.min(valid)))
            if len(low_positions):
                outputs[names["weeks_since_low"]][index] = float((days[index] - days[start + int(low_positions[-1])]) // 7)

            x = (days[start:end] - days[index]).astype(np.float64) / 7.0
            valid_mask = np.isfinite(window)
            xv, yv = x[valid_mask], window[valid_mask]
            if len(yv) >= max(3, minimum) and float(np.var(xv)) > 0:
                outputs[names["slope"]][index] = float(np.cov(xv, yv, ddof=0)[0, 1] / np.var(xv))

            short_start, _ = _window_indices(days, index, short)
            short_window = numeric[short_start:end]
            short_mask = np.isfinite(short_window)
            short_x = (days[short_start:end] - days[index]).astype(np.float64) / 7.0
            sx, sy = short_x[short_mask], short_window[short_mask]
            short_slope = np.nan
            if len(sy) >= max(3, min(short, minimum)) and float(np.var(sx)) > 0:
                short_slope = float(np.cov(sx, sy, ddof=0)[0, 1] / np.var(sx))
            long_slope = outputs[names["slope"]][index]
            if np.isfinite(short_slope) and np.isfinite(long_slope):
                outputs[names["acceleration"]][index] = short_slope - long_slope
                outputs[names["reversal"]][index] = float(np.sign(short_slope) != np.sign(long_slope))

            differences = np.diff(yv)
            nonzero = differences[np.isfinite(differences) & (differences != 0)]
            if len(nonzero):
                direction = np.sign(nonzero[-1])
                outputs[names["persistence"]][index] = float(np.mean(np.sign(nonzero) == direction))
    return outputs


def generate_family_features(
    frame: pd.DataFrame,
    features: Sequence[str],
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    families: Sequence[str] = DEFAULT_FAMILIES,
    id_col: str = "numerai_ticker",
    date_col: str = "date",
    backend: str = "auto",
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Generate selected causal feature families on a bounded frame.

    ``transform_history`` supplies the tested rank/mean-delta/high/staleness
    implementation.  Additional statistics use the explicit reference loop
    above so their definitions remain inspectable and easy to test.  Large
    panels should use :func:`write_feature_tiles` with small feature blocks.
    """
    features = list(features)
    horizons = _normalize_horizons(horizons)
    families = _normalize_families(families)
    if not features or len(set(features)) != len(features):
        raise ValueError("features must be nonempty and unique")
    missing = sorted(set([id_col, date_col, *features]).difference(frame.columns))
    if missing:
        raise ValueError(f"frame is missing columns: {missing}")
    result = frame.copy()
    result[date_col] = pd.to_datetime(result[date_col], utc=True, errors="raise")
    if result[[id_col, date_col]].duplicated().any():
        raise ValueError("frame contains duplicate id/date keys")
    result = result.sort_values([id_col, date_col], kind="mergesort").reset_index(drop=True)
    source = result[[id_col, date_col, *features]]
    new_columns: dict[str, np.ndarray] = {}
    generated = generated_columns(features, horizons, families)
    for horizon in horizons:
        short = max(1, horizon // 4)
        transformed = transform_history(
            source,
            features,
            id_col=id_col,
            date_col=date_col,
            short_window=short,
            long_window=horizon,
            min_periods=min_periods if min_periods is not None else horizon,
            backend=backend,
        )
        for feature in features:
            if "temporal" in families:
                new_columns[f"{feature}__hist_rank_{horizon}w"] = transformed[f"{feature}__hist_rank_52w"].to_numpy()
                new_columns[f"{feature}__weeks_since_high_{horizon}w"] = transformed[f"{feature}__weeks_since_high_52w"].to_numpy()
            if "trend_momentum" in families:
                new_columns[f"{feature}__mean_delta_{short}_{horizon}w"] = transformed[f"{feature}__mean_delta_13_52w"].to_numpy()
            if "stability_decay" in families and horizon == horizons[0]:
                new_columns[f"{feature}__staleness_w"] = transformed[f"{feature}__staleness_w"].to_numpy()

    if any(family in families for family in ("temporal", "trend_momentum", "stability_decay")):
        extra_needed = set(generated).difference(set(new_columns).union(result.columns))
        if extra_needed:
            extras: dict[str, np.ndarray] = {column: np.full(len(result), np.nan, dtype=np.float64) for column in extra_needed}
            for feature in features:
                ticker_mask = result[id_col].to_numpy()
                for ticker in pd.unique(ticker_mask):
                    indices = np.flatnonzero(ticker_mask == ticker)
                    stats = _stats_for_series(result.loc[indices, feature], result.loc[indices, date_col], horizons, min_periods)
                    for suffix, values in stats.items():
                        column = f"{feature}__{suffix}"
                        if column in extras:
                            extras[column][indices] = values
            new_columns.update(extras)
    missing_generated = sorted(set(generated).difference(set(new_columns).union(result.columns)))
    if missing_generated:
        raise RuntimeError(f"feature factory did not generate columns: {missing_generated[:5]}")
    if new_columns:
        result = pd.concat([result, pd.DataFrame(new_columns, index=result.index)], axis=1)
    return result[[id_col, date_col, *features, *generated]]


@dataclass(frozen=True)
class FeatureFactoryPlan:
    """Frozen execution contract for a multi-horizon tile run."""

    source_path: str
    feature_manifest: str
    feature_set: str
    features: tuple[str, ...]
    horizons_weeks: tuple[int, ...]
    families: tuple[str, ...]
    chunk_size_features: int
    dates_per_chunk: int
    backend: str
    target: str = "target_jupiter_60"
    point_in_time_rule: str = "current row and earlier rows for same ticker only"

    @property
    def generated_features(self) -> int:
        return len(generated_columns(self.features, self.horizons_weeks, self.families))

    @property
    def feature_blocks(self) -> int:
        return int(np.ceil(len(self.features) / self.chunk_size_features))

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.update({
            "version": VERSION,
            "created_utc": _utc_now(),
            "generated_features": self.generated_features,
            "feature_blocks": self.feature_blocks,
            "contract_hash": _canonical_hash(payload),
            "selection_status": "research_only",
        })
        return payload


def make_plan(
    *,
    source_path: str | Path,
    feature_manifest: str | Path,
    feature_set: str = "medium",
    features: Sequence[str] | None = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    families: Sequence[str] = DEFAULT_FAMILIES,
    chunk_size_features: int = 16,
    dates_per_chunk: int = 52,
    backend: str = "auto",
) -> FeatureFactoryPlan:
    if chunk_size_features < 1 or dates_per_chunk < 1:
        raise ValueError("chunk_size_features and dates_per_chunk must be positive")
    audit = eligible_numeric_features(
        feature_manifest=feature_manifest,
        input_parquet=source_path,
        feature_set=feature_set,
    )
    chosen = tuple(audit["eligible_features"] if features is None else [str(value) for value in features])
    unknown = sorted(set(chosen).difference(audit["eligible_features"]))
    if not chosen or unknown:
        raise ValueError(f"features are empty or outside the eligible contract: {unknown}")
    return FeatureFactoryPlan(
        source_path=str(source_path),
        feature_manifest=str(feature_manifest),
        feature_set=feature_set,
        features=chosen,
        horizons_weeks=_normalize_horizons(horizons),
        families=_normalize_families(families),
        chunk_size_features=int(chunk_size_features),
        dates_per_chunk=int(dates_per_chunk),
        backend=backend,
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def write_feature_tiles(
    plan: FeatureFactoryPlan,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Materialize a planned panel into feature/date parquet tiles.

    Each tile contains one feature block and one output date block.  Warmup
    rows are read but never emitted.  Existing output is protected unless
    ``overwrite=True``; a partial run leaves a manifest and can be inspected
    rather than silently being treated as complete.
    """
    source = Path(plan.source_path)
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to overwrite nonempty tile directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    source_file = pq.ParquetFile(source)
    schema_names = set(source_file.schema.names)
    required = {"date", "numerai_ticker", *plan.features}
    missing = sorted(required.difference(schema_names))
    if missing:
        raise ValueError(f"source parquet is missing required columns: {missing}")
    date_type = source_file.schema_arrow.field("date").type
    raw_dates = pq.read_table(source, columns=["date"]).column("date").unique().to_pylist()
    dates = pd.DatetimeIndex(pd.to_datetime(raw_dates, utc=True, errors="raise")).normalize().unique().sort_values()
    if len(dates) == 0:
        raise ValueError("source parquet has no dates")
    max_horizon = max(plan.horizons_weeks)
    root_manifest: dict[str, Any] = {
        **plan.to_payload(),
        "source": {"path": str(source), "sha256": sha256_file(source)},
        "output_dir": str(output),
        "source_date_count": int(len(dates)),
        "source_first_date": dates[0].date().isoformat(),
        "source_last_date": dates[-1].date().isoformat(),
        "tiles": [],
        "status": "running",
    }
    _write_json(output / "manifest.partial.json", root_manifest)
    for feature_block_index, start in enumerate(range(0, len(plan.features), plan.chunk_size_features)):
        block_features = list(plan.features[start : start + plan.chunk_size_features])
        block_dir = output / f"features-{feature_block_index:04d}"
        block_dir.mkdir(parents=True, exist_ok=True)
        state: dict[str, dict[object, tuple[float, int, int]]] = {feature: {} for feature in block_features}
        for date_block_index, offset in enumerate(range(0, len(dates), plan.dates_per_chunk)):
            block_dates = dates[offset : offset + plan.dates_per_chunk]
            block_start, block_end = block_dates[0], block_dates[-1]
            warmup_start = block_start - pd.Timedelta(weeks=max_horizon - 1)
            frame = pd.read_parquet(
                source,
                columns=["numerai_ticker", "date", *block_features],
                filters=[
                    ("date", ">=", _date_filter_value(warmup_start, date_type)),
                    ("date", "<", _date_filter_value(block_end + pd.Timedelta(days=1), date_type)),
                ],
            )
            if frame.empty:
                continue
            transformed = generate_family_features(
                frame,
                block_features,
                horizons=plan.horizons_weeks,
                families=plan.families,
                backend=plan.backend,
            )
            transformed_date = pd.to_datetime(transformed["date"], utc=True)
            process_mask = (transformed_date >= block_start) & (transformed_date < block_end + pd.Timedelta(days=1))
            if "stability_decay" in plan.families and "staleness" in FAMILY_TRANSFORMS["stability_decay"]:
                for feature in block_features:
                    if date_block_index == 0:
                        _update_staleness_for_block(transformed, feature, state[feature], id_col="numerai_ticker", date_col="date")
                    else:
                        current = transformed.loc[process_mask].reset_index(drop=True)
                        _update_staleness_for_block(current, feature, state[feature], id_col="numerai_ticker", date_col="date")
                        transformed.loc[process_mask, f"{feature}__staleness_w"] = current[f"{feature}__staleness_w"].to_numpy()
            selected = transformed.loc[process_mask, ["numerai_ticker", "date", *block_features, *generated_columns(block_features, plan.horizons_weeks, plan.families)]]
            selected = selected.sort_values(["date", "numerai_ticker"], kind="mergesort")
            tile_path = block_dir / f"dates-{date_block_index:04d}.parquet"
            if tile_path.exists() and not overwrite:
                raise FileExistsError(f"refusing to overwrite tile: {tile_path}")
            table = pa.Table.from_pandas(selected, preserve_index=False)
            pq.write_table(table, tile_path, compression="zstd")
            tile_manifest = {
                "tile": str(tile_path),
                "feature_block": feature_block_index,
                "date_block": date_block_index,
                "features": block_features,
                "date_start": block_start.date().isoformat(),
                "date_end": block_end.date().isoformat(),
                "rows": int(len(selected)),
                "sha256": sha256_file(tile_path),
                "warmup_start": warmup_start.date().isoformat(),
                "point_in_time_rule": plan.point_in_time_rule,
            }
            root_manifest["tiles"].append(tile_manifest)
            _write_json(output / "manifest.partial.json", root_manifest)
            del frame, transformed, selected, table
    root_manifest["status"] = "complete"
    root_manifest["output_sha256"] = _canonical_hash(root_manifest["tiles"])
    _write_json(output / "manifest.json", root_manifest)
    partial = output / "manifest.partial.json"
    if partial.exists():
        partial.unlink()
    return root_manifest


def render_plan_report(plan: FeatureFactoryPlan, audit: dict[str, Any] | None = None) -> str:
    payload = plan.to_payload()
    lines = [
        "# Multi-Horizon Feature Factory Plan",
        "",
        "This is a causal, research-only feature contract. A lookback horizon is an input window and does not change the official Jupiter-60 target.",
        "",
        f"- Contract hash: `{payload['contract_hash']}`",
        f"- Features: `{len(plan.features)}`",
        f"- Horizons: `{', '.join(str(value) + 'w' for value in plan.horizons_weeks)}`",
        f"- Families: `{', '.join(plan.families)}`",
        f"- Generated columns: `{plan.generated_features}`",
        f"- Feature blocks: `{plan.feature_blocks}`",
        f"- Dates per block: `{plan.dates_per_chunk}`",
        "",
        "## Transform contract",
        "",
        "| Family | Transforms |",
        "|---|---|",
    ]
    for family in plan.families:
        lines.append(f"| `{family}` | {', '.join(FAMILY_TRANSFORMS[family])} |")
    lines += [
        "",
        "All calculations use the current row and earlier rows for the same ticker. Short histories remain missing until the calendar-span and observation-count gates are satisfied. The output is a candidate feature store, not evidence of predictive value.",
    ]
    if audit is not None:
        lines += [
            "",
            "## Feature universe audit",
            "",
            f"Declared: `{audit['declared_count']}`; physically present: `{audit['present_count']}`; eligible numeric: `{audit['eligible_numeric_count']}`.",
            f"Missing: `{len(audit['missing_features'])}`; non-numeric: `{len(audit['non_numeric_features'])}`.",
        ]
    return "\n".join(lines) + "\n"


def _parse_csv(value: str) -> list[str]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("value cannot be empty")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser("plan")
    plan_parser.add_argument("--features", type=Path, required=True)
    plan_parser.add_argument("--input", type=Path, required=True)
    plan_parser.add_argument("--output", type=Path, required=True)
    plan_parser.add_argument("--feature-set", default="medium")
    plan_parser.add_argument("--horizons", type=_parse_csv, default=list(DEFAULT_HORIZONS))
    plan_parser.add_argument("--families", type=_parse_csv, default=list(DEFAULT_FAMILIES))
    plan_parser.add_argument("--chunk-size", type=int, default=16)
    plan_parser.add_argument("--dates-per-chunk", type=int, default=52)
    plan_parser.add_argument("--backend", choices=["auto", "reference", "binned_numba"], default="auto")
    run_parser = sub.add_parser("materialize")
    for action in plan_parser._actions[1:]:
        if action.dest in {"output"}:
            continue
        run_parser._add_action(action)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    plan = make_plan(
        source_path=args.input,
        feature_manifest=args.features,
        feature_set=args.feature_set,
        horizons=[int(value) for value in args.horizons],
        families=args.families,
        chunk_size_features=args.chunk_size,
        dates_per_chunk=args.dates_per_chunk,
        backend=args.backend,
    )
    audit = eligible_numeric_features(feature_manifest=args.features, input_parquet=args.input, feature_set=args.feature_set)
    if args.command == "plan":
        _write_json(args.output, {"plan": plan.to_payload(), "audit": audit})
        args.output.with_suffix(".md").write_text(render_plan_report(plan, audit), encoding="utf-8")
        print(json.dumps({"output": str(args.output), "features": len(plan.features), "generated_features": plan.generated_features}, ensure_ascii=False))
        return 0
    result = write_feature_tiles(plan, args.output, overwrite=args.overwrite)
    print(json.dumps({"output": str(args.output), "status": result["status"], "tiles": len(result["tiles"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
