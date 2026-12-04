"""Generate immutable Champion/Challenger predictions for one live round.

This command is intentionally a local, read-only shadow path. It validates the
round contract, excludes target columns from model input, records source/model
hashes and refuses to submit or mutate any Numerai account state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.portable_predict import load_bundle, make_predict
from competition.temporal_candidate import candidate_horizons
from competition.shadow_challenger import (
    compare_prediction_snapshots,
    load_shadow_snapshot,
    render_report,
    write_shadow_snapshot,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "storage/architecture/current_tournament_contract_20261107.json"
DEFAULT_FEATURES = ROOT / "storage/datasets/v6.0/features.json"
DEFAULT_TEMPORAL_MANIFEST = ROOT / "storage/architecture/unity_history_temporal_tiles_v1_20261106/manifest.json"
DEFAULT_CHAMPION = ROOT / "storage/production/unity_core_pilot_20261106/model.pkl"
DEFAULT_OUTPUT = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107/prospective_shadow_1393"
DEFAULT_OUTPUT_ROOT = ROOT / "local_research"
TARGET = "target_jupiter_60"
VERSION = "prospective-shadow-runner-v1"
_ROUND_LIVE_NAME = re.compile(r"^live_round(?P<round>\d+)(?:_.+)?\.parquet$")


def _round_contract_candidates(root: Path = ROOT) -> list[Path]:
    candidates = [
        *sorted((root / "storage/architecture").glob("current_tournament_contract_*.json")),
        *sorted((root / "local_research").glob("round_contract_refresh_*.json")),
        *sorted((root / "research-runs").glob("round_contract_refresh_*.json")),
    ]
    return [path for path in candidates if path.is_file()]


def resolve_contract_path(path: str | Path | None = None, *, root: Path = ROOT) -> Path:
    """Resolve the newest locally recorded contract by round and retrieval time."""
    if path is not None:
        return Path(path)
    ranked: list[tuple[int, str, Path]] = []
    for candidate in _round_contract_candidates(root):
        try:
            payload = _load_json(candidate)
            round_data = payload.get("current_round") or {}
            number = int(round_data.get("number"))
            retrieved = str(payload.get("retrieved_at_utc", ""))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if round_data.get("target") == TARGET:
            ranked.append((number, retrieved, candidate))
    if not ranked:
        raise FileNotFoundError("no local Jupiter-60 round contract snapshot is available")
    return max(ranked, key=lambda row: (row[0], row[1]))[2]


def resolve_live_path(
    path: str | Path | None,
    *,
    contract_path: str | Path,
    root: Path = ROOT,
) -> Path:
    """Resolve and validate a live snapshot for the contract's exact round.

    A generic ``live.parquet`` name has no durable round identity.  Accepting
    it would let a caller accidentally reuse a stale download, so both the
    inferred and explicitly supplied paths must use the immutable
    ``live_round<N>...parquet`` naming convention.
    """
    contract = _load_json(Path(contract_path))
    round_data = contract.get("current_round") or {}
    try:
        number = int(round_data["number"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("contract current_round.number must be an integer") from exc
    if number < 1:
        raise ValueError("contract current_round.number must be positive")
    if path is None:
        candidates: list[Path] = []
        storage_root = root / "storage/datasets/v6.0"
        candidates.extend(storage_root.glob(f"live_round{number}_*.parquet"))
        research_root = root / "research-runs"
        if research_root.is_dir():
            candidates.extend(
                research_root.glob(
                    f"round{number}_live_snapshot_*/live_round{number}_*.parquet"
                )
            )
        candidates = sorted(
            {candidate for candidate in candidates if candidate.is_file()},
            key=lambda item: (item.stat().st_mtime, str(item)),
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(
                f"no round-specific live snapshot exists for round {number}; "
                "download and record the current round before running shadow"
            )
        path = candidates[0]
    return validate_round_live_path(path, round_number=number)


def validate_round_live_path(path: str | Path, *, round_number: int) -> Path:
    """Reject generic or mismatched live filenames before reading their data."""
    live_path = Path(path)
    if not live_path.is_file():
        raise FileNotFoundError(live_path)
    match = _ROUND_LIVE_NAME.fullmatch(live_path.name)
    if match is None:
        raise ValueError(
            f"live snapshot must use a round-specific filename "
            f"live_round{int(round_number)}_*.parquet; got {live_path.name!r}"
        )
    encoded_round = int(match.group("round"))
    if encoded_round != int(round_number):
        raise ValueError(
            f"live snapshot round {encoded_round} does not match contract round {int(round_number)}"
        )
    return live_path


def _output_root_has_space(path: Path) -> bool:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return os.access(probe, os.W_OK) and shutil.disk_usage(probe).free > 0
    except OSError:
        return False


def resolve_output_path(path: str | Path | None, *, round_number: int, root: Path = ROOT) -> Path:
    """Choose a round-specific output root with writable free space."""
    if path is not None:
        return Path(path)
    archive_root = root / "local_research"
    if _output_root_has_space(archive_root):
        return archive_root / f"prospective_shadow_round_{int(round_number)}"
    research_root = root / "research-runs"
    if _output_root_has_space(research_root):
        return research_root / f"prospective_shadow_round_{int(round_number)}"
    raise OSError("no writable output directory with available space for shadow artifacts")


def validate_shadow_output_path(path: str | Path) -> Path:
    """Reject a reused output directory before loading data or running inference."""
    output = Path(path)
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"shadow output path already exists and is not a directory: {output}")
    if output.is_dir() and any(output.iterdir()):
        raise FileExistsError(
            f"refusing to reuse non-empty shadow output directory: {output}"
        )
    return output


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def schema_hash(path: str | Path) -> str:
    names = list(pq.ParquetFile(path).schema.names)
    return _feature_schema_hash(names)


def _feature_schema_hash(features: Sequence[str]) -> str:
    """Hash an ordered feature list using a stable JSON representation."""
    names = [str(name) for name in features]
    if not names or len(names) != len(set(names)):
        raise ValueError("feature schema must be nonempty and contain unique names")
    canonical = json.dumps(names, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _feature_contract(path: Path) -> tuple[list[str], list[str]]:
    payload = _load_json(path)
    sets = payload.get("feature_sets") or {}
    all_features = [str(value) for value in sets.get("all", [])]
    medium = [str(value) for value in sets.get("medium", []) if str(value) != "feature_country"]
    if not all_features or not medium:
        raise ValueError("feature manifest must contain nonempty all and medium sets")
    return all_features, medium


def _history_features(path: Path = DEFAULT_TEMPORAL_MANIFEST) -> list[str]:
    payload = _load_json(path)
    features = [str(value) for value in payload.get("base_features", [])]
    if len(features) != 16:
        raise ValueError(f"expected the registered 16-feature temporal scope, got {len(features)}")
    return features


def _bundle_feature_names(bundle: dict[str, Any]) -> list[str]:
    """Return the explicit feature order embedded in a portable bundle."""
    metadata = bundle.get("metadata") or {}
    declared = metadata.get("feature_names")
    if declared is None:
        components = bundle.get("components") or []
        if len(components) != 1:
            raise ValueError("shadow bundles without metadata.feature_names must have one component")
        declared = components[0].get("features")
    names = [str(value) for value in (declared or [])]
    if not names or len(names) != len(set(names)):
        raise ValueError("shadow bundle must declare a nonempty unique feature order")
    return names


def _raw_subset_features(metadata: dict[str, Any]) -> list[str] | None:
    """Resolve a frozen ordered raw-feature subset for non-temporal bundles."""
    if metadata.get("input_contract") != "raw_feature_subset_v1":
        return None
    declared = metadata.get("feature_names")
    if not isinstance(declared, list) or not declared or any(not isinstance(name, str) for name in declared):
        raise ValueError("raw feature subset bundle must declare a nonempty feature_names list")
    if len(declared) != len(set(declared)) or "feature_country" in declared:
        raise ValueError("raw feature subset must be unique and exclude feature_country")
    expected_hash = hashlib.sha256(
        json.dumps(declared, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if metadata.get("feature_names_sha256") != expected_hash:
        raise ValueError("raw feature subset hash does not match its declared order")
    return list(declared)


def _bundle_horizons(candidate: str, declared: Any) -> tuple[int, ...]:
    """Resolve the registered horizon syntax used by old and full-universe bundles."""
    full_prefix = "unity350_hist_rank_"
    if declared is not None:
        try:
            horizons = tuple(int(value) for value in declared)
        except (TypeError, ValueError) as exc:
            raise ValueError("bundle horizons_weeks must be integer-like") from exc
        if not horizons:
            raise ValueError("bundle horizons_weeks must not be empty")
        if candidate.startswith("hist_rank_"):
            expected = candidate_horizons(candidate)
            if horizons != expected:
                raise ValueError("bundle candidate and horizons_weeks metadata disagree")
        elif candidate.startswith(full_prefix) and candidate[len(full_prefix):].endswith("w"):
            try:
                expected = (int(candidate[len(full_prefix):-1]),)
            except ValueError as exc:
                raise ValueError(f"invalid full-universe candidate: {candidate!r}") from exc
            if horizons != expected:
                raise ValueError("full-universe candidate and horizons_weeks metadata disagree")
        else:
            raise ValueError(f"unsupported shadow candidate: {candidate!r}")
        if any(value not in (4, 13, 26, 52, 104) for value in horizons):
            raise ValueError("bundle contains an unregistered horizon")
        return horizons
    if candidate.startswith("hist_rank_"):
        return candidate_horizons(candidate)
    if candidate.startswith(full_prefix) and candidate[len(full_prefix):].endswith("w"):
        try:
            horizon = int(candidate[len(full_prefix):-1])
        except ValueError as exc:
            raise ValueError(f"invalid full-universe candidate: {candidate!r}") from exc
        if horizon not in (4, 13, 26, 52, 104):
            raise ValueError("bundle contains an unregistered horizon")
        return (horizon,)
    raise ValueError(f"unsupported shadow candidate: {candidate!r}")


def _prepare_rank_features(
    live: pd.DataFrame,
    history_path: Path,
    features: list[str],
    horizons: tuple[int, ...],
) -> pd.DataFrame:
    if live["date"].nunique() != 1:
        raise ValueError("shadow runner requires exactly one live date")
    live_date = pd.to_datetime(live["date"].iloc[0], utc=True)
    warmup = live_date - pd.Timedelta(weeks=int(max(horizons) + 1))
    columns = ["numerai_ticker", "date", *features]
    date_type = pq.ParquetFile(history_path).schema_arrow.field("date").type
    if pa.types.is_timestamp(date_type):
        lower_filter: Any = warmup.to_pydatetime()
        upper_filter: Any = live_date.to_pydatetime()
    elif pa.types.is_date32(date_type) or pa.types.is_date64(date_type):
        lower_filter = warmup.date()
        upper_filter = live_date.date()
    else:
        lower_filter = warmup.strftime("%Y-%m-%d")
        upper_filter = live_date.strftime("%Y-%m-%d")
    history = pd.read_parquet(
        history_path,
        columns=columns,
        filters=[
            ("date", ">=", lower_filter),
            ("date", "<", upper_filter),
        ],
    )
    history["date"] = pd.to_datetime(history["date"], utc=True, errors="raise")
    live_part = live[["numerai_ticker", "date", *features]].copy()
    live_part["date"] = pd.to_datetime(live_part["date"], utc=True, errors="raise")
    combined = pd.concat([history, live_part], ignore_index=True)
    combined = combined.sort_values(["numerai_ticker", "date"], kind="mergesort")
    live_tickers = set(live_part["numerai_ticker"].astype(str))
    rows: list[dict[str, Any]] = []
    feature_indices = np.arange(len(features), dtype=np.int64)
    for ticker, group in combined.groupby("numerai_ticker", sort=False):
        current = group.loc[group["date"] == live_date]
        if str(ticker) not in live_tickers:
            continue
        if len(current) != 1:
            raise ValueError(f"expected exactly one live row for ticker {ticker!r}")
        row: dict[str, Any] = {"date": live_date, "numerai_ticker": str(ticker)}
        days = group["date"].array.asi8 // 86_400_000_000_000
        current_day = int(days[-1])
        values = group[features].to_numpy(dtype=np.float64)
        finite = np.isfinite(values) & (values >= 0) & (values <= 4) & (values == np.floor(values))
        current_values = values[-1]
        current_finite = finite[-1]
        for horizon in horizons:
            cutoff = current_day - (horizon - 1) * 7
            window_mask = (days >= cutoff) & (days <= current_day)
            mature = current_day - int(days[0]) >= (horizon - 1) * 7
            window_values = values[window_mask]
            window_finite = finite[window_mask]
            categories = np.where(window_finite, window_values, 0).astype(np.int8)
            encoded_bins = categories + (feature_indices * 5)[None, :]
            counts = np.bincount(
                encoded_bins[window_finite], minlength=len(features) * 5
            ).reshape(len(features), 5)
            totals = counts.sum(axis=1)
            current_categories = np.where(current_finite, current_values, 0).astype(np.int64)
            cumulative = np.cumsum(counts, axis=1)
            tied = counts[feature_indices, current_categories]
            lower = cumulative[feature_indices, current_categories] - tied
            valid_rank = (
                mature
                & (totals >= horizon)
                & current_finite
            )
            rank_values = np.full(len(features), np.nan, dtype=np.float64)
            rank_values[valid_rank] = (
                lower[valid_rank] + 0.5 * tied[valid_rank]
            ) / totals[valid_rank]
            for feature, value in zip(features, rank_values):
                row[f"{feature}__hist_rank_{horizon}w"] = value
        rows.append(row)
    ranks = pd.DataFrame(rows)
    if len(ranks) != len(live) or ranks.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError("live history-rank support is incomplete or duplicated")
    coverage_by_horizon = {}
    for horizon in horizons:
        columns = [f"{feature}__hist_rank_{horizon}w" for feature in features]
        finite = np.isfinite(ranks[columns].to_numpy(dtype=np.float64))
        coverage_by_horizon[str(horizon)] = {
            "candidate_rows": int(len(ranks)),
            "feature_count": int(len(features)),
            "finite_cells": int(finite.sum()),
            "total_cells": int(finite.size),
            "cell_coverage": float(finite.mean()) if finite.size else 0.0,
            "rows_with_any_valid_rank": int(finite.any(axis=1).sum()),
            "rows_with_all_valid_ranks": int(finite.all(axis=1).sum()),
        }
    ranks.attrs["coverage_by_horizon"] = coverage_by_horizon
    return ranks


def _prediction_frame(live: pd.DataFrame, values: np.ndarray) -> pd.DataFrame:
    result = pd.DataFrame({
        "date": live["date"].astype(str).to_numpy(),
        "numerai_ticker": live["numerai_ticker"].astype(str).to_numpy(),
        "prediction": np.asarray(values, dtype=np.float64),
    })
    if not np.isfinite(result["prediction"]).all() or not result["prediction"].between(0, 1).all():
        raise ValueError("predictor returned non-finite or out-of-range values")
    return result


def run_shadow(
    *,
    live_path: str | Path | None = None,
    contract_path: str | Path | None = None,
    feature_manifest: str | Path = DEFAULT_FEATURES,
    history_path: str | Path = ROOT / "storage/datasets/v6.0/validation.parquet",
    champion_model: str | Path = DEFAULT_CHAMPION,
    champion_predictions: str | Path | None = None,
    challenger_bundle: str | Path,
    output_dir: str | Path | None = None,
    champion_model_id: str = "champion-model",
    official_selected_count: int | None = None,
) -> dict[str, Any]:
    contract_file = resolve_contract_path(contract_path)
    live_file = resolve_live_path(live_path, contract_path=contract_file)
    manifest_file = Path(feature_manifest)
    history_file, champion_file, bundle_dir = map(Path, (history_path, champion_model, challenger_bundle))
    contract = _load_json(contract_file)
    round_data = contract.get("current_round") or {}
    round_number = int(round_data.get("number"))
    target = str(round_data.get("target"))
    if target != TARGET:
        raise ValueError(f"active contract target {target!r} is not {TARGET!r}")
    output = validate_shadow_output_path(
        resolve_output_path(output_dir, round_number=round_number)
    )
    live = pd.read_parquet(live_file)
    required = {"date", "numerai_ticker"}
    if not required.issubset(live.columns):
        raise ValueError("live parquet is missing date/numerai_ticker")
    live["date"] = pd.to_datetime(live["date"], utc=True, errors="raise")
    if live["date"].nunique() != 1:
        raise ValueError("shadow runner requires exactly one live date")
    if live.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError("live data contains duplicate date/ticker keys")
    all_features, medium_features = _feature_contract(manifest_file)
    missing_champion = sorted(set(all_features).difference(live.columns))
    if missing_champion:
        raise ValueError(f"live parquet is missing Champion features: {missing_champion[:5]}")
    bundle = load_bundle(bundle_dir)
    metadata = bundle.get("metadata") or {}
    candidate = str(metadata.get("candidate", "hist_rank_52w_plus_104w"))
    raw_subset = _raw_subset_features(metadata)
    horizons = () if raw_subset is not None else _bundle_horizons(candidate, metadata.get("horizons_weeks"))
    # Targets and benchmark columns are deliberately excluded from both inputs.
    champion_input = live[["date", "numerai_ticker", *all_features]].copy()
    champion_snapshot_file = Path(champion_predictions) if champion_predictions is not None else None
    champion_snapshot_manifest = None
    if champion_snapshot_file is not None:
        champion_snapshot, champion_snapshot_manifest = load_shadow_snapshot(
            champion_snapshot_file,
            round_number=round_number,
            target=target,
            dataset_version="v6.0",
            model_version=sha256_file(champion_file),
            source_data_hash=sha256_file(live_file),
            feature_schema_hash=_feature_schema_hash(all_features),
            model_id=champion_model_id,
        )
        champion_snapshot["date"] = champion_snapshot["date"].astype(str)
        live_keys = pd.MultiIndex.from_frame(
            live[["date", "numerai_ticker"]].assign(date=live["date"].astype(str))
        )
        snapshot_keys = pd.MultiIndex.from_frame(
            champion_snapshot[["date", "numerai_ticker"]]
        )
        if snapshot_keys.has_duplicates or len(snapshot_keys) != len(live_keys) or set(snapshot_keys) != set(live_keys):
            raise ValueError("Champion prediction snapshot support does not match live data")
        champion_values = (
            champion_snapshot.set_index(["date", "numerai_ticker"])
            .loc[live_keys, "prediction"]
            .to_numpy(dtype=np.float64)
        )
    else:
        # Load the protected Champion before the potentially expensive history
        # transform, so an incompatible pickle fails fast without doing
        # research work that cannot be compared.
        import cloudpickle
        with champion_file.open("rb") as stream:
            champion_predict = cloudpickle.load(stream)
    # Old bundles use the registered 16-feature scope.  Full-universe bundles
    # carry their 350-feature scope explicitly so shadow inputs match the
    # offline candidate contract without silently widening an old model.
    if raw_subset is not None:
        history_features = []
        ranks = None
        history_rank_coverage = {}
        candidate_features = raw_subset
    else:
        declared_scope = metadata.get("history_feature_scope")
        history_features = (
            [str(value) for value in declared_scope]
            if declared_scope is not None
            else _history_features()
        )
        if not history_features or len(history_features) != len(set(history_features)):
            raise ValueError("bundle history_feature_scope must be nonempty and unique")
        ranks = _prepare_rank_features(live, history_file, history_features, horizons)
        history_rank_coverage = ranks.attrs.get("coverage_by_horizon", {})
        candidate_features = list(medium_features) + [
            f"{feature}__hist_rank_{horizon}w"
            for feature in history_features
            for horizon in horizons
        ]
    bundle_features = _bundle_feature_names(bundle)
    if bundle_features != candidate_features:
        raise ValueError(
            "shadow bundle feature order does not match the live feature contract: "
            f"bundle={len(bundle_features)} expected={len(candidate_features)}"
        )
    if raw_subset is not None:
        challenger_input = live[["date", "numerai_ticker", *candidate_features]].copy()
    else:
        challenger_input = live[["date", "numerai_ticker", *list(medium_features)]].merge(
            ranks, on=["date", "numerai_ticker"], how="left", validate="one_to_one"
        )
    missing_challenger = sorted(set(candidate_features).difference(challenger_input.columns))
    if missing_challenger:
        raise ValueError(f"challenger input is missing features: {missing_challenger[:5]}")
    output.mkdir(parents=True, exist_ok=True)
    if champion_snapshot_file is None:
        champion_values = champion_predict(champion_input, None)["prediction"].to_numpy(dtype=np.float64)
    challenger_predict = make_predict(bundle["components"], bundle["weights"])
    challenger_values = challenger_predict(challenger_input, None)["prediction"].to_numpy(dtype=np.float64)
    champion_frame = _prediction_frame(live, champion_values)
    challenger_frame = _prediction_frame(live, challenger_values)
    source_hash = sha256_file(live_file)
    champion_manifest = write_shadow_snapshot(
        champion_frame,
        output / "champion_predictions.parquet",
        model_id=champion_model_id,
        model_version=sha256_file(champion_file),
        round_number=round_number,
        target=target,
        dataset_version="v6.0",
        feature_schema_hash=_feature_schema_hash(all_features),
        source_data_hash=source_hash,
    )
    challenger_manifest = write_shadow_snapshot(
        challenger_frame,
        output / "challenger_predictions.parquet",
        model_id="research-only-shadow-challenger",
        model_version=sha256_file(bundle_dir / "bundle.json"),
        round_number=round_number,
        target=target,
        dataset_version="v6.0",
        feature_schema_hash=_feature_schema_hash(candidate_features),
        source_data_hash=source_hash,
    )
    comparison = compare_prediction_snapshots(
        champion_frame, challenger_frame,
        champion_name="Champion",
        challenger_name=f"{candidate} Challenger",
    )
    comparison_path = output / "comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (output / "comparison.md").write_text(render_report(comparison), encoding="utf-8")
    summary = {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "submission_performed": False,
        "round_number": round_number,
        "target": target,
        "live_date": str(live["date"].iloc[0].date()),
        "live_rows": int(len(live)),
        "support_comparison": {
            "local_live_rows": int(len(live)),
            "official_selected_rows": official_selected_count,
            "status": (
                "not_compared" if official_selected_count is None
                else "match" if int(official_selected_count) == len(live)
                else "mismatch"
            ),
        },
        "live_sha256": source_hash,
        "live_path": str(live_file.resolve()),
        "live_schema_hash": schema_hash(live_file),
        "history_path": None if raw_subset is not None else str(history_file.resolve()),
        "history_sha256": None if raw_subset is not None else sha256_file(history_file),
        "inputs": {
            "champion_feature_count": len(all_features),
            "challenger_raw_feature_count": len(candidate_features) if raw_subset is not None else len(medium_features),
            "challenger_horizon_feature_count": len(history_features) * len(horizons),
            "horizons_weeks": list(horizons),
            "candidate": candidate,
            "input_contract": metadata.get("input_contract", "registered_temporal_v1"),
            "challenger_feature_names": candidate_features,
            "history_feature_scope": history_features,
            "history_rank_coverage_by_horizon": history_rank_coverage,
            "target_columns_excluded": sorted(column for column in live.columns if str(column).startswith("target")),
        },
        "contract_path": str(contract_file.resolve()),
        "contract_sha256": sha256_file(contract_file),
        "challenger_bundle_metadata": bundle.get("metadata", {}),
        "champion_manifest": champion_manifest,
        "champion_snapshot_input": None if champion_snapshot_file is None else str(champion_snapshot_file.resolve()),
        "challenger_manifest": challenger_manifest,
        "comparison_path": str(comparison_path.resolve()),
        "output_dir": str(output.resolve()),
        "comparison": comparison,
        "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable", "neutral_churn": "unavailable"},
        "decision": "shadow_only",
    }
    (output / "prospective_shadow_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, default=None)
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--feature-manifest", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--history", type=Path, default=ROOT / "storage/datasets/v6.0/validation.parquet")
    parser.add_argument("--champion-model", type=Path, default=DEFAULT_CHAMPION)
    parser.add_argument("--champion-predictions", type=Path, default=None)
    parser.add_argument("--challenger-bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--champion-model-id", default="champion-model")
    parser.add_argument("--official-selected-count", type=int, default=None)
    args = parser.parse_args(argv)
    summary = run_shadow(
        live_path=args.live,
        contract_path=args.contract,
        feature_manifest=args.feature_manifest,
        history_path=args.history,
        champion_model=args.champion_model,
        champion_predictions=args.champion_predictions,
        challenger_bundle=args.challenger_bundle,
        output_dir=args.output_dir,
        champion_model_id=args.champion_model_id,
        official_selected_count=args.official_selected_count,
    )
    print(json.dumps({"round": summary["round_number"], "rows": summary["live_rows"], "decision": summary["decision"], "output": summary["output_dir"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
