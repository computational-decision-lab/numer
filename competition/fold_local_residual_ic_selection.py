#!/usr/bin/env python3
"""Fold-local residual-IC feature selection for consumed v6 development data.

``select`` writes training-only rankings and K-specific manifests. ``run``
additionally fits the fixed LightGBM diagnostic for each feasible K. Neither
command changes production state or makes the consumed period selection-eligible.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "example-scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO / "numerai") not in sys.path:
    sys.path.insert(0, str(REPO / "numerai"))
FEATURES_JSON = REPO / "numerai/v6.0/features.json"
DATA_PATH = ROOT / "local_research/diagnostic_feature_sample_2x2_20261109/datasets/all_support.parquet"
BENCHMARK_PATH = REPO / "numerai/v6.0/jupiter_cpu/development_benchmark.parquet"
DEFAULT_OUTPUT = ROOT / "local_research/fold_local_residual_ic_selection_20261109"
TARGET = "target_jupiter_60"
BENCHMARK = "lgbm_jupiter_60"
ID_COL = "id"
ERA_COL = "era"
EMBARGO_ERAS = 13
FOLDS = (
    {"validation_start": 836, "validation_end": 939},
    {"validation_start": 940, "validation_end": 1096},
)
K_VALUES = (128, 256, 512, 768)
BASE_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.04,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 500,
    "colsample_bytree": 0.5,
    "subsample": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_state": 20261104,
    "n_jobs": 1,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_selection_manifest(
    manifest: dict[str, Any],
    *,
    allowed_features: Iterable[str],
    data_sha256: str,
    benchmark_sha256: str,
) -> list[str]:
    """Verify the immutable selection contract before any fold model fit."""
    payload = dict(manifest)
    recorded_hash = payload.pop("manifest_sha256", None)
    if not recorded_hash or _canonical_sha256(payload) != recorded_hash:
        raise ValueError("selection manifest hash mismatch")
    if manifest.get("status") != "READY_FOR_DIAGNOSTIC_FIT":
        raise ValueError("selection manifest is not ready for diagnostic fitting")
    if manifest.get("selection_eligible") is not False or manifest.get("production_promotion") is not False:
        raise ValueError("selection manifest has an invalid promotion status")
    inputs = manifest.get("inputs", {})
    if inputs.get("all_support_sha256") != data_sha256:
        raise ValueError("selection manifest data hash mismatch")
    if inputs.get("benchmark_sha256") != benchmark_sha256:
        raise ValueError("selection manifest benchmark hash mismatch")
    selected = [str(item["feature"]) for item in manifest.get("selected_features", [])]
    if len(selected) != int(manifest.get("feature_count", -1)) or len(selected) != len(set(selected)):
        raise ValueError("selection manifest feature count or uniqueness is invalid")
    allowed = set(allowed_features)
    if not selected or not set(selected).issubset(allowed):
        raise ValueError("selection manifest contains unknown or prohibited feature names")
    return selected


def _era_key(value: Any) -> tuple[int, Any]:
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def chronological_folds(
    available_eras: Iterable[Any],
    *,
    folds: Iterable[dict[str, int]] = FOLDS,
    embargo: int = EMBARGO_ERAS,
) -> list[dict[str, Any]]:
    """Mirror numerai_cv explicit-fold bounds, including its inclusive embargo."""
    if embargo < 0:
        raise ValueError("embargo must be nonnegative")
    eras = sorted({int(value) for value in available_eras}, key=_era_key)
    if not eras:
        raise ValueError("available eras are empty")
    output: list[dict[str, Any]] = []
    seen_validation: set[int] = set()
    first_era = eras[0]
    for fold_index, definition in enumerate(folds):
        start = int(definition["validation_start"])
        end = int(definition["validation_end"])
        train_start = int(definition.get("train_start", first_era))
        train_end = min(int(definition.get("train_end", start - embargo - 1)), start - embargo - 1)
        train_eras = [era for era in eras if train_start <= era <= train_end]
        validation_eras = [era for era in eras if start <= era <= end]
        if not train_eras or not validation_eras:
            raise ValueError(f"fold {fold_index} has an empty train or validation range")
        if set(validation_eras).intersection(seen_validation):
            raise ValueError("validation folds overlap")
        if max(train_eras) + embargo >= min(validation_eras):
            raise ValueError(f"fold {fold_index} violates the {embargo}-era embargo")
        seen_validation.update(validation_eras)
        output.append(
            {
                "fold": fold_index,
                "train_eras": train_eras,
                "validation_eras": validation_eras,
                "train_era_min": min(train_eras),
                "train_era_max": max(train_eras),
                "validation_era_min": min(validation_eras),
                "validation_era_max": max(validation_eras),
                "embargo_eras": embargo,
            }
        )
    return output


def benchmark_supported_training_eras(
    train_eras: Iterable[Any], benchmark_eras: Iterable[Any]
) -> list[int]:
    """Restrict residual-IC ranking to training eras with benchmark coverage."""
    available = {int(value) for value in benchmark_eras}
    return sorted({int(value) for value in train_eras}.intersection(available))


def residualized_rank_target(target: Iterable[float], benchmark: Iterable[float]) -> np.ndarray:
    """Rank target and benchmark within one era, then OLS-residualize with intercept."""
    from scipy.stats import rankdata

    target_values = np.asarray(target, dtype=np.float64)
    benchmark_values = np.asarray(benchmark, dtype=np.float64)
    if target_values.ndim != 1 or benchmark_values.ndim != 1 or target_values.shape != benchmark_values.shape:
        raise ValueError("target and benchmark must be equal-length one-dimensional arrays")
    if len(target_values) < 3 or not np.isfinite(target_values).all() or not np.isfinite(benchmark_values).all():
        raise ValueError("target and benchmark must have at least three finite observations")
    target_rank = rankdata(target_values, method="average")
    benchmark_rank = rankdata(benchmark_values, method="average")
    benchmark_centered = benchmark_rank - benchmark_rank.mean()
    target_centered = target_rank - target_rank.mean()
    denominator = float(benchmark_centered @ benchmark_centered)
    if denominator <= 0:
        raise ValueError("benchmark is constant within era")
    beta = float(benchmark_centered @ target_centered) / denominator
    residual = target_centered - beta * benchmark_centered
    if not np.isfinite(residual).all():
        raise ValueError("rank residualization produced nonfinite values")
    return residual


def per_era_feature_rank_ic(features: Any, residual_target: Iterable[float]) -> np.ndarray:
    """Return column-wise Spearman correlations against a residualized target rank."""
    from scipy.stats import rankdata

    values = np.asarray(features, dtype=np.float64)
    residual = np.asarray(residual_target, dtype=np.float64)
    if values.ndim != 2 or residual.ndim != 1 or len(values) != len(residual):
        raise ValueError("features must be a 2D matrix aligned to a 1D residual target")
    if len(residual) < 3 or not np.isfinite(residual).all():
        raise ValueError("residual target must contain at least three finite observations")
    values = values.copy()
    values[~np.isfinite(values)] = np.nan
    feature_ranks = rankdata(values, axis=0, method="average", nan_policy="omit")
    valid = np.isfinite(feature_ranks)
    counts = valid.sum(axis=0)
    safe_counts = np.maximum(counts, 1)
    # Spearman correlation uses pairwise-complete rows.  The residual target
    # must therefore be re-ranked separately for each feature's support;
    # reusing one rank vector would let omitted rows change the order statistic.
    residual_matrix = np.broadcast_to(residual[:, None], values.shape).copy()
    residual_matrix[~valid] = np.nan
    residual_ranks = rankdata(
        residual_matrix,
        axis=0,
        method="average",
        nan_policy="omit",
    )
    x_mean = np.nansum(feature_ranks, axis=0) / safe_counts
    y_sum = np.where(valid, residual_ranks, 0.0).sum(axis=0)
    y_mean = y_sum / safe_counts
    x_centered = np.where(valid, feature_ranks - x_mean, 0.0)
    y_centered = np.where(valid, residual_ranks - y_mean, 0.0)
    covariance = np.sum(x_centered * y_centered, axis=0)
    x_ss = np.sum(x_centered * x_centered, axis=0)
    y_ss = np.sum(y_centered * y_centered, axis=0)
    denominator = np.sqrt(x_ss * y_ss)
    correlations = np.full(values.shape[1], np.nan, dtype=np.float64)
    defined = (counts >= 3) & (denominator > 0)
    correlations[defined] = covariance[defined] / denominator[defined]
    return correlations


def rank_training_features(
    era_ics: pd.DataFrame,
    *,
    k_values: Iterable[int] = K_VALUES,
) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    """Rank features by abs(mean(IC)/(1+std(IC))) after early/late sign screening."""
    if era_ics.empty or era_ics.index.has_duplicates:
        raise ValueError("era IC table must have nonempty unique era index")
    if len(era_ics.index) < 2:
        raise ValueError("at least two training eras are needed for early/late stability")
    ordered = era_ics.copy()
    ordered.index = pd.Index([int(value) for value in ordered.index], name=ERA_COL)
    ordered = ordered.sort_index()
    split = len(ordered) // 2
    early, late = ordered.iloc[:split], ordered.iloc[split:]
    if early.empty or late.empty:
        raise ValueError("early/late training blocks must both contain eras")
    mean_ic = ordered.mean(axis=0, skipna=True)
    std_ic = ordered.std(axis=0, skipna=True, ddof=0)
    early_mean = early.mean(axis=0, skipna=True)
    late_mean = late.mean(axis=0, skipna=True)
    sign_agreement = (np.sign(early_mean) == np.sign(late_mean)) & (early_mean != 0) & (late_mean != 0)
    scores = pd.DataFrame(
        {
            "feature": ordered.columns.astype(str),
            "mean_ic": mean_ic.to_numpy(dtype=float),
            "ic_std": std_ic.to_numpy(dtype=float),
            "shrunk_mean_ic": (mean_ic / (1.0 + std_ic)).to_numpy(dtype=float),
            "early_mean_ic": early_mean.to_numpy(dtype=float),
            "late_mean_ic": late_mean.to_numpy(dtype=float),
            "early_late_sign_agreement": sign_agreement.to_numpy(dtype=bool),
        }
    )
    scores["eligible"] = (
        scores["early_late_sign_agreement"]
        & np.isfinite(scores["shrunk_mean_ic"])
        & np.isfinite(scores["ic_std"])
    )
    scores["selection_score"] = np.where(scores["eligible"], scores["shrunk_mean_ic"].abs(), np.nan)
    scores = scores.sort_values(
        ["eligible", "selection_score", "feature"],
        ascending=[False, False, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    eligible_features = scores.loc[scores["eligible"], "feature"].tolist()
    selections: dict[int, list[str]] = {}
    for raw_k in k_values:
        k = int(raw_k)
        if k <= 0:
            raise ValueError("K values must be positive")
        selections[k] = eligible_features[:k] if len(eligible_features) >= k else []
    return scores, selections


def _feature_columns(features_json: Path = FEATURES_JSON) -> list[str]:
    payload = json.loads(features_json.read_text(encoding="utf-8"))
    features = [str(value) for value in payload.get("feature_sets", {}).get("all", [])]
    numeric = [feature for feature in features if feature != "feature_country"]
    if not numeric or len(numeric) != len(set(numeric)):
        raise ValueError("all feature list must contain unique numeric feature names")
    return numeric


def validate_inputs(
    data_path: Path = DATA_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
    features_json: Path = FEATURES_JSON,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    data_path, benchmark_path, features_json = map(Path, (data_path, benchmark_path, features_json))
    for path in (data_path, benchmark_path, features_json):
        if not path.is_file():
            raise FileNotFoundError(path)
    features = _feature_columns(features_json)
    data_schema = set(pq.ParquetFile(data_path).schema.names)
    benchmark_schema = set(pq.ParquetFile(benchmark_path).schema.names)
    required_data = {ID_COL, ERA_COL, TARGET, *features}
    required_benchmark = {ID_COL, ERA_COL, BENCHMARK}
    if missing := sorted(required_data - data_schema):
        raise ValueError(f"all_support dataset misses required columns: {missing[:10]}")
    if missing := sorted(required_benchmark - benchmark_schema):
        raise ValueError(f"benchmark misses required columns: {missing}")
    support = pd.read_parquet(data_path, columns=[ERA_COL])
    benchmark_eras = set(
        pd.read_parquet(benchmark_path, columns=[ERA_COL])[ERA_COL].astype(int).unique()
    )
    fold_metadata = chronological_folds(support[ERA_COL].unique())
    for fold in fold_metadata:
        selection_eras = benchmark_supported_training_eras(fold["train_eras"], benchmark_eras)
        if len(selection_eras) < 2:
            raise ValueError(f"fold {fold['fold']} has fewer than two benchmark-supported training eras")
    return {
        "version": "fold-local-residual-ic-v1",
        "data_path": str(data_path.resolve()),
        "data_sha256": sha256_file(data_path),
        "benchmark_path": str(benchmark_path.resolve()),
        "benchmark_sha256": sha256_file(benchmark_path),
        "features_json": str(features_json.resolve()),
        "features_json_sha256": sha256_file(features_json),
        "feature_count": len(features),
        "benchmark_era_min": int(min(benchmark_eras)),
        "benchmark_era_max": int(max(benchmark_eras)),
        "benchmark_era_count": int(len(benchmark_eras)),
        "residual_ic_support_policy": "training eras intersected with public benchmark eras; model fit retains full fold training support",
        "target": TARGET,
        "benchmark_column": BENCHMARK,
        "folds": [
            {key: value for key, value in fold.items() if key not in {"train_eras", "validation_eras"}}
            | {"train_era_count": len(fold["train_eras"]), "validation_era_count": len(fold["validation_eras"])}
            for fold in fold_metadata
        ],
        "period_status": "consumed_development_diagnostic",
        "selection_eligible": False,
    }


def _benchmark_by_id(path: Path) -> pd.DataFrame:
    benchmark = pd.read_parquet(path, columns=[ID_COL, ERA_COL, BENCHMARK])
    benchmark[ID_COL] = benchmark[ID_COL].astype("string")
    if benchmark[ID_COL].isna().any() or benchmark[ID_COL].duplicated().any():
        raise ValueError("benchmark contains null or duplicate ids")
    return benchmark.set_index(ID_COL, verify_integrity=True)


def _era_frame(data_path: Path, era: int, feature_columns: list[str]) -> pd.DataFrame:
    columns = [ID_COL, ERA_COL, TARGET, *feature_columns]
    frame = pd.read_parquet(data_path, columns=columns, filters=[(ERA_COL, "=", int(era))])
    if frame.empty:
        raise ValueError(f"all_support has no rows for era {era}")
    frame[ID_COL] = frame[ID_COL].astype("string")
    if frame[ID_COL].isna().any() or frame[ID_COL].duplicated().any():
        raise ValueError(f"all_support contains null or duplicate ids in era {era}")
    if not (frame[ERA_COL].astype(int) == int(era)).all():
        raise ValueError(f"all_support era filter returned unexpected rows for era {era}")
    return frame


def compute_training_era_ics(
    *,
    data_path: Path,
    benchmark_path: Path,
    feature_columns: list[str],
    train_eras: Iterable[int],
) -> pd.DataFrame:
    """Compute IC per training era after strict ID/era benchmark alignment."""
    benchmark = _benchmark_by_id(benchmark_path)
    rows: list[np.ndarray] = []
    eras: list[int] = []
    for era in sorted({int(value) for value in train_eras}):
        frame = _era_frame(data_path, era, feature_columns)
        aligned = benchmark.reindex(frame[ID_COL])
        if aligned[BENCHMARK].isna().any():
            raise ValueError(f"benchmark does not cover every all_support id in era {era}")
        if not np.array_equal(frame[ERA_COL].astype(str).to_numpy(), aligned[ERA_COL].astype(str).to_numpy()):
            raise ValueError(f"benchmark era mismatch for all_support era {era}")
        target = pd.to_numeric(frame[TARGET], errors="coerce").to_numpy(dtype=float)
        benchmark_values = pd.to_numeric(aligned[BENCHMARK], errors="coerce").to_numpy(dtype=float)
        if (
            not np.isfinite(target).all()
            or not np.isfinite(benchmark_values).all()
            or not ((target >= 0.0).all() and (target <= 1.0).all())
        ):
            raise ValueError(f"invalid target/benchmark in training era {era}")
        residual = residualized_rank_target(target, benchmark_values)
        feature_values = frame[feature_columns].to_numpy(dtype=np.float64, copy=False)
        rows.append(per_era_feature_rank_ic(feature_values, residual))
        eras.append(era)
    return pd.DataFrame(rows, index=pd.Index(eras, name=ERA_COL), columns=feature_columns)


def _write_selection_artifacts(
    *,
    output_dir: Path,
    fold: dict[str, Any],
    selection_eras: list[int],
    scores: pd.DataFrame,
    selections: dict[int, list[str]],
    input_contract: dict[str, Any],
) -> list[dict[str, Any]]:
    manifests_dir = output_dir / "manifests"
    rankings_dir = output_dir / "rankings"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    rankings_dir.mkdir(parents=True, exist_ok=True)
    ranking_path = rankings_dir / f"fold_{fold['fold']}_training_ic.csv"
    if ranking_path.exists():
        raise FileExistsError(f"refusing to overwrite {ranking_path}")
    scores.to_csv(ranking_path, index=False, float_format="%.12g")
    ranking_hash = sha256_file(ranking_path)
    eligible_count = int(scores["eligible"].sum())
    results = []
    for k, selected_features in selections.items():
        available = len(selected_features) == k
        selected_scores = scores.set_index("feature").loc[selected_features] if available else scores.iloc[0:0]
        payload: dict[str, Any] = {
            "version": "fold-local-residual-ic-selection-manifest-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "READY_FOR_DIAGNOSTIC_FIT" if available else "INSUFFICIENT_STABLE_FEATURES",
            "period_status": "consumed_development_diagnostic",
            "selection_eligible": False,
            "production_promotion": False,
            "submission_performed": False,
            "stake_performed": False,
            "fold": int(fold["fold"]),
            "train_era_min": int(fold["train_era_min"]),
            "train_era_max": int(fold["train_era_max"]),
            "train_era_count": len(fold["train_eras"]),
            "train_eras": [int(value) for value in fold["train_eras"]],
            "selection_era_min": int(min(selection_eras)),
            "selection_era_max": int(max(selection_eras)),
            "selection_era_count": len(selection_eras),
            "selection_eras": [int(value) for value in selection_eras],
            "validation_era_min": int(fold["validation_era_min"]),
            "validation_era_max": int(fold["validation_era_max"]),
            "validation_era_count": len(fold["validation_eras"]),
            "validation_eras": [int(value) for value in fold["validation_eras"]],
            "embargo_eras": int(fold["embargo_eras"]),
            "target": TARGET,
            "benchmark_column": BENCHMARK,
            "feature_count": int(k),
            "eligible_feature_count": eligible_count,
            "selection_method": {
                "per_era_target": "average_rank(target) residualized by OLS with intercept on average_rank(lgbm_jupiter_60)",
                "per_era_feature_ic": "Spearman rank correlation(feature, residualized ranked target)",
                "shrinkage_score": "mean(IC) / (1 + population_std(IC))",
                "ranking": "descending absolute shrinkage score, feature name ascending for ties",
                "stability_gate": "nonzero early-half and late-half training-era mean ICs must have equal signs",
                "block_split": "sorted unique training eras split at floor(n_eras / 2)",
            },
            "selected_features": [
                {
                    "feature": str(feature),
                    "mean_ic": float(selected_scores.loc[feature, "mean_ic"]),
                    "ic_std": float(selected_scores.loc[feature, "ic_std"]),
                    "shrunk_mean_ic": float(selected_scores.loc[feature, "shrunk_mean_ic"]),
                    "selection_score": float(selected_scores.loc[feature, "selection_score"]),
                    "early_mean_ic": float(selected_scores.loc[feature, "early_mean_ic"]),
                    "late_mean_ic": float(selected_scores.loc[feature, "late_mean_ic"]),
                }
                for feature in selected_features
            ],
            "ranking_path": str(ranking_path.resolve()),
            "ranking_sha256": ranking_hash,
            "inputs": input_contract,
        }
        payload["manifest_sha256"] = _canonical_sha256(payload)
        manifest_path = manifests_dir / f"fold_{fold['fold']}_k{k}.json"
        if manifest_path.exists():
            raise FileExistsError(f"refusing to overwrite {manifest_path}")
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        results.append(payload)
    return results


def select_features(
    *,
    data_path: Path = DATA_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
    features_json: Path = FEATURES_JSON,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    data_path, benchmark_path, features_json, output_dir = map(
        lambda value: Path(value).expanduser().resolve(),
        (data_path, benchmark_path, features_json, output_dir),
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty research output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = validate_inputs(data_path, benchmark_path, features_json)
    features = _feature_columns(features_json)
    all_eras = pd.read_parquet(data_path, columns=[ERA_COL])[ERA_COL].unique()
    folds = chronological_folds(all_eras)
    fold_results = []
    for fold in folds:
        benchmark_eras = set(
            pd.read_parquet(benchmark_path, columns=[ERA_COL])[ERA_COL].astype(int).unique()
        )
        selection_eras = benchmark_supported_training_eras(fold["train_eras"], benchmark_eras)
        print(
            json.dumps(
                {
                    "event": "training_only_feature_selection_started",
                    "fold": fold["fold"],
                    "train_era_min": fold["train_era_min"],
                    "train_era_max": fold["train_era_max"],
                    "train_era_count": len(fold["train_eras"]),
                    "selection_era_min": min(selection_eras),
                    "selection_era_max": max(selection_eras),
                    "selection_era_count": len(selection_eras),
                }
            ),
            flush=True,
        )
        era_ics = compute_training_era_ics(
            data_path=data_path,
            benchmark_path=benchmark_path,
            feature_columns=features,
            train_eras=selection_eras,
        )
        scores, selections = rank_training_features(era_ics)
        manifests = _write_selection_artifacts(
            output_dir=output_dir,
            fold=fold,
            selection_eras=selection_eras,
            scores=scores,
            selections=selections,
            input_contract={
                "all_support_sha256": contract["data_sha256"],
                "benchmark_sha256": contract["benchmark_sha256"],
                "features_json_sha256": contract["features_json_sha256"],
            },
        )
        fold_results.append(
            {
                "fold": fold["fold"],
                "eligible_feature_count": int(scores["eligible"].sum()),
                "selection_era_min": min(selection_eras),
                "selection_era_max": max(selection_eras),
                "selection_era_count": len(selection_eras),
                "manifests": [
                    {
                        "k": item["feature_count"],
                        "status": item["status"],
                        "selected_count": len(item["selected_features"]),
                        "manifest_path": str((output_dir / "manifests" / f"fold_{fold['fold']}_k{item['feature_count']}.json").resolve()),
                        "manifest_sha256": item["manifest_sha256"],
                    }
                    for item in manifests
                ],
            }
        )
    summary = {
        "version": "fold-local-residual-ic-selection-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "selection_complete_diagnostic_only",
        "period_status": "consumed_development_diagnostic",
        "selection_eligible": False,
        "training_sweep_run": False,
        "target": TARGET,
        "benchmark_column": BENCHMARK,
        "k_values": list(K_VALUES),
        "folds": fold_results,
        "input_contract": contract,
        "output_dir": str(output_dir),
    }
    summary_path = output_dir / "selection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _load_fold_matrix(
    data_path: Path,
    eras: list[int],
    features: list[str],
) -> pd.DataFrame:
    columns = [ID_COL, ERA_COL, TARGET, *features]
    frame = pd.read_parquet(data_path, columns=columns, filters=[(ERA_COL, "in", eras)])
    if frame.empty or frame[ID_COL].isna().any() or frame[ID_COL].duplicated().any():
        raise ValueError("fold data is empty or contains null/duplicate IDs")
    present = set(frame[ERA_COL].astype(int).unique())
    if present != set(eras):
        raise ValueError(f"fold era coverage mismatch; expected {len(eras)}, got {len(present)}")
    frame[ID_COL] = frame[ID_COL].astype("string")
    target = pd.to_numeric(frame[TARGET], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(target).all() or not ((target >= 0.0).all() and (target <= 1.0).all()):
        raise ValueError("fold targets must be finite and in [0, 1]")
    return frame


def fit_selected_models(
    *,
    selection_summary: dict[str, Any],
    data_path: Path,
    benchmark_path: Path,
    output_dir: Path,
    features_json: Path = FEATURES_JSON,
) -> dict[str, Any]:
    """Fit feasible K candidates with each fold's own feature manifest."""
    import lightgbm as lgb

    from competition.scoring import evaluate_predictions

    output_dir = Path(output_dir)
    contract = selection_summary.get("input_contract", {})
    data_hash = sha256_file(data_path)
    benchmark_hash = sha256_file(benchmark_path)
    features_hash = sha256_file(features_json)
    if contract.get("data_sha256") != data_hash or contract.get("benchmark_sha256") != benchmark_hash:
        raise ValueError("selection summary input hashes do not match current data")
    if contract.get("features_json_sha256") != features_hash:
        raise ValueError("selection summary feature metadata hash does not match")
    allowed_features = _feature_columns(Path(features_json))
    folds = chronological_folds(pd.read_parquet(data_path, columns=[ERA_COL])[ERA_COL].unique())
    prediction_dir = output_dir / "predictions"
    result_dir = output_dir / "results"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    benchmark = pd.read_parquet(benchmark_path, columns=[ID_COL, ERA_COL, BENCHMARK])
    benchmark[ID_COL] = benchmark[ID_COL].astype("string")
    fold_payloads: dict[int, dict[str, Any]] = {}
    for fold in folds:
        fold_payloads[fold["fold"]] = {}
        for k in K_VALUES:
            manifest_path = output_dir / "manifests" / f"fold_{fold['fold']}_k{k}.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["status"] != "READY_FOR_DIAGNOSTIC_FIT":
                break
            selected = validate_selection_manifest(
                manifest,
                allowed_features=allowed_features,
                data_sha256=data_hash,
                benchmark_sha256=benchmark_hash,
            )
            if len(selected) != k:
                raise ValueError(f"fold {fold['fold']} manifest does not contain K={k} features")
            ranking_path = Path(manifest["ranking_path"])
            if not ranking_path.is_file() or sha256_file(ranking_path) != manifest["ranking_sha256"]:
                raise ValueError(f"fold {fold['fold']} ranking file hash mismatch")
            fold_payloads[fold["fold"]][k] = manifest
    feasible_ks = [
        k for k in K_VALUES if all(k in payload for payload in fold_payloads.values())
    ]
    if not feasible_ks:
        raise ValueError("no K has enough stable features in both folds; selection manifests are preserved")

    all_fold_predictions: dict[int, list[pd.DataFrame]] = {k: [] for k in feasible_ks}
    for fold in folds:
        fold_idx = fold["fold"]
        max_k = max(feasible_ks)
        max_features = [item["feature"] for item in fold_payloads[fold_idx][max_k]["selected_features"]]
        train = _load_fold_matrix(data_path, fold["train_eras"], max_features)
        valid = _load_fold_matrix(data_path, fold["validation_eras"], max_features)
        train_ids = set(train[ID_COL].astype(str))
        valid_ids = set(valid[ID_COL].astype(str))
        if train_ids.intersection(valid_ids):
            raise ValueError(f"fold {fold_idx} train and validation IDs overlap")
        for k in feasible_ks:
            manifest = fold_payloads[fold_idx][k]
            selected = [item["feature"] for item in manifest["selected_features"]]
            model = lgb.LGBMRegressor(**BASE_PARAMS)
            model.fit(train[selected], train[TARGET])
            predictions = np.asarray(model.predict(valid[selected]), dtype=float).ravel()
            if len(predictions) != len(valid) or not np.isfinite(predictions).all():
                raise ValueError(f"fold {fold_idx} K={k} generated invalid predictions")
            manifest_hash = manifest["manifest_sha256"]
            result_frame = valid[[ID_COL, ERA_COL, TARGET]].copy()
            result_frame["prediction"] = predictions
            result_frame["cv_fold"] = fold_idx
            result_frame["selection_k"] = k
            result_frame["feature_manifest_sha256"] = manifest_hash
            all_fold_predictions[k].append(result_frame)
            del model
        del train, valid

    results = []
    for k, frames in all_fold_predictions.items():
        predictions = pd.concat(frames, ignore_index=True)
        if predictions[ID_COL].duplicated().any():
            raise ValueError(f"K={k} produced duplicate OOF ids")
        prediction_path = prediction_dir / f"residual_ic_k{k}.parquet"
        predictions.to_parquet(prediction_path, index=False, compression="zstd")
        metrics = evaluate_predictions(predictions, benchmark)
        result = {
            "version": "fold-local-residual-ic-model-result-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "consumed_development_diagnostic",
            "selection_eligible": False,
            "production_promotion": False,
            "submission_performed": False,
            "stake_performed": False,
            "target": TARGET,
            "benchmark_column": BENCHMARK,
            "feature_count": k,
            "folds": [
                {
                    "fold": fold["fold"],
                    "train_era_min": fold["train_era_min"],
                    "train_era_max": fold["train_era_max"],
                    "validation_era_min": fold["validation_era_min"],
                    "validation_era_max": fold["validation_era_max"],
                    "manifest_sha256": fold_payloads[fold["fold"]][k]["manifest_sha256"],
                }
                for fold in folds
            ],
            "metrics_vs_public_benchmark": metrics,
            "prediction_path": str(prediction_path.resolve()),
            "prediction_sha256": sha256_file(prediction_path),
            "interpretation": {
                "bmc_is_official_nmmc": False,
                "period_is_fresh_independent_test": False,
                "official_nmmc_available": False,
            },
        }
        result_path = result_dir / f"residual_ic_k{k}.json"
        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        results.append(result)
    summary = {
        "version": "fold-local-residual-ic-training-summary-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "training_complete_consumed_development_diagnostic",
        "selection_eligible": False,
        "production_promotion": False,
        "results": [
            {
                "feature_count": result["feature_count"],
                "corr_mean": result["metrics_vs_public_benchmark"]["corr_mean"],
                "bmc_mean": result["metrics_vs_public_benchmark"]["bmc_mean"],
                "prediction_path": result["prediction_path"],
                "prediction_sha256": result["prediction_sha256"],
            }
            for result in results
        ],
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "select", "fit", "run"))
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--features-json", type=Path, default=FEATURES_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.command == "validate":
        result = validate_inputs(args.data, args.benchmark, args.features_json)
    elif args.command == "fit":
        selection_path = args.output_dir / "selection_summary.json"
        if not selection_path.is_file():
            raise FileNotFoundError(f"selection summary is missing: {selection_path}")
        result = json.loads(selection_path.read_text(encoding="utf-8"))
        result["training"] = fit_selected_models(
            selection_summary=result,
            data_path=args.data,
            benchmark_path=args.benchmark,
            features_json=args.features_json,
            output_dir=args.output_dir,
        )
    else:
        result = select_features(
            data_path=args.data,
            benchmark_path=args.benchmark,
            features_json=args.features_json,
            output_dir=args.output_dir,
        )
        if args.command == "run":
            result["training"] = fit_selected_models(
                selection_summary=result,
                data_path=args.data,
                benchmark_path=args.benchmark,
                features_json=args.features_json,
                output_dir=args.output_dir,
            )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
