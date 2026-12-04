"""Fit a full-universe Unity history-rank Challenger for shadow mode.

The completed full-universe ablation evaluates 350 raw medium features plus
one causal history-rank horizon.  This trainer turns that reviewed research
artifact into a portable, research-only bundle so the live shadow runner uses
the same feature contract as the offline study.  It never uploads, submits,
stakes or changes the hosted Champion.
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
import pyarrow.parquet as pq

from competition.portable_predict import export_lgbm, save_bundle


ROOT = Path(__file__).resolve().parents[1]
FEATURE_MANIFEST = ROOT / "storage/datasets/v6.0/features.json"
EXPERIMENT = ROOT / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108"
DEFAULT_DATASET = EXPERIMENT / "datasets/unity350_hist_rank_104w.parquet"
TARGET = "target_jupiter_60"
VERSION = "full-universe-shadow-challenger-lgbm-v1"
ALLOWED_HORIZONS = (4, 13, 26, 52, 104)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def raw_features(feature_manifest: str | Path = FEATURE_MANIFEST) -> list[str]:
    payload = json.loads(Path(feature_manifest).read_text(encoding="utf-8"))
    features = [str(value) for value in payload["feature_sets"]["medium"] if str(value) != "feature_country"]
    if len(features) != 350 or len(set(features)) != 350:
        raise ValueError(f"expected 350 unique numeric medium features, found {len(features)}")
    return features


def candidate_features(horizon: int = 104, feature_manifest: str | Path = FEATURE_MANIFEST) -> list[str]:
    horizon = int(horizon)
    if horizon not in ALLOWED_HORIZONS:
        raise ValueError(f"horizon must be one of {ALLOWED_HORIZONS}")
    raw = raw_features(feature_manifest)
    return [*raw, *(f"{feature}__hist_rank_{horizon}w" for feature in raw)]


def candidate_name(horizon: int = 104) -> str:
    horizon = int(horizon)
    if horizon not in ALLOWED_HORIZONS:
        raise ValueError(f"horizon must be one of {ALLOWED_HORIZONS}")
    return f"unity350_hist_rank_{horizon}w"


def _labeled_row_indices(path: Path) -> tuple[int, np.ndarray]:
    parquet = pq.ParquetFile(path)
    target = parquet.read(columns=[TARGET]).column(TARGET).to_numpy(zero_copy_only=False)
    finite = np.isfinite(np.asarray(target, dtype=float))
    return int(parquet.metadata.num_rows), np.flatnonzero(finite)


def _read_sample(
    path: Path,
    columns: Sequence[str],
    *,
    max_rows: int,
    seed: int,
) -> tuple[pd.DataFrame, int]:
    """Read a deterministic row sample without materializing the full panel."""
    parquet = pq.ParquetFile(path)
    total_rows, labeled = _labeled_row_indices(path)
    if not len(labeled):
        raise ValueError("shadow training panel has no finite target rows")
    take = min(int(max_rows), len(labeled))
    rng = np.random.default_rng(int(seed))
    selected = np.sort(rng.choice(labeled, size=take, replace=False))
    selected_set = set(int(value) for value in selected)
    chunks: list[pd.DataFrame] = []
    offset = 0
    for group_index in range(parquet.num_row_groups):
        group_rows = int(parquet.metadata.row_group(group_index).num_rows)
        group_end = offset + group_rows
        positions = [value - offset for value in selected if offset <= value < group_end]
        if positions:
            group = parquet.read_row_group(group_index, columns=list(columns)).to_pandas()
            group_positions = np.asarray(positions, dtype=np.int64)
            chunks.append(group.iloc[group_positions].copy())
        offset = group_end
    if offset != total_rows:
        raise ValueError("parquet row-group accounting mismatch")
    if not chunks:
        raise ValueError("deterministic sample did not select any rows")
    frame = pd.concat(chunks, ignore_index=True)
    # The set check catches accidental row-order or duplicate selection changes.
    if len(frame) != len(selected_set) or len(frame) != take:
        raise ValueError("sample row count does not match the requested deterministic sample")
    return frame, len(labeled)


def fit_shadow_bundle(
    *,
    output_dir: str | Path,
    dataset: str | Path = DEFAULT_DATASET,
    horizon: int = 104,
    max_train_samples: int = 150_000,
    sample_seed: int = 20261108,
    feature_manifest: str | Path = FEATURE_MANIFEST,
    overwrite: bool = False,
) -> dict[str, Any]:
    if max_train_samples < 1:
        raise ValueError("max_train_samples must be positive")
    source = Path(dataset)
    manifest = Path(feature_manifest)
    output = Path(output_dir)
    bundle_dir = output / "inference_bundle"
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    if not source.is_file() or not manifest.is_file():
        raise FileNotFoundError("dataset and feature manifest are required")
    raw = raw_features(manifest)
    generated = [f"{feature}__hist_rank_{int(horizon)}w" for feature in raw]
    features = [*raw, *generated]
    columns = ["id", "date", "era", TARGET, *features]
    frame, available_rows = _read_sample(
        source,
        columns,
        max_rows=max_train_samples,
        seed=sample_seed,
    )
    labels = pd.to_numeric(frame.pop(TARGET), errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(labels).all() or ((labels < 0) | (labels > 1)).any():
        raise ValueError("shadow training labels must be finite and in [0, 1]")
    try:
        import lightgbm as lgb
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("lightgbm is required to fit the shadow challenger") from exc
    params = {
        "colsample_bytree": 0.5,
        "deterministic": True,
        "force_col_wise": True,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_samples": 250,
        "n_estimators": 600,
        "n_jobs": 1,
        "num_leaves": 31,
        "random_state": int(sample_seed),
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "subsample": 1.0,
        "verbosity": -1,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(frame[features], labels)
    component = export_lgbm(model, features)
    metadata = {
        "version": VERSION,
        "created_utc": _utc_now(),
        "status": "SHADOW_ONLY",
        "production_authorized": False,
        "submission_performed": False,
        "candidate": candidate_name(horizon),
        "horizons_weeks": [int(horizon)],
        "target": TARGET,
        "data_version": "v6.0",
        "training_data": str(source.resolve()),
        "training_data_sha256": _sha256(source),
        "feature_manifest": str(manifest.resolve()),
        "feature_manifest_sha256": _sha256(manifest),
        "training_rows_available": int(available_rows),
        "training_rows_used": int(len(frame)),
        "sample_seed": int(sample_seed),
        "max_train_samples": int(max_train_samples),
        "feature_count": len(features),
        "raw_feature_count": len(raw),
        "generated_feature_count": len(generated),
        "history_feature_scope": raw,
        "feature_names": features,
        "model_params": params,
        "selection_evidence": "consumed full-universe diagnostic; prospective shadow required",
        "champion_unchanged": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    save_bundle([component], [1.0], bundle_dir, metadata=metadata)
    metadata["bundle_manifest"] = str((bundle_dir / "bundle.json").resolve())
    metadata["bundle_sha256"] = _sha256(bundle_dir / "bundle.json")
    (output / "shadow_challenger.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--horizon", type=int, default=104, choices=ALLOWED_HORIZONS)
    parser.add_argument("--max-train-samples", type=int, default=150_000)
    parser.add_argument("--sample-seed", type=int, default=20261108)
    parser.add_argument("--feature-manifest", type=Path, default=FEATURE_MANIFEST)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    payload = fit_shadow_bundle(
        output_dir=args.output_dir,
        dataset=args.dataset,
        horizon=args.horizon,
        max_train_samples=args.max_train_samples,
        sample_seed=args.sample_seed,
        feature_manifest=args.feature_manifest,
        overwrite=args.overwrite,
    )
    print(json.dumps({"output_dir": str(args.output_dir), "candidate": payload["candidate"], "status": payload["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
