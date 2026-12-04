"""Fit a frozen research Challenger bundle for prospective shadow mode.

The trainer accepts only pre-registered temporal candidates from the consumed
development panel. It creates a portable research bundle; it does not upload,
submit, stake or modify the hosted Champion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from competition.multi_horizon_alpha_validation import EXP as RESEARCH_EXP, _raw_feature_scope, _feature_scope
from competition.portable_predict import export_lgbm, save_bundle
from competition.temporal_candidate import candidate_horizons


ROOT = Path(__file__).resolve().parents[1]
DATASET = RESEARCH_EXP / "multi_horizon_dataset.parquet"
CANDIDATE = "hist_rank_52w_plus_104w"
VERSION = "shadow-challenger-lgbm-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_features(candidate: str = CANDIDATE) -> list[str]:
    raw = list(_raw_feature_scope())
    history = list(_feature_scope())
    generated = [
        f"{feature}__hist_rank_{horizon}w"
        for horizon in candidate_horizons(candidate)
        for feature in history
    ]
    return raw + generated


def fit_shadow_bundle(
    *,
    output_dir: str | Path,
    dataset: str | Path = DATASET,
    candidate: str = CANDIDATE,
    max_train_samples: int = 150_000,
    sample_seed: int = 20261104,
    overwrite: bool = False,
) -> dict[str, Any]:
    if max_train_samples < 1:
        raise ValueError("max_train_samples must be positive")
    output = Path(output_dir)
    bundle_dir = output / "inference_bundle"
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    source = Path(dataset)
    if not source.is_file():
        raise FileNotFoundError(source)
    horizons = candidate_horizons(candidate)
    features = candidate_features(candidate)
    columns = ["target_jupiter_60", *features]
    frame = pd.read_parquet(source, columns=columns)
    frame = frame.loc[frame["target_jupiter_60"].notna()].reset_index(drop=True)
    if frame.empty:
        raise ValueError("shadow training panel has no labeled rows")
    available_rows = len(frame)
    labels = frame.pop("target_jupiter_60").to_numpy(dtype=np.float64)
    if not np.isfinite(labels).all() or ((labels < 0) | (labels > 1)).any():
        raise ValueError("shadow training labels must be finite and in [0, 1]")
    if len(frame) > max_train_samples:
        rng = np.random.default_rng(sample_seed)
        keep = np.sort(rng.choice(len(frame), max_train_samples, replace=False))
        frame = frame.iloc[keep].reset_index(drop=True)
        labels = labels[keep]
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
        "random_state": sample_seed,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "subsample": 1.0,
        "verbosity": -1,
    }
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
        "candidate": candidate,
        "horizons_weeks": list(horizons),
        "target": "target_jupiter_60",
        "data_version": "v6.0",
        "training_data": str(source.resolve()),
        "training_data_sha256": _sha256(source),
        "training_rows_available": int(available_rows),
        "training_rows_used": int(len(frame)),
        "sample_seed": int(sample_seed),
        "max_train_samples": int(max_train_samples),
        "feature_count": len(features),
        "raw_feature_count": len(_raw_feature_scope()),
        "generated_feature_count": len(features) - len(_raw_feature_scope()),
        "feature_names": features,
        "model_params": params,
        "selection_evidence": "consumed development diagnostic; prospective shadow required",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--candidate", default=CANDIDATE)
    parser.add_argument("--max-train-samples", type=int, default=150_000)
    parser.add_argument("--sample-seed", type=int, default=20261104)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    payload = fit_shadow_bundle(
        output_dir=args.output_dir,
        dataset=args.dataset,
        candidate=args.candidate,
        max_train_samples=args.max_train_samples,
        sample_seed=args.sample_seed,
        overwrite=args.overwrite,
    )
    print(json.dumps({"output_dir": str(args.output_dir), "candidate": payload["candidate"], "status": payload["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
