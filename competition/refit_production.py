"""Refit the unchanged frozen recipe on mature data after its holdout check."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from competition.evaluate_final import fit_components, write_json
from competition.portable_predict import make_predict, save_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-ensemble", type=Path, required=True)
    parser.add_argument("--holdout-metrics", type=Path, required=True)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--features-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads(args.frozen_ensemble.read_text())
    tested = json.loads(args.holdout_metrics.read_text())
    digest = hashlib.sha256(args.frozen_ensemble.read_bytes()).hexdigest()
    if tested.get("frozen_selection_sha256") != digest or not tested.get("positive_holdout_corr_and_bmc"):
        raise ValueError("Production refit requires the same frozen selection with positive held-out CORR and BMC")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "refit_started.json").exists():
        raise FileExistsError("Preserve the existing production refit and its provenance")
    train = pd.read_parquet(args.training_data)
    if train.empty or train.id.duplicated().any() or train.date.max() > "2026-07-31":
        raise ValueError("Production data must have unique keys and mature labels through July 2026 at latest")
    if not np.isfinite(train.target_jupiter_60).all() or not train.target_jupiter_60.between(0, 1).all():
        raise ValueError("Unresolved or nonfinite production training labels")
    metadata = {"started_utc": pd.Timestamp.now(tz="UTC").isoformat(), "data_version": "v6.0",
                "target": "target_jupiter_60", "purpose": "production refit of unchanged frozen recipe",
                "frozen_selection_sha256": digest, "training_first_date": train.date.min(),
                "training_last_date": train.date.max(), "available_training_rows": len(train),
                "available_training_dates": int(train.date.nunique()),
                "holdout_metrics": str(args.holdout_metrics.resolve()),
                "historical_holdout_applies_to_earlier_fit_not_this_refit": True,
                "deployed": False, "release_approved": False}
    write_json(output / "refit_started.json", metadata)
    features = json.loads(args.features_json.read_text())["feature_sets"]
    components, weights, fits = fit_components(train, frozen, features)
    metadata["fit_records"] = fits
    metadata["completed_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    save_bundle(components, weights, output / "inference_bundle", metadata=metadata)
    predictor = make_predict(components, weights)
    dates = sorted(train.date.unique())[-3:]
    fixture = train.loc[train.date.isin(dates)].copy().set_index(["date", "numerai_ticker"], drop=False)
    fixture.to_parquet(output / "packaging_features.parquet")
    predictor(fixture, None).to_parquet(output / "packaging_expected.parquet")
    write_json(output / "fit_report.json", metadata)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
