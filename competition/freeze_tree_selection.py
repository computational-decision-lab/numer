"""Freeze the completed scale LightGBM run as a reproducible component recipe."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--features-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    result_path = experiment / "results/scale_winner.json"
    config_path = experiment / "configs/scale_winner.json"
    prediction_path = experiment / "predictions/scale_winner.parquet"
    data = json.loads(result_path.read_text())
    config = json.loads(config_path.read_text())
    if data["model"]["type"] != "LGBMRegressor" or data["data"]["feature_set"] != "medium":
        raise ValueError("Expected the completed medium-feature LightGBM scale run")
    predictions = pd.read_parquet(prediction_path, columns=["id", "era", "prediction"])
    if predictions.empty or predictions.id.duplicated().any() or predictions.era.max() >= 1097:
        raise ValueError("Tree OOF keys must be unique and limited to pre-2024 development eras")
    feature_sets = json.loads(args.features_json.read_text())["feature_sets"]
    feature_order = [name for name in feature_sets["medium"] if name != "feature_country"]
    selection = {
        "selected_run": "scale_winner",
        "config_path": str(config_path),
        "feature_set": "medium",
        "numeric_feature_order": feature_order,
        "model_type": data["model"]["type"],
        "model_params": data["model"]["params"],
        "max_train_samples": data["training"]["data_sampling"]["max_train_samples"],
        "sample_seed": data["training"]["data_sampling"]["sample_seed"],
        "target_col": data["data"]["target"],
        "embargo": data["data"]["embargo_eras"],
        "development_predictions": str(prediction_path),
        "development_prediction_sha256": sha256(prediction_path),
        "config_sha256": sha256(config_path),
        "source_data": data["data"]["full_data_path"],
        "oof_rows": len(predictions),
        "oof_eras": int(predictions.era.nunique()),
        "holdout_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(selection, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "run": selection["selected_run"],
                      "oof_rows": selection["oof_rows"], "oof_eras": selection["oof_eras"],
                      "features": len(feature_order)}, indent=2))


if __name__ == "__main__":
    main()
