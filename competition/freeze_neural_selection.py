"""Attach immutable OOF/config provenance to the selected neural seed ensemble."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    frozen_path = experiment / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text())
    selected_run = frozen["selected_run"]
    config_path = experiment / "configs" / f"{selected_run}.py"
    config = runpy.run_path(str(config_path))["CONFIG"]
    prediction_path = experiment / "predictions/development_ensemble.parquet"
    predictions = pd.read_parquet(prediction_path, columns=["id", "era", "target_jupiter_60", "prediction"])
    params = config["model"]["params"]
    if (config["data"]["feature_set"] != frozen["feature_set"]
            or params != frozen["params"] or params["random_state"] != 1337):
        raise ValueError("Selected neural config differs from its frozen development recipe")
    if (predictions.empty or predictions.id.duplicated().any()
            or not predictions.era.astype(int).between(836, 1096).all()):
        raise ValueError("Neural ensemble OOF must have unique ids in development eras only")
    values = predictions.prediction.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Neural OOF must be the finite within-date percentile-rank average of its seeds")
    selection = {
        **frozen,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "development_predictions": str(prediction_path),
        "development_prediction_sha256": sha256(prediction_path),
        "development_prediction_semantics": "mean_within_date_percentile_rank_across_seeds",
        "oof_rows": len(predictions),
        "oof_eras": int(predictions.era.nunique()),
        "source_frozen_selection_sha256": sha256(frozen_path),
        "holdout_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(selection, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "run": selected_run,
                      "oof_rows": len(predictions), "oof_eras": int(predictions.era.nunique()),
                      "seeds": selection["ensemble_seeds"]}, indent=2))


if __name__ == "__main__":
    main()
