"""Compare the uploaded low-capacity recipe with the research recipe.

The experiment reuses the frozen production-panel keys and fold-local feature
lists from ``production_recipe_validation_20261112``.  The existing result is
the research-capacity arm (A); this script fits only the uploaded-capacity arm
(B) on exactly the same training and validation support.  It is a consumed
development diagnostic and has no upload, submission, staking, or promotion
path.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from competition import full_support_recipe_diagnostic as p0
from competition import production_recipe_support as support
from competition.production_recipe_validation import (
    BENCHMARK,
    P0_DIR,
    extra_path,
    read_keys,
)
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "local_research/production_recipe_validation_20261112"
VERSION = "recipe-capacity-ablation-v1"
LOW_PARAMS = {
    "n_estimators": 120,
    "learning_rate": 0.04,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 250,
    "colsample_bytree": 0.5,
    "subsample": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_state": 20261104,
    "n_jobs": 1,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
    "max_bin": 63,
}
BOOTSTRAP = {
    "block_length": 13,
    "n_resamples": 4000,
    "seed": 20261114,
    "confidence": 0.95,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _verify_base() -> dict:
    if not BASE.is_dir():
        raise FileNotFoundError(f"missing frozen base experiment: {BASE}")
    registration = json.loads((BASE / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    if registration.get("version") != "production-recipe-validation-v2":
        raise ValueError("unexpected base registration version")
    for fold in (0, 1):
        for name in ("fit.json", "result.json", "predictions.parquet"):
            if not (BASE / f"fold{fold}/{name}").is_file():
                raise FileNotFoundError(f"missing base artifact: fold{fold}/{name}")
    return registration


def _load_benchmark(ids: pd.Series) -> pd.DataFrame:
    benchmark = pd.read_parquet(BASE / "frozen/benchmark.parquet")
    ids = ids.astype(str).reset_index(drop=True)
    benchmark["id"] = benchmark["id"].astype(str)
    if benchmark.id.duplicated().any():
        raise ValueError("benchmark contains duplicate ids")
    result = benchmark.set_index("id").loc[ids.tolist()].reset_index()
    if len(result) != len(ids) or not np.array_equal(result.id.to_numpy(), ids.to_numpy()):
        raise ValueError("benchmark support/order mismatch")
    return result


def fit_low_arm(output: Path, fold: int, registration: dict) -> dict:
    import lightgbm as lgb

    folder = output / f"fold{fold}"
    folder.mkdir(parents=True, exist_ok=False)
    train_keys = read_keys(BASE, fold, "train")
    valid_keys = read_keys(BASE, fold, "validation")
    features = list(registration["folds"][fold]["features"])
    matrix = support.load_feature_matrix(train_keys, features, extra_path=extra_path(BASE))
    if matrix.dtype != np.float32 or not matrix.flags.f_contiguous or np.isinf(matrix).any():
        raise ValueError("training matrix contract failed")
    labels = train_keys[p0.TARGET].to_numpy(dtype=np.float32, copy=True)
    frame = pd.DataFrame(matrix, columns=features, copy=False)
    model = lgb.LGBMRegressor(**LOW_PARAMS)
    started = datetime.now(timezone.utc)
    model.fit(frame, labels)
    fit_seconds = (datetime.now(timezone.utc) - started).total_seconds()
    valid_matrix = support.load_feature_matrix(valid_keys, features, extra_path=extra_path(BASE))
    prediction = model.predict(valid_matrix, num_threads=1).astype(np.float64)
    if not np.isfinite(prediction).all():
        raise ValueError("low-capacity predictions are nonfinite")
    result = valid_keys.copy()
    result["prediction"] = prediction
    result.to_parquet(folder / "predictions.parquet", index=False)
    benchmark = _load_benchmark(result.id)
    metrics = evaluate_predictions(result, benchmark, prediction_col="prediction")
    per_era = per_era_scores(result, benchmark, prediction_col="prediction")
    per_era.to_csv(folder / "per_era.csv")
    payload = {
        "version": VERSION,
        "arm": "uploaded_capacity",
        "fold": fold,
        "params": LOW_PARAMS,
        "features": len(features),
        "train_rows": len(train_keys),
        "validation_rows": len(valid_keys),
        "fit_seconds": fit_seconds,
        "metrics": metrics,
        "prediction_sha256": sha256_file(folder / "predictions.parquet"),
        "support_sha256": p0.ordered_ids_hash(valid_keys.id),
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
    }
    write_json(folder / "result.json", payload)
    del model, frame, matrix, valid_matrix, result, benchmark, per_era
    gc.collect()
    return payload


def summarize(output: Path, registration: dict) -> dict:
    arms = {}
    deltas = []
    prediction_corr = []
    for fold in (0, 1):
        low = pd.read_parquet(output / f"fold{fold}/predictions.parquet")
        research = pd.read_parquet(BASE / f"fold{fold}/predictions.parquet")
        if not low.id.equals(research.id):
            raise ValueError(f"fold {fold} support/order differs between arms")
        benchmark = _load_benchmark(low.id)
        low_scores = per_era_scores(low, benchmark, prediction_col="prediction")
        research_scores = per_era_scores(research, benchmark, prediction_col="prediction")
        delta = low_scores.bmc - research_scores.bmc
        deltas.append(delta)
        prediction_corr.append(float(low.prediction.corr(research.prediction, method="spearman")))
        arms[str(fold)] = {
            "low": evaluate_predictions(low, benchmark, prediction_col="prediction"),
            "research": evaluate_predictions(research, benchmark, prediction_col="prediction"),
            "bmc_delta_mean": float(delta.mean()),
            "prediction_spearman": prediction_corr[-1],
        }
    combined_delta = pd.concat(deltas).sort_index()
    result = {
        "version": VERSION,
        "status": "COMPLETED_CONSUMED_DIAGNOSTIC",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arms": arms,
        "paired_bmc_delta_low_minus_research": moving_block_bootstrap_delta(combined_delta, **BOOTSTRAP),
        "prediction_spearman_mean": float(np.mean(prediction_corr)),
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
        "official_nmmc": None,
        "limitations": [
            "2019-2023 labels and feature choices are consumed development evidence.",
            "This isolates capacity/parameter changes on the same 1,024/date support; it does not test full 2,048/date support.",
            "BMC is contribution to the supplied public benchmark, not official NMMC.",
            "The low arm uses frozen P0 fold-local feature lists for support comparability; it is not a validation of the uploaded final feature list.",
            "No result authorizes upload, submission, staking, or Champion replacement.",
        ],
    }
    write_json(output / "summary.json", result)
    lines = [
        "# Capacity ablation on identical production panel",
        "",
        "This is a consumed-period diagnostic. Arm A is the existing research-capacity result; arm B is refit with the uploaded low-capacity parameters on exactly the same fold-local K512 features and 1,024/date support.",
        "",
        "| Fold | Research BMC | Uploaded-capacity BMC | Delta B-A | Spearman(A,B) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for fold, item in arms.items():
        lines.append(f"| {fold} | {item['research']['bmc_mean']:.9f} | {item['low']['bmc_mean']:.9f} | {item['bmc_delta_mean']:+.9f} | {item['prediction_spearman']:.6f} |")
    interval = result["paired_bmc_delta_low_minus_research"]
    lines += [
        "",
        f"Combined paired BMC delta: {interval['mean_delta']:+.9f}; 95% 13-era moving-block interval: {interval['interval']}.",
        "",
        "The result is a recipe diagnostic only. It cannot establish official NCORR/NMMC or Top 1% readiness.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m competition.recipe_capacity_ablation run --output <new-directory>",
        "```",
    ]
    (output / "experiment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    registration = _verify_base()
    output.mkdir(parents=True)
    write_json(output / "PREREGISTRATION.json", {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_experiment": str(BASE),
        "base_registration_sha256": hashlib.sha256((BASE / "PREREGISTRATION.json").read_bytes()).hexdigest(),
        "params": LOW_PARAMS,
        "primary_contrast": "uploaded-capacity arm minus research-capacity arm on identical 1024/date fold supports",
        "bootstrap": BOOTSTRAP,
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
    })
    for fold in (0, 1):
        fit_low_arm(output, fold, registration)
    result = summarize(output, registration)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
