"""Test fixed-seed LightGBM complementarity on the frozen 2,048/date OOF panel.

The experiment keeps the two chronological supports, fold-local K512 feature
lists, LightGBM recipe, target, benchmark, and scoring contract fixed.  Only
``random_state`` changes.  Each component is ranked by date before an equal
weighted blend and the blend is ranked again, matching the portable hosted
predictor.  The consumed 2019-2023 labels make this a diagnostic, never a
fresh test or an upload authorization by itself.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from competition import full_support_recipe_diagnostic as p0
from competition.portable_predict import export_lgbm
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores


ROOT = Path(__file__).resolve().parents[1]
P0_DIR = ROOT / "local_research/full_support_recipe_20261112"
DEFAULT_OUTPUT = ROOT / "local_research/seed_ensemble_diagnostic_20261119"
SEEDS = (20261104, 20261105, 20261106)
TARGET = p0.TARGET
BENCHMARK = p0.BENCHMARK
BOOTSTRAP = {"block_length": 13, "n_resamples": 4000, "seed": 20261119, "confidence": 0.95}
PARAMS = {**p0.PARAMS}
FLAGS = {"selection_eligible": False, "production_promotion": False,
         "submission_performed": False, "stake_performed": False,
         "official_nmmc": None}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value: object, *, exclusive: bool = False) -> None:
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def registration(output: Path) -> dict:
    path = output / "PREREGISTRATION.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    unsigned = dict(value)
    digest = unsigned.pop("registration_sha256")
    if canonical_hash(unsigned) != digest:
        raise ValueError("seed experiment registration hash mismatch")
    if value["seeds"] != list(SEEDS) or value["params_base"] != PARAMS:
        raise ValueError("seed experiment recipe changed")
    for path_text, expected in value["sources_sha256"].items():
        if sha256_file(Path(path_text)) != expected:
            raise ValueError(f"registered source changed: {path_text}")
    return value


def _manifest_features(fold: int) -> list[str]:
    manifest = json.loads((P0_DIR / "frozen" / f"p0_fold{fold}_manifest.json").read_text())
    return [item["feature"] for item in manifest["selected_features"]]


def _load_frozen_p0_registration() -> tuple[dict, bool]:
    """Load the immutable P0 contract without requiring its old interpreter.

    The P0 registration was created under Python 3.10.  Seed models must be
    trained with the Python 3.13 production-compatible environment, so the
    byte-for-byte data, recipe, and artifact checks remain strict while the
    historical runtime fingerprint is recorded instead of treated as a
    current-runtime requirement.
    """
    path = P0_DIR / "PREREGISTRATION.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    unsigned = dict(value)
    digest = unsigned.pop("registration_sha256")
    if (canonical_hash(unsigned) != digest or value["params"] != PARAMS
            or value["p0_gate"]["atol"] != p0.ATOL
            or value["p0_gate"]["rtol"] != p0.RTOL
            or value["cells"] != p0.CELLS):
        raise ValueError("frozen P0 registration, parameters or tolerance changed")
    for name, expected in {**value["sources_sha256"], **value["frozen_files_sha256"]}.items():
        if sha256_file(Path(name)) != expected:
            raise ValueError(f"frozen P0 file changed: {name}")
    if [fold["fold"] for fold in value["folds"]] != [0, 1]:
        raise ValueError("frozen P0 does not contain the required folds")
    current = p0.runtime()
    return value, current != value["runtime"]


def prepare(output: Path) -> dict:
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite prepared experiment: {output}")
    frozen = output / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    p0_registration, p0_runtime_differs = _load_frozen_p0_registration()
    p0.require_p0_pass(P0_DIR, p0_registration)
    source_data = Path(p0_registration["source_data"])
    benchmark_path = Path(p0.BENCHMARK_PATH)
    input_paths = [Path(__file__), source_data, benchmark_path,
                   P0_DIR / "PREREGISTRATION.json", P0_DIR / "P0_REPRODUCTION.json",
                   P0_DIR / "frozen/p0_fold0_manifest.json", P0_DIR / "frozen/p0_fold1_manifest.json",
                   P0_DIR / "predictions/original_full_reproduced.parquet",
                   ROOT / "competition/portable_predict.py", ROOT / "competition/scoring.py"]
    sources = {str(path.resolve()): sha256_file(path) for path in input_paths}
    folds = []
    for fold in (0, 1):
        train = pd.read_parquet(P0_DIR / "frozen" / f"fold{fold}_train_keys.parquet")
        valid = pd.read_parquet(P0_DIR / "frozen" / f"fold{fold}_validation_keys.parquet")
        features = _manifest_features(fold)
        if len(features) != 512 or train.id.duplicated().any() or valid.id.duplicated().any():
            raise ValueError("invalid frozen support or feature manifest")
        train.to_parquet(frozen / f"fold{fold}_train_keys.parquet", index=False)
        valid.to_parquet(frozen / f"fold{fold}_validation_keys.parquet", index=False)
        folds.append({"fold": fold, "features": features,
                      "feature_order_sha256": hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest(),
                      "train_rows": len(train), "validation_rows": len(valid),
                      "train_sha256": sha256_file(frozen / f"fold{fold}_train_keys.parquet"),
                      "validation_sha256": sha256_file(frozen / f"fold{fold}_validation_keys.parquet")})
    payload = {"version": "seed-ensemble-diagnostic-v1", "status": "PREREGISTERED_NOT_FITTED",
               "created_utc": now(), **FLAGS, "target": TARGET, "benchmark": BENCHMARK,
               "seeds": list(SEEDS), "params_base": PARAMS,
               "p0_registration_sha256": p0_registration["registration_sha256"],
               "p0_runtime_differs_from_current": p0_runtime_differs,
               "p0_frozen_runtime": p0_registration["runtime"],
               "current_runtime": p0.runtime(),
               "source_data": str(source_data.resolve()), "benchmark_path": str(benchmark_path.resolve()),
               "folds": folds, "bootstrap": BOOTSTRAP,
               "primary_contrast": "equal-weight rank blend minus seed 20261104 on identical fold OOF support",
               "blend_contract": "rank each component within date, equal-weight average, rank blend within date",
               "sources_sha256": sources,
               "limitations": [
                   "All labels are consumed 2019-2023 development labels.",
                   "This isolates random-state and component blending effects; it does not prove future NMMC.",
                   "The official Meta Model and official NMMC are unavailable offline.",
                   "A positive consumed-period result would require a prospective shadow period before promotion.",
               ]}
    payload["registration_sha256"] = canonical_hash(payload)
    write_json(output / "PREREGISTRATION.json", payload, exclusive=True)
    for name in ("models", "predictions", "results", "logs"):
        (output / name).mkdir()
    print(json.dumps({"event": "prepared", "output": str(output),
                      "registration_sha256": payload["registration_sha256"]}), flush=True)
    return payload


def _keys(output: Path, fold: int, split: str) -> pd.DataFrame:
    frame = pd.read_parquet(output / "frozen" / f"fold{fold}_{split}_keys.parquet")
    required = {"id", "date", "era", TARGET}
    if not required.issubset(frame) or frame.id.duplicated().any():
        raise ValueError("invalid frozen keys")
    return frame


def _load_matrix(path: Path, keys: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    selected = set(keys.id.astype(str))
    reader = pq.ParquetFile(path)
    pieces = []
    for batch in reader.iter_batches(columns=["id", "date", "era", TARGET, *features],
                                     batch_size=8192, use_threads=False):
        frame = batch.to_pandas()
        frame = frame.loc[frame.id.astype(str).isin(selected)]
        if not frame.empty:
            pieces.append(frame)
    if not pieces:
        raise ValueError("no feature rows matched frozen support")
    frame = pd.concat(pieces, ignore_index=True)
    frame = frame.set_index("id", verify_integrity=True).loc[keys.id].reset_index()
    if not np.array_equal(frame.id.to_numpy(), keys.id.to_numpy()):
        raise ValueError("feature rows are not aligned to frozen key order")
    matrix = np.empty((len(frame), len(features)), dtype=np.float32, order="F")
    for column, feature in enumerate(features):
        matrix[:, column] = frame[feature].to_numpy(dtype=np.float32, copy=False)
    if np.isinf(matrix).any():
        raise ValueError("features contain infinite values")
    return matrix, frame


def fit(output: Path, fold: int, seed: int) -> None:
    reg = registration(output)
    if seed not in SEEDS or fold not in (0, 1):
        raise ValueError("undeclared seed or fold")
    model_path = output / "models" / f"seed_{seed}_fold{fold}.txt"
    result_path = output / "results" / f"fit_seed_{seed}_fold{fold}.json"
    if model_path.exists() or result_path.exists():
        raise FileExistsError("fit already attempted")
    fold_info = reg["folds"][fold]
    keys = _keys(output, fold, "train")
    matrix, frame = _load_matrix(Path(reg["source_data"]), keys, fold_info["features"])
    labels = keys[TARGET].to_numpy(dtype=np.float32, copy=True)
    params = {**PARAMS, "random_state": seed}
    started = time.monotonic()
    model = lgb.LGBMRegressor(**params).fit(pd.DataFrame(matrix, columns=fold_info["features"], copy=False), labels)
    fit_seconds = time.monotonic() - started
    if model.n_estimators_ != params["n_estimators"]:
        raise ValueError("unexpected tree count")
    model.booster_.save_model(str(model_path))
    golden = model.predict(pd.DataFrame(matrix[:64], columns=fold_info["features"]), num_threads=1)
    result = {"fold": fold, "seed": seed, "params": params, "train_rows": len(keys),
              "feature_count": len(fold_info["features"]), "fit_seconds": fit_seconds,
              "model_sha256": sha256_file(model_path),
              "golden_max_abs_error": float(np.max(np.abs(golden - lgb.Booster(model_file=str(model_path)).predict(matrix[:64], num_threads=1)))),
              "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
              "registration_sha256": reg["registration_sha256"]}
    write_json(result_path, result, exclusive=True)
    print(json.dumps({"event": "fit_done", **{k: result[k] for k in ("fold", "seed", "fit_seconds", "peak_rss_bytes")}}), flush=True)


def predict(output: Path, fold: int, seed: int) -> None:
    reg = registration(output)
    fold_info = reg["folds"][fold]
    model_path = output / "models" / f"seed_{seed}_fold{fold}.txt"
    result_path = output / "predictions" / f"seed_{seed}_fold{fold}.parquet"
    if result_path.exists():
        raise FileExistsError("prediction already attempted")
    keys = _keys(output, fold, "validation")
    matrix, frame = _load_matrix(Path(reg["source_data"]), keys, fold_info["features"])
    model = lgb.Booster(model_file=str(model_path))
    prediction = np.asarray(model.predict(matrix, num_threads=1), dtype=np.float64)
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite predictions")
    result = keys.copy()
    result["cv_fold"] = fold
    result["prediction"] = prediction
    result.to_parquet(result_path, index=False)
    payload = {"fold": fold, "seed": seed, "rows": len(result),
               "prediction_sha256": sha256_file(result_path), "model_sha256": sha256_file(model_path),
               "registration_sha256": reg["registration_sha256"]}
    write_json(output / "results" / f"predict_seed_{seed}_fold{fold}.json", payload, exclusive=True)
    print(json.dumps({"event": "predict_done", **{k: payload[k] for k in ("fold", "seed", "rows")}}), flush=True)


def _ranked_blend(frame: pd.DataFrame, names: list[str], date_col: str = "date") -> pd.Series:
    ranks = frame.groupby(date_col, sort=False)[names].rank(method="average", pct=True)
    return ranks.mean(axis=1).groupby(frame[date_col], sort=False).rank(method="average", pct=True)


def summarize(output: Path) -> dict:
    reg = registration(output)
    benchmark = pd.read_parquet(Path(reg["benchmark_path"]), columns=["id", "era", BENCHMARK])
    rows = []
    all_predictions = {}
    for fold in (0, 1):
        for seed in SEEDS:
            path = output / "predictions" / f"seed_{seed}_fold{fold}.parquet"
            frame = pd.read_parquet(path)
            all_predictions[(fold, seed)] = frame
    for fold in (0, 1):
        reference = all_predictions[(fold, SEEDS[0])].copy()
        for seed in SEEDS:
            candidate = all_predictions[(fold, seed)]
            score = evaluate_predictions(candidate, benchmark, prediction_col="prediction")
            rows.append({"kind": "seed", "fold": fold, "seed": seed, **score})
        names = ["prediction"]
        blend = reference[["id", "date", "era", TARGET, "cv_fold"]].copy()
        for seed in SEEDS:
            column = f"seed_{seed}"
            blend[column] = all_predictions[(fold, seed)].prediction.to_numpy()
            names.append(column)
        blend["prediction"] = _ranked_blend(blend, names[1:]).to_numpy()
        score = evaluate_predictions(blend, benchmark, prediction_col="prediction")
        rows.append({"kind": "blend", "fold": fold, "seed": None, **score})
        blend.to_parquet(output / "predictions" / f"blend_fold{fold}.parquet", index=False)
    metrics = pd.DataFrame(rows)
    baseline = metrics.loc[(metrics.kind == "seed") & (metrics.seed == SEEDS[0])].set_index("fold")

    baseline = metrics.loc[(metrics.kind == "seed") & (metrics.seed == SEEDS[0])].set_index("fold")
    blend_rows = metrics.loc[metrics.kind == "blend"].set_index("fold")
    deltas = pd.concat([
        per_era_scores(pd.read_parquet(output / "predictions" / f"blend_fold{fold}.parquet"), benchmark)["bmc"]
        - per_era_scores(all_predictions[(fold, SEEDS[0])], benchmark)["bmc"]
        for fold in (0, 1)
    ]).sort_index()
    result = {"version": "seed-ensemble-diagnostic-v1", "status": "COMPLETED_CONSUMED_DIAGNOSTIC",
              "created_utc": now(), **FLAGS, "registration_sha256": reg["registration_sha256"],
              "metrics": rows,
              "blend_vs_seed_20261104": moving_block_bootstrap_delta(deltas, **BOOTSTRAP),
              "fold_deltas": {str(fold): float(blend_rows.loc[fold, "bmc_mean"] - baseline.loc[fold, "bmc_mean"])
                              for fold in (0, 1)},
              "seed_prediction_correlations": {str(fold): {
                  str(seed): float(all_predictions[(fold, seed)].prediction.corr(all_predictions[(fold, SEEDS[0])].prediction, method="spearman"))
                  for seed in SEEDS[1:]}
                  for fold in (0, 1)},
              "decision": "PENDING_EVIDENCE_REVIEW"}
    positive = result["blend_vs_seed_20261104"]["interval"][0] > 0 and all(v > 0 for v in result["fold_deltas"].values())
    result["decision"] = "PASS_FOR_FULL_REFIT_AND_SHADOW" if positive else "RETAIN_CURRENT_2048_CHALLENGER"
    write_json(output / "summary.json", result)
    lines = ["# Fixed-seed ensemble diagnostic", "", "This uses consumed 2019-2023 labels and is not official NMMC.", "",
             "| Fold | Seed | BMC proxy | CORR |", "|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['fold']} | {row['seed'] or 'blend'} | {row['bmc_mean']:.9f} | {row['corr_mean']:.9f} |")
    delta = result["blend_vs_seed_20261104"]
    lines += ["", f"Blend minus seed {SEEDS[0]} paired BMC delta: `{delta['mean_delta']:+.9f}`; 95% interval `{delta['interval']}`.",
              f"Decision: `{result['decision']}`.", ""]
    (output / "experiment.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"event": "summary", "decision": result["decision"],
                      "delta": result["blend_vs_seed_20261104"]}), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "fit", "predict", "summarize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    elif args.command == "fit":
        fit(output, args.fold, args.seed)
    elif args.command == "predict":
        predict(output, args.fold, args.seed)
    else:
        summarize(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
