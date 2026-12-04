"""Frozen P0 plus eligible 52-week slopes: exactly two research-only fits.

No upload, submission, account or production operations exist in this module.
Preparation only freezes provenance and key/coverage checks. Each fit and each
prediction runs in a new process, preserving the original sampled P0 support.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition import full_support_recipe_diagnostic as p0
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores

ROOT = p0.ROOT
P0 = p0.DEFAULT_OUTPUT
DEFAULT_OUTPUT = ROOT / "local_research/p0_slope_validation_20261112"
SLOPE_ROOT = ROOT / "local_research/multi_horizon_alpha_v3_trend_slope_350_20261108"
SLOPE_DATA = SLOPE_ROOT / "datasets/unity350_slope_52w.parquet"
SLOPE_MANIFEST = Path(str(SLOPE_DATA) + ".manifest.json")
TILE_MANIFEST = SLOPE_ROOT / "slope_tiles/52w/manifest.json"
HYPOTHESIS = ROOT / "local_research/alpha_improvement_20261112/NEXT_STOCK_LEVEL_ALPHA_HYPOTHESIS.md"
SLOPE_SHA = "72815ecb89be79b28c448cbcbf63218ffd333dddc071c1b6894eb8d127933c35"
TILE_SHA = "4d038348308118687f56587111d609efff127e4b53ab2ec67c15e1e015eb3299"
VERSION = "p0-eligible-52w-slope-v1"
CANDIDATE = "p0_plus_eligible_slope_52w"
TARGET = p0.TARGET
JOIN_COLUMNS = p0.KEY_COLUMNS
GIB = 1024 ** 3
SUFFIX = "__slope_52w"
APPEND_COUNTS = {0: 128, 1: 129}
APPEND_HASHES = {
    0: "eb476e4af9e560545c1a7e3227b6fb9b731effd6a19ff054baaa0511aa2bb676",
    1: "00b7e4081e8a7182b492bed1653f9430ff0fb9942d3ce4ad1dde33dc792d9790",
}
PRIMARY = {"metric": "raw_bmc_proxy", "block_length": 13, "n_resamples": 4000,
           "seed": 20261112, "confidence": .95}
FLAGS = {"selection_eligible": False, "production_promotion": False,
         "submission_performed": False, "stake_performed": False, "official_nmmc": None}
LIMITATIONS = [
    "Consumed 2019-2023 development evidence; neither a fresh test nor Top1% evidence.",
    "Original P0 sampled support is 2048 stocks per era, not weekly1024 or full Classic support.",
    "Raw BMC proxy is not neutralized NBMC or official NMMC; no official Meta Model is available.",
    "13-era embargo is a declared historical maturity approximation, not proof of label publication timestamps.",
    "Appending slopes changes colsample_bytree sampling; this compares frozen augmented recipes, not intrinsic feature value.",
    "The 52-week hypothesis follows prior exploration; bootstrap cannot undo selection or prior data reuse.",
    "Slopes are anonymous feature bins/week; constant-two values remain finite and are not presumed missing.",
    "Materialized slope history ends in 2023; live shadow needs separately audited recent PIT history.",
    "A positive development result permits more research only, never production promotion or submission.",
]


def paths(output, fold):
    if fold not in (0, 1):
        raise ValueError("only two declared folds are permitted")
    base = Path(output)
    return {"model": base / "models" / f"fold{fold}.txt",
            "golden": base / "models" / f"fold{fold}_golden.npz",
            "fit": base / "results" / f"fold{fold}_fit.json",
            "predict": base / "results" / f"fold{fold}_predict.json",
            "prediction": base / "predictions" / f"fold{fold}.parquet",
            "fit_attempt": base / "attempts" / f"fold{fold}_fit.json",
            "predict_attempt": base / "attempts" / f"fold{fold}_predict.json"}


def eligible_features(raw_features, slope_source_features, fold):
    if fold not in (0, 1) or len(raw_features) != 512 or len(set(raw_features)) != 512:
        raise ValueError("only the frozen K512 fold recipes are legal")
    available = set(slope_source_features)
    appended = [feature + SUFFIX for feature in raw_features if feature in available]
    if len(appended) != APPEND_COUNTS[fold] or p0.ordered_ids_hash(appended) != APPEND_HASHES[fold]:
        raise ValueError("eligible slope scope/order differs from the frozen 128/129 rule")
    return [*raw_features, *appended], appended


def memory_preflight(rows, columns):
    snapshot = p0.resources()
    matrix_bytes = int(rows) * int(columns) * 4
    required = 2 * matrix_bytes + 3 * GIB
    available = int(snapshot.get("MemAvailable_bytes", 0))
    for prefix in ("cgroup_", "process_cgroup_"):
        limit, current = snapshot.get(prefix + "memory.max"), snapshot.get(prefix + "memory.current")
        if str(limit).isdigit() and str(current).isdigit():
            available = min(available, max(0, int(limit) - int(current)))
    as_limit = snapshot.get("rlimit_as", [-1])[0]
    if available < required or (as_limit != -1 and as_limit < required):
        raise MemoryError("insufficient memory headroom; no downsizing or automatic retry")
    return {"matrix_bytes": matrix_bytes, "required_available_bytes": required,
            "effective_available_bytes": available, "resources": snapshot}


def aligned_slopes(expected, slopes, features):
    """One-to-one ID join, requiring exact metadata, preserving expected order."""
    if list(slopes.columns) != [*JOIN_COLUMNS, *features]:
        raise ValueError("unexpected slope columns or order")
    p0.exact_support(slopes, expected, include_fold=False)
    aligned = slopes.set_index("id", verify_integrity=True).loc[expected.id].reset_index()
    p0.exact_support(aligned, expected, ordered=True, include_fold=False)
    if any(aligned[f].dtype != np.dtype("float32") for f in features):
        raise ValueError("slopes must preserve native float32 values")
    if any(np.isinf(aligned[f].to_numpy(copy=False)).any() for f in features):
        raise ValueError("infinite slope feature values")
    return aligned


def load_slope_lookup(slope_path, expected, features, eras):
    frame = pd.read_parquet(slope_path, columns=[*JOIN_COLUMNS, *features],
                            filters=[("era", "in", eras)], use_threads=False)
    return aligned_slopes(expected, frame, features)


def coverage(frame, features):
    """Count actual masks; equal null counts are never treated as equal masks."""
    count = np.zeros(len(frame), dtype=np.uint16)
    by_feature = {}
    first = None
    masks_identical = True
    for feature in features:
        values = frame[feature].to_numpy(copy=False)
        if np.isinf(values).any():
            raise ValueError("infinite slope values")
        mask = np.isfinite(values)
        by_feature[feature] = {"finite_rows": int(mask.sum()), "missing_rows": int((~mask).sum())}
        count += mask
        if first is None:
            first = mask
        elif not np.array_equal(first, mask):
            masks_identical = False
    labels = np.where(count == len(features), "finite_history",
                      np.where(count == 0, "missing_history", "partial_history"))
    return {"rows": len(frame), "features": len(features), "per_feature": by_feature,
            "masks_identical": masks_identical,
            "cohort_rows": {name: int((labels == name).sum()) for name in
                            ("finite_history", "missing_history", "partial_history")}}, labels


def augmented_batches(raw_path, expected, raw_features, slopes, slope_features, eras,
                      batch_size=p0.BATCH_SIZE):
    offset = 0
    for raw in p0.feature_batches(raw_path, eras, raw_features, batch_size=batch_size):
        end = offset + len(raw)
        p0.exact_support(raw, expected.iloc[offset:end], ordered=True, include_fold=False)
        tail = slopes.iloc[offset:end]
        p0.exact_support(tail, raw, ordered=True, include_fold=False)
        matrix = np.empty((len(raw), len(raw_features) + len(slope_features)), dtype=np.float32, order="F")
        for j, feature in enumerate(raw_features):
            if raw[feature].dtype not in (np.dtype("int8"), np.dtype("float32")):
                raise ValueError("raw feature dtype drift")
            matrix[:, j] = raw[feature].to_numpy(copy=False)
        for j, feature in enumerate(slope_features, len(raw_features)):
            matrix[:, j] = tail[feature].to_numpy(copy=False)
        if np.isinf(matrix).any():
            raise ValueError("infinite augmented values")
        yield raw[JOIN_COLUMNS].reset_index(drop=True), matrix
        offset = end
    if offset != len(expected):
        raise ValueError("incomplete original P0 physical support")


def _p0_verified():
    registration = p0.load_registration(P0)
    gate = p0.require_p0_pass(P0, registration)
    if not gate["passed"]:
        raise ValueError("original P0 reproduction failed")
    return registration


def _validate_design(registration):
    if (registration.get("version") != VERSION or registration.get("candidate") != CANDIDATE
            or registration.get("target") != TARGET or registration.get("params") != p0.PARAMS
            or registration.get("primary") != PRIMARY
            or any(registration.get(k) != v for k, v in FLAGS.items())
            or [f.get("fold") for f in registration.get("folds", [])] != [0, 1]):
        raise ValueError("unsupported or modified experiment design")
    for fold in registration["folds"]:
        expected, appended = eligible_features(fold["raw_features"], registration["slope_source_features"], fold["fold"])
        if (fold["features"] != expected or fold["slope_features"] != appended
                or fold["feature_order_sha256"] != p0.ordered_ids_hash(expected)
                or fold["train_rows"] != p0.EXPECTED_TRAIN_ROWS[fold["fold"]]
                or fold["validation_rows"] != p0.EXPECTED_VALID_ROWS[fold["fold"]]
                or max(fold["train_eras"]) + 13 >= min(fold["validation_eras"])):
            raise ValueError("changed frozen fold support or feature order")


def load_registration(output):
    data = json.loads((Path(output) / "PREREGISTRATION.json").read_text())
    unsigned = dict(data)
    digest = unsigned.pop("registration_sha256")
    if p0.canonical_hash(unsigned) != digest:
        raise ValueError("registration checksum mismatch")
    _validate_design(data)
    if data["runtime"] != p0.runtime():
        raise ValueError("runtime differs from frozen P0")
    for name, digest in {**data["sources_sha256"], **data["frozen_files_sha256"]}.items():
        if p0.sha256_file(name) != digest:
            raise ValueError(f"frozen source changed: {name}")
    original = _p0_verified()
    if original["registration_sha256"] != data["p0_registration_sha256"]:
        raise ValueError("P0 registration changed")
    for fold, old in zip(data["folds"], original["folds"]):
        if (fold["raw_features"] != old["recipes"]["p0"]["features"]
                or fold["train_eras"] != old["train_eras"]
                or fold["validation_eras"] != old["validation_eras"]
                or fold["training_ids_sha256"] != old["training_ids_sha256"]
                or fold["validation_ids_sha256"] != old["validation_ids_sha256"]):
            raise ValueError("candidate drifted from immutable P0 fold")
    return data


def prepare(output=DEFAULT_OUTPUT):
    """Freeze input lineage and coverage. Never train or generate predictions."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("output directory must be new; previous experiments remain immutable")
    original = _p0_verified()
    if p0.sha256_file(SLOPE_DATA) != SLOPE_SHA or p0.sha256_file(TILE_MANIFEST) != TILE_SHA:
        raise ValueError("slope artifacts differ from reviewed hypothesis")
    tiles = json.loads(TILE_MANIFEST.read_text())
    manifest = json.loads(SLOPE_MANIFEST.read_text())
    if (tiles.get("status") != "complete" or tiles.get("horizon_weeks") != 52
            or tiles.get("target") != TARGET or manifest["output"]["sha256"] != SLOPE_SHA
            or manifest["tile_manifest"]["sha256"] != TILE_SHA):
        raise ValueError("slope lineage is incomplete")
    source_features = [f for tile in tiles["tiles"] for f in tile["features"]]
    if len(source_features) != 350 or len(set(source_features)) != 350:
        raise ValueError("slope source universe changed")
    source_paths = [SLOPE_DATA, SLOPE_MANIFEST, TILE_MANIFEST, HYPOTHESIS, Path(__file__),
                    Path(p0.__file__), ROOT / "competition/scoring.py", ROOT / "competition/multi_horizon_trend_runner.py",
                    p0.DATA_PATH, p0.BENCHMARK_PATH, P0 / "PREREGISTRATION.json",
                    P0 / "predictions/original_full_reproduced.parquet"]
    source_paths.extend(Path(tile["path"]) for tile in tiles["tiles"])
    source_paths.extend([Path(tiles["source"]["path"]), Path(tiles["sample"]["path"])])
    sources = {str(path.resolve()): p0.sha256_file(path) for path in source_paths}
    for item in [tiles["source"], tiles["sample"], *tiles["tiles"]]:
        if sources[str(Path(item["path"]).resolve())] != item["sha256"]:
            raise ValueError("reviewed slope source/tile checksum differs")
    preflight, folds = {}, []
    for old in original["folds"]:
        f = old["fold"]
        raw = old["recipes"]["p0"]["features"]
        features, appended = eligible_features(raw, source_features, f)
        fold = {k: deepcopy(v) for k, v in old.items() if k != "recipes"}
        fold.update(raw_features=raw, features=features, slope_features=appended,
                    feature_order_sha256=p0.ordered_ids_hash(features))
        preflight[str(f)] = {}
        for part, eras in (("train", old["train_eras"]), ("validation", old["validation_eras"])):
            expected = pd.read_parquet(P0 / "frozen" / f"fold{f}_{part}_keys.parquet")
            slopes = load_slope_lookup(SLOPE_DATA, expected, appended, eras)
            preflight[str(f)][part], _ = coverage(slopes, appended)
            del slopes, expected
            gc.collect()
        folds.append(fold)
    output.mkdir(parents=True)
    for subdir in ("models", "results", "predictions", "frozen", "attempts", "logs", "plots"):
        (output / subdir).mkdir()
    frozen = {}
    for f in (0, 1):
        for part in ("train", "validation"):
            target = output / "frozen" / f"fold{f}_{part}_keys.parquet"
            shutil.copyfile(P0 / "frozen" / target.name, target)
            frozen[str(target)] = p0.sha256_file(target)
    p0.write_json(output / "DATA_PREFLIGHT.json", preflight, exclusive=True)
    frozen[str(output / "DATA_PREFLIGHT.json")] = p0.sha256_file(output / "DATA_PREFLIGHT.json")
    registration = {"version": VERSION, "candidate": CANDIDATE, "created_utc": p0.now(),
                    "status": "PREPARED_NO_FITS", "target": TARGET, "params": p0.PARAMS,
                    **FLAGS, "primary": PRIMARY, "folds": folds, "runtime": original["runtime"],
                    "p0_registration_sha256": original["registration_sha256"],
                    "slope_source_features": source_features,
                    "raw_data": str(p0.DATA_PATH), "slope_data": str(SLOPE_DATA),
                    "control_predictions": str(P0 / "predictions/original_full_reproduced.parquet"),
                    "sources_sha256": sources, "frozen_files_sha256": frozen,
                    "fit_limit": 2, "fit_timeout_seconds": 3600, "predict_timeout_seconds": 900,
                    "prediction_batch_rows": p0.BATCH_SIZE,
                    "cohorts": ["finite_history", "missing_history", "partial_history"],
                    "cohort_policy": "secondary; same ID support for both treatments; undefined scores reported, never dropped",
                    "memory_policy": "2*float32 training matrix +3GiB available, no downsizing fallback",
                    "limitations": LIMITATIONS}
    _validate_design(registration)
    plan = output / "PREREGISTRATION.md"
    plan.write_text("# P0 + eligible 52-week slopes\n\n" +
                    "Exactly two candidate fits, one per frozen P0 fold; existing reproduced P0 is the control.\n\n" +
                    "The 128/129 eligible slope columns append in each fold's original K512 order. " +
                    "One-to-one ID joins must preserve raw physical order, labels and native NaNs. " +
                    "Fit separately in original Python 3.10 runtime; save booster and raw Golden fixture; " +
                    "stream validation in a new process. No automatic retry, resampling or hyperparameter search.\n\n" +
                    "Primary: candidate minus P0 mean raw BMC; paired 13-era moving blocks, 4000 resamples, " +
                    "seed20261112, 95% interval. Support:534528 OOF rows/261eras. " +
                    "Both folds and all five year means must be positive with primary interval>0 and nonnegative CORR delta " +
                    "for SUPPORTED_ON_CONSUMED_DEVELOPMENT_ONLY. Cohorts are secondary only.\n\n" +
                    "\n".join("- " + value for value in LIMITATIONS) + "\n")
    frozen[str(plan)] = p0.sha256_file(plan)
    registration["registration_sha256"] = p0.canonical_hash(registration)
    p0.write_json(output / "PREREGISTRATION.json", registration, exclusive=True)
    print(json.dumps({"event": "prepared_no_fits", "output": str(output),
                      "registration_sha256": registration["registration_sha256"]}), flush=True)
    return registration


def begin_attempt(output, fold, kind, registration):
    if kind not in ("fit", "predict"):
        raise ValueError("undeclared worker")
    ps = paths(output, fold)
    collision = ("fit_attempt", "model", "golden", "fit") if kind == "fit" else ("predict_attempt", "prediction", "predict")
    if any(ps[name].exists() for name in collision):
        raise FileExistsError("worker already attempted; preserve artifacts and stop")
    p0.write_json(ps[kind + "_attempt"], {"fold": fold, "kind": kind, "created_utc": p0.now(),
                  "pid": os.getpid(), "registration_sha256": registration["registration_sha256"]}, exclusive=True)


def fit_fold(output, fold_number):
    import lightgbm as lgb
    output = Path(output).resolve()
    registration = load_registration(output)
    fold = registration["folds"][fold_number]
    memory = memory_preflight(fold["train_rows"], len(fold["features"]))
    begin_attempt(output, fold_number, "fit", registration)
    ps = paths(output, fold_number)
    started = time.monotonic()
    expected = pd.read_parquet(output / "frozen" / f"fold{fold_number}_train_keys.parquet")
    slopes = load_slope_lookup(registration["slope_data"], expected, fold["slope_features"], fold["train_eras"])
    matrix = np.empty((len(expected), len(fold["features"])), dtype=np.float32, order="F")
    labels = expected[TARGET].to_numpy(dtype=np.float32, copy=True)
    offset = 0
    for keys, batch in augmented_batches(registration["raw_data"], expected, fold["raw_features"],
                                         slopes, fold["slope_features"], fold["train_eras"]):
        matrix[offset:offset + len(batch), :] = batch
        offset += len(batch)
    if offset != fold["train_rows"] or p0.ordered_ids_hash(expected.id) != fold["training_ids_sha256"]:
        raise ValueError("training support changed")
    del slopes, expected, batch, keys
    gc.collect()
    frame = pd.DataFrame(matrix, columns=fold["features"], copy=False)
    if not np.shares_memory(frame.to_numpy(copy=False), matrix):
        raise ValueError("unexpected matrix copy")
    model = lgb.LGBMRegressor(**registration["params"])
    if model.get_params()["subsample_for_bin"] != 200000 or model.get_params()["subsample_freq"] != 0:
        raise ValueError("LightGBM defaults changed")
    print(json.dumps({"event": "fit_start", "fold": fold_number, "rows": len(matrix),
                      "features": len(fold["features"])}), flush=True)
    fit_start = time.monotonic()
    model.fit(frame, labels)
    seconds = time.monotonic() - fit_start
    if model.n_estimators_ != 300:
        raise ValueError("unexpected number of trees")
    golden_x = matrix[:64].copy()
    golden_y = np.asarray(model.predict(pd.DataFrame(golden_x, columns=fold["features"])), dtype=np.float64)
    np.savez(ps["golden"], features=np.asarray(fold["features"]), x=golden_x, prediction=golden_y)
    model.booster_.save_model(str(ps["model"]))
    restored = lgb.Booster(model_file=str(ps["model"]))
    actual = np.asarray(restored.predict(golden_x, num_threads=1), dtype=np.float64)
    if not np.isfinite(actual).all() or not np.allclose(actual, golden_y, atol=p0.ATOL, rtol=p0.RTOL):
        raise ValueError("Golden raw serialization mismatch")
    if restored.feature_name() != fold["features"] or "[max_bin: 255]" not in ps["model"].read_text():
        raise ValueError("serialized feature order/binning mismatch")
    record = {"fold": fold_number, "registration_sha256": registration["registration_sha256"],
              "params": registration["params"], "estimator_params": model.get_params(),
              "booster_params": model.booster_.params, "actual_trees": model.n_estimators_,
              "train_rows": offset, "training_ids_sha256": fold["training_ids_sha256"],
              "feature_order_sha256": fold["feature_order_sha256"], "runtime": p0.runtime(),
              "model_sha256": p0.sha256_file(ps["model"]), "golden_sha256": p0.sha256_file(ps["golden"]),
              "golden_max_abs_error": float(np.max(np.abs(actual - golden_y))),
              "fit_seconds": seconds, "total_seconds_excluding_hashes": time.monotonic() - started,
              "memory_preflight": memory, "resources_after": p0.resources(), **FLAGS}
    p0.write_json(ps["fit"], record, exclusive=True)
    print(json.dumps({"event": "fit_done", "fold": fold_number, "seconds": seconds}), flush=True)
    return record


def verify_fit(output, registration, fold_number):
    ps = paths(output, fold_number)
    record = json.loads(ps["fit"].read_text())
    attempt = json.loads(ps["fit_attempt"].read_text())
    fold = registration["folds"][fold_number]
    if (record["registration_sha256"] != registration["registration_sha256"]
            or record["fold"] != fold_number or record["params"] != p0.PARAMS
            or record["actual_trees"] != 300 or record["train_rows"] != fold["train_rows"]
            or record["training_ids_sha256"] != fold["training_ids_sha256"]
            or record["feature_order_sha256"] != fold["feature_order_sha256"]
            or record["runtime"] != registration["runtime"] or record["golden_max_abs_error"] > p0.ATOL
            or attempt["registration_sha256"] != registration["registration_sha256"]
            or attempt["fold"] != fold_number or attempt["kind"] != "fit"
            or p0.sha256_file(ps["model"]) != record["model_sha256"]
            or p0.sha256_file(ps["golden"]) != record["golden_sha256"]):
        raise ValueError("saved fit provenance mismatch")
    return record


def predict_fold(output, fold_number):
    import lightgbm as lgb
    output = Path(output).resolve()
    registration = load_registration(output)
    fit = verify_fit(output, registration, fold_number)
    begin_attempt(output, fold_number, "predict", registration)
    fold, ps = registration["folds"][fold_number], paths(output, fold_number)
    model = lgb.Booster(model_file=str(ps["model"]))
    if model.feature_name() != fold["features"] or model.num_trees() != 300:
        raise ValueError("model recipe mismatch")
    with np.load(ps["golden"], allow_pickle=False) as fixture:
        actual = np.asarray(model.predict(fixture["x"], num_threads=1), dtype=np.float64)
        if fixture["features"].tolist() != fold["features"] or not np.allclose(actual, fixture["prediction"], atol=p0.ATOL, rtol=p0.RTOL):
            raise ValueError("Golden replay mismatch")
    expected = pd.read_parquet(output / "frozen" / f"fold{fold_number}_validation_keys.parquet")
    slopes = load_slope_lookup(registration["slope_data"], expected, fold["slope_features"], fold["validation_eras"])
    cov, cohort = coverage(slopes, fold["slope_features"])
    started, offset, writer = time.monotonic(), 0, None
    try:
        for keys, matrix in augmented_batches(registration["raw_data"], expected, fold["raw_features"],
                                             slopes, fold["slope_features"], fold["validation_eras"]):
            pred = np.asarray(model.predict(pd.DataFrame(matrix, columns=fold["features"], copy=False), num_threads=1), dtype=np.float64)
            if not np.isfinite(pred).all() or len(pred) != len(keys):
                raise ValueError("nonfinite or incomplete predictions")
            keys["cv_fold"] = fold_number
            keys["prediction"] = pred
            keys["slope_cohort"] = cohort[offset:offset + len(keys)]
            keys["model_sha256"] = fit["model_sha256"]
            keys["feature_order_sha256"] = fold["feature_order_sha256"]
            table = pa.Table.from_pandas(keys, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(ps["prediction"], table.schema, compression="zstd")
            writer.write_table(table)
            offset += len(keys)
    finally:
        if writer is not None:
            writer.close()
    if offset != fold["validation_rows"]:
        raise ValueError("incomplete OOF coverage")
    record = {"fold": fold_number, "registration_sha256": registration["registration_sha256"],
              "prediction_sha256": p0.sha256_file(ps["prediction"]), "model_sha256": fit["model_sha256"],
              "fit_record_sha256": p0.sha256_file(ps["fit"]), "validation_rows": offset,
              "validation_ids_sha256": fold["validation_ids_sha256"], "runtime": p0.runtime(),
              "coverage": cov, "seconds": time.monotonic() - started, "resources_after": p0.resources(), **FLAGS}
    p0.write_json(ps["predict"], record, exclusive=True)
    print(json.dumps({"event": "predict_done", "fold": fold_number, "rows": offset}), flush=True)
    return record


def paired_summary(candidate, control, benchmark):
    p0.exact_support(candidate, control)
    c = candidate.sort_values("id").reset_index(drop=True)
    b = control.set_index("id").loc[c.id].reset_index()
    candidate_scores, control_scores = per_era_scores(c, benchmark), per_era_scores(b, benchmark)
    delta = candidate_scores.bmc - control_scores.bmc
    dates = pd.to_datetime(c.groupby("era").date.first().reindex(delta.index))
    fold_delta = {str(f): float(delta.loc[g.index].mean()) for f, g in candidate_scores.groupby("cv_fold")}
    year_delta = {str(y): float(delta.loc[dates.dt.year.eq(y)].mean()) for y in sorted(dates.dt.year.unique())}
    interval = moving_block_bootstrap_delta(candidate_scores.bmc, control_scores.bmc,
                    **{k: PRIMARY[k] for k in ("block_length", "n_resamples", "seed", "confidence")})
    corr_delta = float((candidate_scores["corr"] - control_scores["corr"]).mean())
    supported = (interval["interval"][0] > 0 and corr_delta >= 0
                 and all(x > 0 for x in [*fold_delta.values(), *year_delta.values()]))
    result = {"metrics": {"candidate": evaluate_predictions(c, benchmark), "p0": evaluate_predictions(b, benchmark)},
              "paired_bmc_delta": interval, "fold_bmc_delta": fold_delta, "year_bmc_delta": year_delta,
              "corr_mean_delta": corr_delta, "recent_200_bmc_delta": float(delta.tail(200).mean()),
              "prediction_pearson": float(c.prediction.corr(b.prediction)),
              "prediction_spearman": float(c.prediction.corr(b.prediction, method="spearman")),
              "historically_supported_slope_improvement": supported,
              "decision": "SUPPORTED_ON_CONSUMED_DEVELOPMENT_ONLY" if supported else "UNCONFIRMED_DO_NOT_PROMOTE"}
    return result, candidate_scores, control_scores


def summarize(output):
    output = Path(output).resolve()
    registration = load_registration(output)
    pieces, fit_records, prediction_records = [], [], []
    for fold in registration["folds"]:
        f, ps = fold["fold"], paths(output, fold["fold"])
        fit = verify_fit(output, registration, f)
        record = json.loads(ps["predict"].read_text())
        attempt = json.loads(ps["predict_attempt"].read_text())
        if (record["registration_sha256"] != registration["registration_sha256"]
                or record["fold"] != f or record["model_sha256"] != fit["model_sha256"]
                or record["fit_record_sha256"] != p0.sha256_file(ps["fit"])
                or record["prediction_sha256"] != p0.sha256_file(ps["prediction"])
                or record["runtime"] != registration["runtime"]
                or record["validation_rows"] != fold["validation_rows"]
                or record["validation_ids_sha256"] != fold["validation_ids_sha256"]
                or attempt["registration_sha256"] != registration["registration_sha256"]
                or attempt["fold"] != f or attempt["kind"] != "predict"):
            raise ValueError("saved prediction provenance mismatch")
        frame = pd.read_parquet(ps["prediction"])
        expected = pd.read_parquet(output / "frozen" / f"fold{f}_validation_keys.parquet")
        p0.exact_support(frame, expected, ordered=True)
        if (frame.prediction.dtype != np.dtype("float64") or not frame.model_sha256.eq(fit["model_sha256"]).all()
                or not frame.feature_order_sha256.eq(fold["feature_order_sha256"]).all()
                or not frame.slope_cohort.isin(registration["cohorts"]).all()):
            raise ValueError("prediction dtype/lineage/cohort changed")
        pieces.append(frame); fit_records.append(fit); prediction_records.append(record)
    candidate = pd.concat(pieces, ignore_index=True)
    control = pd.read_parquet(registration["control_predictions"])
    p0.exact_support(candidate, control)
    combined = output / "predictions" / "candidate.parquet"
    if combined.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(combined), candidate, check_exact=True)
    else:
        candidate.to_parquet(combined, index=False, compression="zstd")
    benchmark = pd.read_parquet(p0.BENCHMARK_PATH, columns=["id", "era", p0.BENCHMARK])
    summary, cs, bs = paired_summary(candidate, control, benchmark)
    official = control[JOIN_COLUMNS + ["cv_fold"]].copy()
    official["prediction"] = benchmark.set_index("id").loc[official.id, p0.BENCHMARK].to_numpy()
    summary["metrics"]["benchmark"] = evaluate_predictions(official, benchmark)
    summary["cohorts"] = {}
    for label in registration["cohorts"]:
        c = candidate.loc[candidate.slope_cohort.eq(label)]
        b = control.set_index("id").loc[c.id].reset_index()
        item = {"rows": len(c), "eras": int(c.era.nunique()), "secondary_only": True}
        if c.empty:
            item["status"] = "EMPTY_COHORT"
        else:
            try:
                item.update(paired_summary(c, b, benchmark)[0])
                item["status"] = "SCORED_SECONDARY_ONLY"
            except ValueError as error:
                item.update(status="UNDEFINED_NO_ROWS_DROPPED", reason=str(error))
        summary["cohorts"][label] = item
    summary.update(version=VERSION, status="COMPLETED_CONSUMED_DIAGNOSTIC", created_utc=p0.now(), target=TARGET, candidate=CANDIDATE,
                   registration_sha256=registration["registration_sha256"], support_rows=len(candidate),
                   support_eras=int(candidate.era.nunique()), fits=fit_records, prediction_workers=prediction_records,
                   prediction_sha256=p0.sha256_file(combined), limitations=LIMITATIONS, **FLAGS)
    cs.to_csv(output / "results/candidate_per_era.csv")
    bs.to_csv(output / "results/p0_per_era.csv")
    p0.write_json(output / "summary.json", summary)
    _report(output, summary, cs, bs)
    return summary


def _report(output, summary, candidate, control):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    for label, table in (("P0", control), ("P0 + eligible 52w slopes", candidate)):
        for axis, metric in zip(axes, ("corr", "bmc")):
            axis.plot(table.index.astype(int), table[metric].cumsum(), label=label)
            axis.set_ylabel("Cumulative " + metric.upper() + (" proxy" if metric == "bmc" else ""))
            axis.grid(alpha=.2)
    axes[0].legend(); axes[1].set_xlabel("Era: consumed development")
    fig.tight_layout(); fig.savefig(output / "plots/cumulative_corr_bmc.png", dpi=150); plt.close(fig)
    lines = ["# P0 + eligible 52-week slopes", "", summary["decision"], "",
             "This executed comparison retains the original P0 physical samples, chronological folds, target, model parameters and runtime. "
             "Only the predeclared eligible 52-week slopes are appended (128/129 columns). Existing reproduced P0 is the control; "
             "the candidate has exactly two fits. No parameter, horizon or feature-subset sweep is performed.", "",
             "| Recipe | CORR | Raw BMC proxy | Recent 200 BMC | Benchmark Spearman | BMC drawdown |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, metrics in summary["metrics"].items():
        lines.append(f"| {name} | {metrics['corr_mean']:.9f} | {metrics['bmc_mean']:.9f} | {metrics['bmc_last_200_eras']['mean']:.9f} | "
                     f"{metrics['spearman_with_benchmark_mean']:.6f} | {metrics['bmc']['max_drawdown']:.6f} |")
    lines += ["", "Paired candidate−P0 raw BMC: " + str(summary["paired_bmc_delta"]), "",
              "Fold deltas: " + str(summary["fold_bmc_delta"]), "Year deltas: " + str(summary["year_bmc_delta"]), "",
              "Cohort results and per-feature coverage are in summary.json and DATA_PREFLIGHT.json; cohorts are secondary.", "",
              "Fixed parameters: " + json.dumps(p0.PARAMS, sort_keys=True), "",
              "| Fold | Train rows | Fit seconds | Peak RSS GiB | Golden max error |",
              "|---|---:|---:|---:|---:|"]
    for fit in summary["fits"]:
        lines.append(f"| {fit['fold']} | {fit['train_rows']} | {fit['fit_seconds']:.2f} | "
                     f"{fit['resources_after']['process_peak_rss_bytes'] / GIB:.3f} | {fit['golden_max_abs_error']:.3g} |")
    lines += ["", "Runtime: " + json.dumps(summary["fits"][0]["runtime"], sort_keys=True), "",
              "Continue only as research when the paired raw BMC interval is wholly positive, all predefined fold/year deltas are positive, "
              "and mean CORR does not fall below P0. Otherwise archive the result and stop this two-fit contrast. "
              "Do not rescue a failed contrast with subset/window/seed searches in this registration. "
              "A supported result still needs recent PIT history and future shadow evidence before a promotion discussion.", "",
              "![Cumulative comparison](plots/cumulative_corr_bmc.png)", "", *LIMITATIONS, "",
              "Reproduction (use a new output directory; existing fits cannot be overwritten):", "```bash",
              "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 example-scripts/.venv/bin/python -m competition.p0_slope_validation prepare --output-dir NEW_DIRECTORY",
              "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 example-scripts/.venv/bin/python -m competition.p0_slope_validation run --output-dir NEW_DIRECTORY",
              "# Rebuild only derived scores and report from saved predictions:",
              f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 example-scripts/.venv/bin/python -m competition.p0_slope_validation summarize --output-dir {output}",
              "```", ""]
    (output / "experiment.md").write_text("\n".join(lines))


def run(output):
    output = Path(output).resolve()
    registration = load_registration(output)
    if any(path.exists() for f in (0, 1) for path in paths(output, f).values()):
        raise FileExistsError("experiment already attempted; do not rerun fits")
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    for fold in (0, 1):
        for kind in ("fit", "predict"):
            log = output / "logs" / f"fold{fold}_{kind}.log"
            failure = output / "logs" / f"fold{fold}_{kind}_failure.json"
            command = [sys.executable, "-m", "competition.p0_slope_validation", kind + "-fold",
                       "--fold", str(fold), "--output-dir", str(output)]
            try:
                with log.open("x") as stream:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   check=True, timeout=registration[kind + "_timeout_seconds"])
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                p0.write_json(failure, {"fold": fold, "kind": kind, "created_utc": p0.now(),
                              "error_type": type(error).__name__, "error": str(error),
                              "log_sha256": p0.sha256_file(log)}, exclusive=True)
                raise
    return summarize(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "fit-fold", "predict-fold", "summarize"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    args = parser.parse_args(argv)
    if args.command in ("fit-fold", "predict-fold") and args.fold is None:
        parser.error("worker commands require --fold")
    if args.command == "prepare": prepare(args.output_dir)
    elif args.command == "run": run(args.output_dir)
    elif args.command == "summarize": summarize(args.output_dir)
    elif args.command == "fit-fold": fit_fold(args.output_dir, args.fold)
    else: predict_fold(args.output_dir, args.fold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
