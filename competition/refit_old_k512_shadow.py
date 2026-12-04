"""Refit frozen P0 fold1 K512 on mature sample rows, for shadow inference only.

This is a prospective refit, not an OOF reproduction: the 1,024/date mature
training support differs from P0. No sampling, hyperparameter fallback, upload,
submission, or promotion is implemented. Each output directory permits one fit
attempt, including failed attempts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
import shutil
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition import full_support_recipe_diagnostic as p0
from competition.deterministic_sampling import normalize_sampling_dates
from competition.portable_predict import export_lgbm, load_bundle, make_predict, predict_component, save_bundle
from competition.refit_residual_ic_shadow import (
    DEFAULT_FEATURES, DEFAULT_SAMPLE, DEFAULT_TRAIN, DEFAULT_VALIDATION, CUTOFF,
    load_frozen_recipe, materialize_training_panel, sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
P0_DIRECTORY = ROOT / "local_research/full_support_recipe_20261112"
LEGACY_MANIFEST = P0_DIRECTORY / "frozen/p0_fold1_manifest.json"
P0_REGISTRATION_SHA256 = "268fc9a148cc76e41fe6123a06f6915187f8115630607221c5ffb8c12183c579"
LEGACY_FILE_SHA256 = "5a4eb60ed6b8292f88b0771fb916e06206b3612ff5cc4bb4cd3d23095353b496"
LEGACY_CONTRACT_SHA256 = "04818048fdc08ece403a4d1a7238b238ae9537f165173daa81bcd2df960b9cdf"
LEGACY_FEATURE_SHA256 = "32fd8d83dbb5e96fca55ff8055f87d22939e336da34c7c3a3f521eab891ce4fe"
SOURCE_HASHES = {
    "sample": "f5af7c41431bda8d48d948695cc89df3fd3fdd8bcea5b3ee2283ad508edd75f5",
    "train": "58c1667a07323b072a12dca1924ec90a6c0adfe2c1100cd2b052930c3ed6f4ce",
    "validation": "f213c392fdd079691b4aedffcac0b0c9daaa631d986aa708a16e07774ba755c9",
}
EXPECTED_SUPPORT = {"rows": 1260544, "dates": 1231, "first_date": "2003-01-03", "last_date": CUTOFF}
TARGET = "target_jupiter_60"
VERSION = "old-k512-fold1-refit-shadow-v2"
CANDIDATE = "legacy_k512_fold1_mature_refit"
ORIGINAL_PARAMS = dict(p0.PARAMS)
FLAGS = {"selection_eligible": False, "production_promotion": False,
         "submission_performed": False, "stake_performed": False, "production_authorized": False}
GIB = 1024 ** 3
RECOVERABLE_FIT_CODE_SHA256 = "f2c340a166c518cae310bdbc3679132107e6874a25c26021471b87f966f5c48f"


def canonical_sha256(payload: dict[str, Any]) -> str:
    return p0.canonical_hash(payload)


def feature_hash(features: list[str]) -> str:
    return p0.ordered_ids_hash(features)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validated_legacy(legacy_path: Path, features_path: Path) -> tuple[dict, list[str], dict]:
    """Verify the exact successful P0 registration, sources, OOF and fold1 list."""
    if sha256_file(legacy_path) != LEGACY_FILE_SHA256:
        raise ValueError("legacy file is not the frozen P0 fold1 manifest")
    registration = p0.load_registration(P0_DIRECTORY)
    if registration["registration_sha256"] != P0_REGISTRATION_SHA256 or any(
            registration.get(name) is not False for name in FLAGS if name != "production_authorized"):
        raise ValueError("frozen P0 registration or flags changed")
    p0.require_p0_pass(P0_DIRECTORY, registration)
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    unsigned = dict(legacy)
    digest = unsigned.pop("manifest_sha256", None)
    if digest != LEGACY_CONTRACT_SHA256 or canonical_sha256(unsigned) != digest:
        raise ValueError("legacy manifest contract hash mismatch")
    if (legacy.get("status") != "READY_FOR_DIAGNOSTIC_FIT" or legacy.get("fold") != 1
            or legacy.get("target") != TARGET or legacy.get("benchmark_column") != "lgbm_jupiter_60"
            or legacy.get("train_era_max") != 926 or legacy.get("selection_era_max") != 926
            or legacy.get("validation_era_min") != 940 or legacy.get("embargo_eras") != 13
            or any(legacy.get(name) is not False for name in FLAGS if name != "production_authorized")):
        raise ValueError("legacy fold1 target, embargo or flags differ")
    features = [str(item["feature"]) for item in legacy["selected_features"]]
    frozen = next(fold for fold in registration["folds"] if fold["fold"] == 1)["recipes"]["p0"]
    if (len(features) != 512 or len(set(features)) != 512 or legacy.get("feature_count") != 512
            or feature_hash(features) != LEGACY_FEATURE_SHA256 or features != frozen["features"]
            or frozen["feature_manifest_sha256"] != digest):
        raise ValueError("legacy ordered feature list differs from reproduced P0")
    metadata = json.loads(features_path.read_text(encoding="utf-8"))
    allowed = set(metadata["feature_sets"]["all"]) - {"feature_country"}
    if not set(features).issubset(allowed) or sha256_file(features_path) != legacy["inputs"]["features_json_sha256"]:
        raise ValueError("legacy feature metadata changed")
    return legacy, features, registration


def verify_training_sources(sources: dict) -> None:
    if set(sources) != set(SOURCE_HASHES):
        raise ValueError("mature training source roles differ")
    for role, expected_hash in SOURCE_HASHES.items():
        source = sources[role]
        if source.get("sha256") != expected_hash or sha256_file(source["path"]) != expected_hash:
            raise ValueError(f"frozen mature {role} source hash mismatch")


def write_shadow_manifest(*, legacy_path: Path, output_path: Path, features_path: Path = DEFAULT_FEATURES) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    legacy, features, registration = validated_legacy(legacy_path, features_path)
    sources = {role: {"path": str(path.resolve()), "sha256": SOURCE_HASHES[role]}
               for role, path in (("sample", DEFAULT_SAMPLE), ("train", DEFAULT_TRAIN), ("validation", DEFAULT_VALIDATION))}
    verify_training_sources(sources)
    payload: dict[str, Any] = {
        "version": VERSION, "status": "SHADOW_ONLY", "candidate": CANDIDATE, **FLAGS,
        "target": TARGET, "data_version": "v6.0", "fit_end_date": CUTOFF,
        "feature_count": len(features), "feature_order": features, "feature_sha256": feature_hash(features),
        "features_json_sha256": sha256_file(features_path), "legacy_manifest": str(legacy_path.resolve()),
        "legacy_manifest_sha256": sha256_file(legacy_path), "legacy_manifest_contract_sha256": legacy["manifest_sha256"],
        "p0_registration_sha256": registration["registration_sha256"],
        "selection_evidence": "consumed development fold1 K512 list; not fresh validation",
        "model_params": ORIGINAL_PARAMS, "training_sources": sources, "expected_support": EXPECTED_SUPPORT,
        "row_order": "source physical order; no additional sampling", "official_nmmc": None,
        "refit_limitation": "mature 1024/date support differs from P0; historical P0 scores do not score this refit",
    }
    payload["manifest_sha256"] = canonical_sha256(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, payload)
    return payload


def validated_recipe(manifest_path: Path, features_path: Path) -> tuple[dict, list[str]]:
    recipe, features = load_frozen_recipe(manifest_path, features_path)
    if (recipe.get("version") != VERSION or recipe.get("candidate") != CANDIDATE
            or recipe.get("target") != TARGET or recipe.get("data_version") != "v6.0"
            or recipe.get("model_params") != ORIGINAL_PARAMS or ORIGINAL_PARAMS != p0.PARAMS
            or recipe.get("p0_registration_sha256") != P0_REGISTRATION_SHA256
            or recipe.get("legacy_manifest_sha256") != LEGACY_FILE_SHA256
            or recipe.get("legacy_manifest_contract_sha256") != LEGACY_CONTRACT_SHA256
            or recipe.get("expected_support") != EXPECTED_SUPPORT
            or recipe.get("row_order") != "source physical order; no additional sampling"
            or any(recipe.get(name) is not False for name in FLAGS)):
        raise ValueError("only the frozen v2 P0 shadow refit recipe is allowed")
    _, legacy_features, _ = validated_legacy(Path(recipe["legacy_manifest"]), features_path)
    if features != legacy_features:
        raise ValueError("refit features differ from frozen P0 fold1")
    verify_training_sources(recipe["training_sources"])
    return recipe, features



def materialize_shadow_panel(*, output_path: Path, manifest_path: Path,
                             features_path: Path = DEFAULT_FEATURES) -> dict:
    """Label only this newly created panel; preserve the shared materializer."""
    recipe, _ = validated_recipe(manifest_path, features_path)
    output_path = output_path.resolve()
    sidecar = output_path.with_suffix(output_path.suffix + ".manifest.json")
    replacement = sidecar.with_suffix(sidecar.suffix + ".v2.partial")
    if output_path.exists() or sidecar.exists() or replacement.exists():
        raise FileExistsError("refusing to modify an existing materialized panel")
    sources = recipe["training_sources"]
    result = materialize_training_panel(output_path=output_path, manifest_path=manifest_path,
        sample_path=sources["sample"]["path"], train_path=sources["train"]["path"],
        validation_path=sources["validation"]["path"], features_path=features_path)
    if json.loads(sidecar.read_text()) != result:
        raise ValueError("new panel sidecar differs from materializer receipt")
    result = {**result, "candidate": CANDIDATE, "refit_version": VERSION}
    write_json(replacement, result)
    replacement.replace(sidecar)
    return result


def memory_preflight(rows: int, feature_count: int) -> dict:
    """Require input+native-buffer allowance and 2 GiB headroom before allocation."""
    snapshot = p0.resources()
    available = snapshot.get("MemAvailable_bytes")
    if not isinstance(available, int) or available <= 0:
        raise RuntimeError("cannot establish available host memory")
    limits = {"host_available": available}
    scope = snapshot.get("process_cgroup_path")
    if scope:
        current = Path(scope)
        root = Path("/sys/fs/cgroup")
        while current == root or root in current.parents:
            usage_path = current / "memory.current"
            if usage_path.is_file():
                usage = int(usage_path.read_text().strip())
                for name in ("memory.max", "memory.high"):
                    path = current / name
                    if path.is_file() and path.read_text().strip() != "max":
                        limits[str(path)] = max(0, int(path.read_text().strip()) - usage)
            if current == root:
                break
            current = current.parent
    address_limit = snapshot.get("rlimit_as", [-1, -1])[0]
    if isinstance(address_limit, int) and address_limit >= 0:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmSize:"):
                limits["address_space_available"] = max(0, address_limit - int(line.split()[1]) * 1024)
                break
        else:
            raise RuntimeError("cannot establish address-space usage for finite RLIMIT_AS")
    matrix_bytes = rows * feature_count * np.dtype(np.float32).itemsize
    required = 2 * matrix_bytes + 2 * GIB
    effective_available = min(limits.values())
    report = {"matrix_bytes": matrix_bytes, "required_available_bytes": required,
              "effective_available_bytes": effective_available, "limits": limits, "resources": snapshot,
              "policy": "2x dense float32 matrix plus 2 GiB; estimate, not an RSS guarantee"}
    if effective_available < required:
        raise MemoryError(f"refit requires {required / GIB:.2f} GiB available; found {effective_available / GIB:.2f} GiB; no downsizing fallback")
    return report


def load_physical_matrix(*, panel_path: Path, manifest_path: Path, recipe: dict,
                         features: list[str], batch_size: int = 8192) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict]:
    """One F-contiguous matrix, filled batch-wise in physical Parquet row order."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    sidecar = panel_path.with_suffix(panel_path.suffix + ".manifest.json")
    contract = json.loads(sidecar.read_text())
    sidecar_hash, panel_hash = sha256_file(sidecar), sha256_file(panel_path)
    original_stat = panel_path.stat()
    sources = recipe["training_sources"]
    expected_sources = {sources[role]["path"]: sources[role]["sha256"] for role in ("train", "validation")}
    if (contract.get("status") != "complete" or contract.get("target") != TARGET
            or contract.get("candidate") != CANDIDATE or contract.get("refit_version") != VERSION
            or contract.get("data_version") != "v6.0" or contract.get("maturity_cutoff") != CUTOFF
            or contract.get("feature_names") != features or contract.get("feature_count") != len(features)
            or contract.get("feature_sha256") != feature_hash(features)
            or contract.get("selection_manifest_sha256") != sha256_file(manifest_path)
            or contract.get("selection_manifest_contract_sha256") != recipe["manifest_sha256"]
            or contract.get("sample_sha256") != sources["sample"]["sha256"]
            or contract.get("sample_path") != sources["sample"]["path"]
            or contract.get("sources") != expected_sources or contract.get("output_sha256") != panel_hash
            or any(contract.get(name) != value for name, value in EXPECTED_SUPPORT.items())
            or any(contract.get(name) is not False for name in ("selection_eligible", "production_authorized", "submission_performed"))):
        raise ValueError("training panel provenance or support contract mismatch")
    reader = pq.ParquetFile(panel_path)
    if reader.metadata.num_rows != EXPECTED_SUPPORT["rows"]:
        raise ValueError("training panel row count mismatch")
    for feature in features:
        if reader.schema_arrow.field(feature).type not in (pa.int8(), pa.float32()):
            raise ValueError("training feature dtype drift: expected int8/float32")
    keys = pd.concat([batch.to_pandas() for batch in reader.iter_batches(
        columns=["id", "date", "numerai_ticker"], batch_size=batch_size, use_threads=False)], ignore_index=True)
    for column in ("id", "numerai_ticker"):
        if keys[column].isna().any() or not keys[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError("training keys must be nonempty strings")
    keys["date"] = normalize_sampling_dates(keys["date"])
    counts = keys.groupby("date").size()
    if (keys["id"].duplicated().any() or not keys["id"].eq(keys["date"] + ":" + keys["numerai_ticker"]).all()
            or not counts.eq(1024).all() or len(counts) != EXPECTED_SUPPORT["dates"]
            or keys.date.min() != EXPECTED_SUPPORT["first_date"] or keys.date.max() != CUTOFF):
        raise ValueError("training key/date coverage or maturity mismatch")
    # Verify exact frozen sample membership without adopting its different order.
    sample_ids = pd.read_parquet(sources["sample"]["path"], columns=["id"], use_threads=False)["id"]
    if sample_ids.duplicated().any() or len(sample_ids) != len(keys) or not keys.id.isin(sample_ids).all():
        raise ValueError("training panel keys differ from frozen mature sample")
    del sample_ids
    preflight = memory_preflight(len(keys), len(features))
    matrix = np.empty((len(keys), len(features)), dtype=np.float32, order="F")
    labels = np.empty(len(keys), dtype=np.float32)
    offset = 0
    for batch in reader.iter_batches(columns=["id", TARGET, *features], batch_size=batch_size, use_threads=False):
        end = offset + len(batch)
        if batch.column("id").to_pylist() != keys.id.iloc[offset:end].tolist():
            raise ValueError("training physical row order changed between scans")
        target = batch.column(TARGET).to_numpy(zero_copy_only=False)
        if not np.isfinite(target).all() or ((target < 0) | (target > 1)).any():
            raise ValueError("training labels are invalid or immature")
        labels[offset:end] = target
        for column, feature in enumerate(features):
            values = batch.column(feature).to_numpy(zero_copy_only=False)
            if np.isinf(values).any():
                raise ValueError("unexpected infinite feature values")
            matrix[offset:end, column] = values
        offset = end
    final_stat = panel_path.stat()
    if offset != len(keys) or (original_stat.st_ino, original_stat.st_size, original_stat.st_mtime_ns) != (
            final_stat.st_ino, final_stat.st_size, final_stat.st_mtime_ns) or sha256_file(sidecar) != sidecar_hash:
        raise ValueError("training panel changed during loading")
    audit = {"panel_sha256": panel_hash, "panel_manifest_sha256": sidecar_hash,
             "ordered_ids_sha256": p0.ordered_ids_hash(keys.id), "rows": len(keys), "dates": len(counts),
             "first_date": keys.date.min(), "last_date": keys.date.max(), "rows_per_date": 1024,
             "row_order": "source physical order; no additional sampling", "memory_preflight": preflight,
             "feature_read_batch_size": batch_size, "native_nan_preserved": True}
    return matrix, labels, keys, audit


def parity(reference: np.ndarray, actual: np.ndarray, label: str) -> float:
    reference, actual = np.asarray(reference, dtype=np.float64), np.asarray(actual, dtype=np.float64)
    if reference.shape != actual.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all() or not np.allclose(reference, actual, atol=p0.ATOL, rtol=p0.RTOL):
        raise ValueError(f"{label} golden parity mismatch")
    return float(np.max(np.abs(reference - actual)))


def fit_shadow_bundle_original(*, panel_path: Path, output_dir: Path, manifest_path: Path,
                               features_path: Path = DEFAULT_FEATURES, batch_size: int = 8192) -> dict[str, Any]:
    import lightgbm as lgb

    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite attempted output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "fit_attempt.json", {"created_utc": now(), "pid": os.getpid(), "version": VERSION,
               "manifest_path": str(manifest_path.resolve()), "panel_path": str(panel_path.resolve()),
               "code_sha256": sha256_file(Path(__file__)), **FLAGS})
    try:
        recipe, features = validated_recipe(manifest_path, features_path)
        matrix, labels, keys, audit = load_physical_matrix(panel_path=panel_path, manifest_path=manifest_path,
                                                          recipe=recipe, features=features, batch_size=batch_size)
        write_json(output_dir / "training_preflight.json", audit)
        frame = pd.DataFrame(matrix, columns=features, copy=False)
        if not matrix.flags.f_contiguous or not np.shares_memory(frame.to_numpy(copy=False), matrix):
            raise ValueError("training DataFrame unexpectedly copied the float32 matrix")
        model = lgb.LGBMRegressor(**ORIGINAL_PARAMS)
        if model.get_params()["subsample_for_bin"] != 200000 or model.get_params()["subsample_freq"] != 0:
            raise ValueError("LightGBM binning defaults changed")
        fit_start = now()
        started = time.monotonic()
        model.fit(frame, labels)
        fit_seconds = time.monotonic() - started
        if model.n_estimators_ != 300:
            raise ValueError("refit did not produce exactly 300 trees")
        model_path = output_dir / "model.txt"
        model.booster_.save_model(str(model_path))
        if "[max_bin: 255]" not in model_path.read_text():
            raise ValueError("saved booster max_bin differs")
        positions = np.flatnonzero(keys.date.isin(sorted(keys.date.unique())[-2:]).to_numpy())
        fixture = pd.DataFrame(matrix[positions], columns=features,
            index=pd.MultiIndex.from_frame(keys.iloc[positions][["date", "numerai_ticker"]]))
        native = np.asarray(model.predict(fixture), dtype=np.float64)
        component = export_lgbm(model, features)
        estimator_params, booster_params = model.get_params(), dict(model.booster_.params)
        del frame, matrix, labels
        gc.collect()
        reload_error = parity(native, lgb.Booster(model_file=str(model_path)).predict(fixture, num_threads=1), "tree reload")
        export_error = parity(native, predict_component(component, fixture), "portable raw export")
        expected = pd.DataFrame({"prediction": pd.Series(native, index=fixture.index).groupby(level="date", sort=False).rank(method="average", pct=True)}, index=fixture.index)
        rank_error = parity(expected.prediction.to_numpy(), make_predict([component], [1.0])(fixture).prediction.to_numpy(), "ranked export")
        fixture.to_parquet(output_dir / "golden_features.parquet")
        expected.to_parquet(output_dir / "golden_predictions.parquet")
        np.savez(output_dir / "golden_raw.npz", predictions=native)
        metadata: dict[str, Any] = {
            "version": VERSION, "status": "SHADOW_ONLY", **FLAGS, "candidate": CANDIDATE,
            "input_contract": "raw_feature_subset_v1", "target": TARGET, "data_version": "v6.0", "maturity_cutoff": CUTOFF,
            "training_panel": str(panel_path.resolve()), "training_panel_sha256": audit["panel_sha256"],
            "training_panel_manifest_sha256": audit["panel_manifest_sha256"], "training_rows": len(keys),
            "training_first_date": audit["first_date"], "training_last_date": audit["last_date"],
            "feature_count": len(features), "feature_names": features, "feature_names_sha256": feature_hash(features),
            "selection_manifest": str(manifest_path.resolve()), "selection_manifest_sha256": sha256_file(manifest_path),
            "selection_manifest_contract_sha256": recipe["manifest_sha256"], "model_params": ORIGINAL_PARAMS,
            "estimator_params": estimator_params, "booster_params": booster_params, "actual_trees": model.n_estimators_,
            "model_sha256": sha256_file(model_path), "fit_started_utc": fit_start, "fit_seconds": fit_seconds,
            "selection_evidence": recipe["selection_evidence"], "refit_limitation": recipe["refit_limitation"],
            "sampling": audit, "runtime": p0.runtime(), "resources_after": p0.resources(), "golden_rows": len(fixture),
            "golden_tree_reload_max_abs_error": reload_error, "golden_export_max_abs_error": export_error,
            "golden_rank_max_abs_error": rank_error, "champion_unchanged": True, "official_nmmc": None,
        }
        pending = output_dir / "inference_bundle_pending"
        save_bundle([component], [1.0], pending, metadata=metadata)
        loaded = load_bundle(pending)
        loaded_raw = predict_component(loaded["components"][0], fixture)
        metadata["golden_bundle_raw_max_abs_error"] = parity(native, loaded_raw, "serialized bundle raw")
        actual = make_predict(loaded["components"], loaded["weights"])(fixture)
        pd.testing.assert_index_equal(expected.index, actual.index)
        metadata["golden_bundle_rank_max_abs_error"] = parity(expected.prediction.to_numpy(), actual.prediction.to_numpy(), "serialized bundle ranked")
        reread = pd.read_parquet(output_dir / "golden_features.parquet")
        pd.testing.assert_index_equal(fixture.index, reread.index)
        parity(native, predict_component(loaded["components"][0], reread), "golden parquet reload")
        bundle_dir = output_dir / "inference_bundle"
        pending.rename(bundle_dir)
        metadata.update({"completed_utc": now(), "bundle_manifest": str((bundle_dir / "bundle.json").resolve()),
                         "bundle_sha256": sha256_file(bundle_dir / "bundle.json"),
                         "golden_files_sha256": {name: sha256_file(output_dir / name) for name in
                             ("golden_features.parquet", "golden_predictions.parquet", "golden_raw.npz")}})
        write_json(output_dir / "shadow_challenger.json", metadata)
        return metadata
    except Exception as error:
        write_json(output_dir / "fit_failure.json", {"failed_utc": now(), "error_type": type(error).__name__,
                   "error": str(error), "resources": p0.resources(), **FLAGS})
        raise



def assert_string_key_index_equal(left: pd.Index, right: pd.Index) -> None:
    """Ignore string-storage dtype only; never coerce keys or alter their order."""
    normalized = []
    for index in (left, right):
        if not isinstance(index, pd.MultiIndex) or index.names != ["date", "numerai_ticker"]:
            raise ValueError("Golden index must be the date/ticker MultiIndex")
        if index.has_duplicates:
            raise ValueError("Golden date/ticker keys must be unique")
        arrays = []
        for name in index.names:
            values = index.get_level_values(name).tolist()
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError("Golden keys must be nonempty strings without coercion")
            arrays.append(np.asarray(values, dtype=object))
        normalized.append(pd.MultiIndex.from_arrays(arrays, names=index.names))
    pd.testing.assert_index_equal(normalized[0], normalized[1], exact=True)


def recover_saved_fit(*, source_dir: Path, output_dir: Path,
                      features_path: Path = DEFAULT_FEATURES) -> dict:
    """Complete only the known index-storage failure using saved trees, no fit."""
    import lightgbm as lgb

    source_dir, output_dir = source_dir.resolve(), output_dir.resolve()
    if output_dir.exists() or source_dir == output_dir or source_dir in output_dir.parents:
        raise FileExistsError("recovery requires a new sibling output directory")
    output_dir.mkdir(parents=True)
    write_json(output_dir / "recovery_attempt.json", {
        "created_utc": now(), "source_dir": str(source_dir), "recovery_code_sha256": sha256_file(Path(__file__)),
        "refit_performed": False, **FLAGS})
    try:
        names = ("fit_attempt.json", "fit_failure.json", "training_preflight.json", "model.txt",
                 "golden_features.parquet", "golden_predictions.parquet", "golden_raw.npz",
                 "inference_bundle_pending/bundle.json", "inference_bundle_pending/arrays.npz")
        source_hashes = {name: sha256_file(source_dir / name) for name in names}
        attempt = json.loads((source_dir / "fit_attempt.json").read_text())
        failure = json.loads((source_dir / "fit_failure.json").read_text())
        if (attempt.get("code_sha256") != RECOVERABLE_FIT_CODE_SHA256
                or attempt.get("version") != VERSION
                or failure.get("error_type") != "AssertionError"
                or not all(text in failure.get("error", "") for text in
                           ('MultiIndex level [1]', 'dtype', 'StringDtype', 'object'))
                or any(attempt.get(flag) is not False or failure.get(flag) is not False for flag in FLAGS)
                or (source_dir / "shadow_challenger.json").exists()
                or (source_dir / "inference_bundle").exists()):
            raise ValueError("only the frozen Parquet ticker-storage failure is recoverable")
        manifest = Path(attempt["manifest_path"])
        recipe, features = validated_recipe(manifest, features_path)
        bundle = load_bundle(source_dir / "inference_bundle_pending")
        metadata = dict(bundle["metadata"])
        if (metadata.get("version") != VERSION or metadata.get("status") != "SHADOW_ONLY"
                or metadata.get("candidate") != CANDIDATE or metadata.get("target") != TARGET
                or metadata.get("data_version") != "v6.0" or metadata.get("maturity_cutoff") != CUTOFF
                or metadata.get("model_params") != ORIGINAL_PARAMS or metadata.get("actual_trees") != 300
                or metadata.get("feature_names") != features or metadata.get("feature_count") != len(features)
                or metadata.get("feature_names_sha256") != feature_hash(features)
                or metadata.get("model_sha256") != source_hashes["model.txt"]
                or metadata.get("selection_manifest_sha256") != sha256_file(manifest)
                or metadata.get("selection_manifest_contract_sha256") != recipe["manifest_sha256"]
                or any(metadata.get(flag) is not False for flag in FLAGS)):
            raise ValueError("saved fit metadata no longer matches the frozen refit")
        panel = Path(metadata["training_panel"])
        if panel.resolve() != Path(attempt["panel_path"]).resolve() or sha256_file(panel) != metadata["training_panel_sha256"]:
            raise ValueError("saved fit panel hash or path changed")
        sidecar = panel.with_suffix(panel.suffix + ".manifest.json")
        if sha256_file(sidecar) != metadata["training_panel_manifest_sha256"]:
            raise ValueError("saved fit panel sidecar changed")
        panel_contract = json.loads(sidecar.read_text())
        if (panel_contract.get("candidate") != CANDIDATE or panel_contract.get("refit_version") != VERSION
                or panel_contract.get("selection_manifest_sha256") != sha256_file(manifest)
                or panel_contract.get("feature_names") != features
                or any(panel_contract.get(key) != value for key, value in EXPECTED_SUPPORT.items())
                or metadata.get("sampling") != json.loads((source_dir / "training_preflight.json").read_text())):
            raise ValueError("saved panel lineage differs from fitted metadata")
        components, weights = bundle["components"], np.asarray(bundle["weights"])
        if (len(components) != 1 or weights.shape != (1,) or weights[0] != 1.0
                or components[0].get("kind") != "lightgbm" or components[0].get("features") != features
                or components[0].get("num_iteration") != 300
                or components[0].get("model_text") != (source_dir / "model.txt").read_text()):
            raise ValueError("pending portable bundle differs from the saved native tree")
        fixture = pd.read_parquet(source_dir / "golden_features.parquet")
        expected = pd.read_parquet(source_dir / "golden_predictions.parquet")
        assert_string_key_index_equal(fixture.index, expected.index)
        if fixture.columns.tolist() != features or len(fixture) != metadata.get("golden_rows"):
            raise ValueError("Golden feature columns or support changed")
        # Reconstruct the original final-two-date fixture from the immutable panel.
        dates = pd.read_parquet(panel, columns=["date"], use_threads=False)["date"]
        golden_dates = sorted(dates.unique())[-2:]
        panel_fixture = pd.read_parquet(panel, columns=["date", "numerai_ticker", *features],
            filters=[("date", "in", golden_dates)], use_threads=False).set_index(["date", "numerai_ticker"])
        assert_string_key_index_equal(panel_fixture.index, fixture.index)
        np.testing.assert_array_equal(panel_fixture.to_numpy(dtype=np.float32), fixture.to_numpy(dtype=np.float32))
        with np.load(source_dir / "golden_raw.npz", allow_pickle=False) as raw_file:
            raw = raw_file["predictions"].copy()
        native = lgb.Booster(model_file=str(source_dir / "model.txt"))
        if native.feature_name() != features or native.num_trees() != 300:
            raise ValueError("saved native tree feature order or capacity differs")
        tree_error = parity(raw, native.predict(fixture, num_threads=1), "recovery native")
        export_error = parity(raw, predict_component(components[0], fixture), "recovery portable raw")
        native_rank = pd.Series(raw, index=fixture.index).groupby(level="date", sort=False).rank(method="average", pct=True)
        expected_rank_error = parity(native_rank.to_numpy(), expected.prediction.to_numpy(), "recovery saved percentile")
        actual = make_predict(components, weights)(fixture)
        assert_string_key_index_equal(fixture.index, actual.index)
        rank_error = parity(expected.prediction.to_numpy(), actual.prediction.to_numpy(), "recovery portable percentile")
        if any(sha256_file(source_dir / name) != digest for name, digest in source_hashes.items()):
            raise ValueError("source fit artifacts changed during recovery verification")
        # Byte copies preserve the original fit and its failed attempt evidence.
        for name in ("model.txt", "golden_features.parquet", "golden_predictions.parquet", "golden_raw.npz", "training_preflight.json"):
            shutil.copy2(source_dir / name, output_dir / name)
        for name in ("fit_attempt.json", "fit_failure.json"):
            shutil.copy2(source_dir / name, output_dir / ("source_" + name))
        shutil.copytree(source_dir / "inference_bundle_pending", output_dir / "inference_bundle")
        for name in ("model.txt", "golden_features.parquet", "golden_predictions.parquet", "golden_raw.npz"):
            if sha256_file(output_dir / name) != source_hashes[name]:
                raise ValueError("recovered artifact copy hash mismatch")
        if sha256_file(output_dir / "inference_bundle/bundle.json") != source_hashes["inference_bundle_pending/bundle.json"]:
            raise ValueError("recovered bundle copy hash mismatch")
        load_bundle(output_dir / "inference_bundle")
        recovery = {"source_dir": str(source_dir), "original_code_sha256": attempt["code_sha256"],
                    "recovery_code_sha256": sha256_file(Path(__file__)), "original_failure": failure,
                    "source_artifacts_sha256": source_hashes, "refit_performed": False,
                    "index_policy": "exact string key values and order; storage dtype alone ignored",
                    "runtime": p0.runtime(), "completed_utc": now()}
        metadata.update({"recovery": recovery, "completed_utc": now(),
            "bundle_manifest": str((output_dir / "inference_bundle/bundle.json").resolve()),
            "bundle_sha256": sha256_file(output_dir / "inference_bundle/bundle.json"),
            "golden_files_sha256": {name: source_hashes[name] for name in
                ("golden_features.parquet", "golden_predictions.parquet", "golden_raw.npz")},
            "golden_bundle_raw_max_abs_error": export_error, "golden_bundle_rank_max_abs_error": rank_error,
            "recovery_native_max_abs_error": tree_error, "recovery_saved_rank_max_abs_error": expected_rank_error})
        write_json(output_dir / "recovery.json", recovery)
        write_json(output_dir / "shadow_challenger.json", metadata)
        return metadata
    except Exception as error:
        write_json(output_dir / "recovery_failure.json", {"failed_utc": now(), "error_type": type(error).__name__,
                   "error": str(error), "refit_performed": False, **FLAGS})
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    manifest = sub.add_parser("manifest")
    manifest.add_argument("--legacy", type=Path, default=LEGACY_MANIFEST)
    manifest.add_argument("--output", type=Path, required=True)
    manifest.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    materialize = sub.add_parser("materialize")
    materialize.add_argument("--manifest", type=Path, required=True)
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    fit = sub.add_parser("fit")
    fit.add_argument("--manifest", type=Path, required=True)
    fit.add_argument("--panel", type=Path, required=True)
    fit.add_argument("--output-dir", type=Path, required=True)
    fit.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    recover = sub.add_parser("recover")
    recover.add_argument("--source-dir", type=Path, required=True)
    recover.add_argument("--output-dir", type=Path, required=True)
    recover.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    args = parser.parse_args()
    if args.command == "manifest":
        payload = write_shadow_manifest(legacy_path=args.legacy, output_path=args.output, features_path=args.features)
        print(json.dumps({"manifest": str(args.output), "feature_count": payload["feature_count"], "manifest_sha256": payload["manifest_sha256"]}))
    elif args.command == "materialize":
        result = materialize_shadow_panel(output_path=args.output, manifest_path=args.manifest,
                                          features_path=args.features)
        print(json.dumps({key: result[key] for key in ("output_path", "rows", "dates", "feature_count", "output_sha256")}))
    elif args.command == "recover":
        result = recover_saved_fit(source_dir=args.source_dir, output_dir=args.output_dir, features_path=args.features)
        print(json.dumps({key: result[key] for key in ("candidate", "status", "training_rows", "feature_count", "bundle_sha256")}))
    else:
        result = fit_shadow_bundle_original(panel_path=args.panel, output_dir=args.output_dir, manifest_path=args.manifest, features_path=args.features)
        print(json.dumps({key: result[key] for key in ("candidate", "status", "training_rows", "feature_count", "bundle_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
