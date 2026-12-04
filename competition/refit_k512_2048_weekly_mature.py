"""Fit a weekly full-maturity K512 Challenger for shadow deployment.

This candidate keeps the frozen 512-feature recipe and the 2,048-security
capacity used by the current Challenger.  It changes only the training
support: every eligible weekly date through the explicit mature-label cutoff
is included, with label-independent SHA-256 sampling.  The main model is
never modified and this module does not upload or submit anything.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.deterministic_sampling import (
    DEFAULT_SAMPLING_SEED,
    HASH_SAMPLING_VERSION,
    normalize_sampling_dates,
    select_per_date_hash_keys,
    selected_ids_sha256,
)
from competition.full_support_recipe_diagnostic import PARAMS
from competition.portable_predict import (
    export_lgbm,
    load_bundle,
    make_predict,
    predict_component,
    save_bundle,
)


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "storage/datasets/v6.0/train.parquet"
VALIDATION_PATH = ROOT / "storage/datasets/v6.0/validation.parquet"
FEATURES_JSON = ROOT / "example-scripts/numerai/v6.0/features.json"
PRIOR_REGISTRATION = ROOT / "local_research/k512_2048_shadow_20261118/registration.json"
PRIOR_FIT_SUMMARY = ROOT / "local_research/k512_2048_shadow_20261118/fit/summary.json"
DEFAULT_OUTPUT = ROOT / "local_research/k512_2048_weekly_mature_20261119"

TARGET = "target_jupiter_60"
CUTOFF = "2026-07-31"
PER_DATE = 2048
SAMPLING_SEED = DEFAULT_SAMPLING_SEED
VERSION = "weekly-full-mature-k512-2048-v1"
CANDIDATE = "weekly_full_mature_k512_2048"
BATCH_SIZE = 8192
GIB = 1024 ** 3
FLAGS = {
    "status": "SHADOW_ONLY",
    "selection_eligible": False,
    "production_promotion": False,
    "submission_performed": False,
    "stake_performed": False,
    "official_nmmc": None,
}
KEY_COLUMNS = ["id", "date", "numerai_ticker", "data_type", TARGET]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    ).hexdigest()


def ordered_hash(values) -> str:
    return hashlib.sha256(
        json.dumps(list(values), separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: object, *, exclusive: bool = False) -> None:
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def parity(reference: np.ndarray, actual: np.ndarray, label: str) -> float:
    reference = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if reference.shape != actual.shape or not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError(f"{label} shape or finite-value mismatch")
    if not np.allclose(reference, actual, atol=1e-12, rtol=1e-12):
        raise ValueError(f"{label} golden parity mismatch")
    return float(np.max(np.abs(reference - actual)))


def runtime() -> dict:
    import importlib.metadata

    library = Path(lgb.basic._LIB._name).resolve()
    names = ("lightgbm", "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "numerai-tools")
    return {
        "python": platform.python_version(),
        "executable": str(Path(__import__("sys").executable).resolve()),
        "platform": platform.platform(),
        "lightgbm_library_sha256": sha256_file(library),
        "packages": {name: importlib.metadata.version(name) for name in names},
    }


def memory_snapshot() -> dict:
    values = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            name, value = line.split(":", 1)
            if name in {"MemAvailable", "MemTotal", "SwapTotal", "SwapFree"}:
                values[name + "_bytes"] = int(value.split()[0]) * 1024
    for name in ("memory.max", "memory.current", "memory.events"):
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            values["cgroup_" + name] = path.read_text().strip()
    values["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return values


def memory_preflight(rows: int, feature_count: int) -> dict:
    required = int(rows * feature_count * 4 * 2 + 2 * GIB)
    available = memory_snapshot().get("MemAvailable_bytes")
    result = {
        "rows": int(rows),
        "feature_count": int(feature_count),
        "dense_matrix_bytes": int(rows * feature_count * 4),
        "required_estimate_bytes": required,
        "available_bytes": available,
        "policy": "two dense float32 matrix equivalents plus 2 GiB LightGBM/Arrow overhead",
    }
    if available is not None and available < required:
        raise MemoryError(
            f"weekly fit preflight requires {required / GIB:.2f} GiB, "
            f"but only {available / GIB:.2f} GiB is available"
        )
    return result


def load_features() -> list[str]:
    if not PRIOR_REGISTRATION.is_file() or not PRIOR_FIT_SUMMARY.is_file():
        raise FileNotFoundError("the existing K512 Challenger registration and fit summary are required")
    registration = json.loads(PRIOR_REGISTRATION.read_text(encoding="utf-8"))
    digest = registration.get("registration_sha256")
    unsigned = dict(registration)
    unsigned.pop("registration_sha256", None)
    if digest != canonical_hash(unsigned):
        raise ValueError("existing Challenger registration hash is invalid")
    if registration.get("target") != TARGET or registration.get("rows_per_date") != PER_DATE:
        raise ValueError("existing Challenger target or capacity contract changed")
    if registration.get("params") != PARAMS:
        raise ValueError("existing Challenger LightGBM recipe changed")
    summary = json.loads(PRIOR_FIT_SUMMARY.read_text(encoding="utf-8"))
    features = [str(value) for value in registration.get("features", [])]
    if len(features) != 512 or len(set(features)) != 512:
        raise ValueError("existing Challenger does not provide a unique K512 feature order")
    if summary.get("feature_names") != features:
        raise ValueError("existing fit summary feature order differs from registration")
    metadata = json.loads(FEATURES_JSON.read_text(encoding="utf-8"))
    allowed = set(metadata.get("feature_sets", {}).get("all", [])) - {"feature_country"}
    if not set(features).issubset(allowed):
        raise ValueError("frozen Challenger feature list contains an unknown feature")
    return features


def normalize_source_keys(frame: pd.DataFrame, expected_data_type: str, source: Path) -> pd.DataFrame:
    required = {"date", "numerai_ticker", "data_type", TARGET}
    if not required.issubset(frame.columns):
        raise ValueError(f"{source} is missing key columns")
    frame = frame.copy()
    frame["date"] = normalize_sampling_dates(frame["date"])
    frame = frame.loc[
        frame["date"].le(CUTOFF)
        & frame["data_type"].astype(str).eq(expected_data_type)
        & frame[TARGET].between(0, 1)
    ].copy()
    frame["numerai_ticker"] = frame["numerai_ticker"].astype(str)
    frame["id"] = frame["date"] + ":" + frame["numerai_ticker"]
    if frame["id"].duplicated().any():
        raise ValueError(f"{source} contains duplicate date/ticker IDs")
    return frame[KEY_COLUMNS]


def load_key_universe() -> pd.DataFrame:
    frames = []
    for source, expected_type in ((TRAIN_PATH, "train"), (VALIDATION_PATH, "validation")):
        frame = pd.read_parquet(source, columns=["date", "numerai_ticker", "data_type", TARGET], use_threads=False)
        frames.append(normalize_source_keys(frame, expected_type, source))
    universe = pd.concat(frames, ignore_index=True)
    if universe["id"].duplicated().any():
        raise ValueError("train and validation sources overlap on date/ticker IDs")
    counts = universe.groupby("date").size()
    if counts.empty or counts.lt(PER_DATE).any():
        too_small = counts.loc[counts.lt(PER_DATE)].head().to_dict()
        raise ValueError(f"mature universe has fewer than {PER_DATE} securities on some dates: {too_small}")
    return universe


def prepare(output: Path) -> dict:
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing experiment directory: {output}")
    output.mkdir(parents=True, exist_ok=False)
    features = load_features()
    universe = load_key_universe()
    selected = select_per_date_hash_keys(universe[["id", "date"]], PER_DATE, SAMPLING_SEED)
    selected = selected.merge(universe, on=["id", "date"], how="left", validate="one_to_one")
    selected = selected.sort_values(["date", "sampling_hash", "id"], kind="stable").reset_index(drop=True)
    counts = selected.groupby("date").size()
    expected_dates = pd.date_range("2003-01-03", CUTOFF, freq="W-FRI").strftime("%Y-%m-%d").tolist()
    if counts.index.tolist() != expected_dates or not counts.eq(PER_DATE).all():
        raise ValueError("selected support does not cover every mature weekly date exactly")
    if selected.id.duplicated().any() or selected[["date", "numerai_ticker", TARGET]].isna().any().any():
        raise ValueError("selected mature support contains duplicate or null keys")
    keys = selected[["id", "date", "numerai_ticker", "data_type", TARGET, "sampling_hash"]]
    keys_path = output / "training_keys.parquet"
    keys.to_parquet(keys_path, index=False, compression="zstd")
    source_paths = [Path(__file__), TRAIN_PATH, VALIDATION_PATH, FEATURES_JSON, PRIOR_REGISTRATION, PRIOR_FIT_SUMMARY]
    sources = {str(path.resolve()): sha256_file(path) for path in source_paths}
    config = {
        **FLAGS,
        "version": VERSION,
        "candidate": CANDIDATE,
        "created_utc": now(),
        "data_version": "v6.0",
        "target": TARGET,
        "maturity_cutoff": CUTOFF,
        "rows_per_date": PER_DATE,
        "sampling_version": HASH_SAMPLING_VERSION,
        "sampling_seed": SAMPLING_SEED,
        "sampling_rule": "minimum SHA-256 date-id-v1 digest per date, id tie-break, sorted date/hash/id",
        "dates": int(keys.date.nunique()),
        "training_rows": int(len(keys)),
        "first_date": str(keys.date.min()),
        "last_date": str(keys.date.max()),
        "train_dates": int((keys.data_type == "train").groupby(keys.date).first().sum()),
        "validation_dates": int((keys.data_type == "validation").groupby(keys.date).first().sum()),
        "feature_count": len(features),
        "features": features,
        "feature_order_sha256": ordered_hash(features),
        "params": PARAMS,
        "source_sha256": sources,
        "prior_registration_sha256": json.loads(PRIOR_REGISTRATION.read_text())["registration_sha256"],
        "training_keys_sha256": sha256_file(keys_path),
        "selected_ids_sha256": selected_ids_sha256(selected[["id", "date"]]),
        "training_keys_order": "date ascending, SHA-256 sampling digest ascending, id ascending",
        "memory_preflight": memory_preflight(len(keys), len(features)),
        "source_row_order_used": False,
        "historical_evidence_status": "consumed_development_only",
        "prospective_submission_status": "not_yet_submitted",
    }
    config["registration_sha256"] = canonical_hash(config)
    write_json(output / "registration.json", config, exclusive=True)
    del universe, selected
    print(json.dumps({key: config[key] for key in ("candidate", "dates", "training_rows", "first_date", "last_date", "registration_sha256")}))
    return config


def _source_batches(source: Path, expected_type: str, features: list[str]):
    parquet = pq.ParquetFile(source)
    required = {"date", "numerai_ticker", "data_type", TARGET, *features}
    missing = sorted(required.difference(parquet.schema.names))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing[:10]}")
    for row_group in range(parquet.num_row_groups):
        keys = parquet.read_row_group(row_group, columns=["date", "numerai_ticker", "data_type"], use_threads=False).to_pandas()
        dates = normalize_sampling_dates(keys["date"])
        wanted = dates.le(CUTOFF) & keys["data_type"].astype(str).eq(expected_type)
        positions = np.flatnonzero(wanted.to_numpy())
        if not len(positions):
            continue
        table = parquet.read_row_group(
            row_group,
            columns=["date", "numerai_ticker", "data_type", TARGET, *features],
            use_threads=False,
        ).take(pa.array(positions, type=pa.int64()))
        frame = table.to_pandas()
        frame["date"] = normalize_sampling_dates(frame["date"])
        frame["numerai_ticker"] = frame["numerai_ticker"].astype(str)
        frame["id"] = frame["date"] + ":" + frame["numerai_ticker"]
        yield frame


def fit(output: Path) -> dict:
    output = output.resolve()
    registration_path = output / "registration.json"
    config = json.loads(registration_path.read_text(encoding="utf-8"))
    digest = config.get("registration_sha256")
    unsigned = dict(config)
    unsigned.pop("registration_sha256", None)
    if digest != canonical_hash(unsigned):
        raise ValueError("weekly registration hash mismatch")
    for path, expected in config["source_sha256"].items():
        if sha256_file(path) != expected:
            raise ValueError(f"source changed after preparation: {path}")
    keys_path = output / "training_keys.parquet"
    if sha256_file(keys_path) != config["training_keys_sha256"]:
        raise ValueError("training key snapshot changed after preparation")
    keys = pd.read_parquet(keys_path)
    features = config["features"]
    if list(keys.columns) != ["id", "date", "numerai_ticker", "data_type", TARGET, "sampling_hash"]:
        raise ValueError("training key schema changed")
    if len(keys) != config["training_rows"] or keys.id.duplicated().any():
        raise ValueError("training key count or uniqueness changed")
    if keys.groupby("date").size().ne(PER_DATE).any() or keys.date.nunique() != config["dates"]:
        raise ValueError("training key date support changed")
    preflight = memory_preflight(len(keys), len(features))
    matrix = np.empty((len(keys), len(features)), dtype=np.float32, order="F")
    labels = np.empty(len(keys), dtype=np.float32)
    filled = np.zeros(len(keys), dtype=np.bool_)
    key_index = pd.Index(keys.id.astype(str), name="id")
    started = time.monotonic()
    for source, expected_type in ((TRAIN_PATH, "train"), (VALIDATION_PATH, "validation")):
        for frame in _source_batches(source, expected_type, features):
            positions = key_index.get_indexer(frame.id.astype(str))
            keep = positions >= 0
            if not keep.any():
                continue
            positions = positions[keep]
            frame = frame.loc[keep].reset_index(drop=True)
            if filled[positions].any():
                raise ValueError("selected training IDs were encountered more than once")
            expected = keys.iloc[positions]
            if not np.array_equal(frame.id.to_numpy(), expected.id.to_numpy()):
                raise ValueError("training key alignment changed while reading raw sources")
            if not np.array_equal(frame.data_type.astype(str).to_numpy(), expected.data_type.astype(str).to_numpy()):
                raise ValueError("training source split changed")
            if not np.allclose(frame[TARGET].to_numpy(dtype=np.float64), expected[TARGET].to_numpy(dtype=np.float64), rtol=0, atol=1e-7):
                raise ValueError("training labels changed while reading raw sources")
            values = np.empty((len(frame), len(features)), dtype=np.float32)
            for column, feature in enumerate(features):
                column_values = frame[feature].to_numpy(dtype=np.float32, copy=False)
                if np.isinf(column_values).any():
                    raise ValueError(f"infinite values found in {feature}")
                values[:, column] = column_values
            matrix[positions] = values
            labels[positions] = frame[TARGET].to_numpy(dtype=np.float32)
            filled[positions] = True
    if not filled.all():
        missing = int((~filled).sum())
        raise ValueError(f"raw sources did not provide {missing} selected training rows")
    if not np.isfinite(labels).all() or ((labels < 0) | (labels > 1)).any():
        raise ValueError("training labels are invalid")
    frame = pd.DataFrame(matrix, columns=features, copy=False)
    if not np.shares_memory(frame.to_numpy(copy=False), matrix):
        raise ValueError("training DataFrame unexpectedly copied the dense matrix")
    fit_started = time.monotonic()
    print(json.dumps({"event": "weekly_full_mature_fit_start", "rows": len(keys), "materialize_seconds": fit_started - started}), flush=True)
    model = lgb.LGBMRegressor(**PARAMS).fit(frame, labels)
    fit_seconds = time.monotonic() - fit_started
    booster = model.booster_
    if booster.num_trees() != PARAMS["n_estimators"] or booster.feature_name() != features:
        raise ValueError("fitted LightGBM structure differs from the registered recipe")
    work = output / "fit_working"
    work.mkdir()
    tree = work / "model.txt"
    booster.save_model(str(tree))
    golden_dates = sorted(keys.date.unique())[-2:]
    mask = keys.date.isin(golden_dates).to_numpy()
    fixture = frame.loc[mask].copy()
    fixture.index = pd.MultiIndex.from_arrays(
        [keys.loc[mask, "date"].to_numpy(), keys.loc[mask, "numerai_ticker"].to_numpy()],
        names=["date", "numerai_ticker"],
    )
    component = export_lgbm(booster, features)
    native = np.asarray(booster.predict(fixture, num_threads=1, validate_features=True), dtype=np.float64)
    reloaded = np.asarray(lgb.Booster(model_file=str(tree)).predict(fixture, num_threads=1, validate_features=True), dtype=np.float64)
    expected_rank = pd.Series(native, index=fixture.index).groupby(level="date", sort=False).rank(method="average", pct=True)
    fixture.to_parquet(work / "golden_features.parquet")
    expected_rank.to_frame("prediction").to_parquet(work / "golden_predictions.parquet")
    save_bundle([component], [1.0], work / "inference_bundle", metadata={
        **FLAGS,
        "version": VERSION,
        "candidate": CANDIDATE,
        "target": TARGET,
        "data_version": "v6.0",
        "input_contract": "raw_feature_subset_v1",
        "feature_names": features,
        "feature_names_sha256": ordered_hash(features),
        "training_rows": len(keys),
        "training_dates": int(keys.date.nunique()),
        "rows_per_date": PER_DATE,
        "maturity_cutoff": CUTOFF,
        "sampling_version": HASH_SAMPLING_VERSION,
        "sampling_seed": SAMPLING_SEED,
        "registration_sha256": digest,
        "actual_trees": booster.num_trees(),
        "model_sha256": sha256_file(tree),
        "fit_seconds": fit_seconds,
    })
    bundle = load_bundle(work / "inference_bundle")
    portable = make_predict(bundle["components"], bundle["weights"])(fixture, None)
    result = {
        **FLAGS,
        "version": VERSION,
        "candidate": CANDIDATE,
        "target": TARGET,
        "data_version": "v6.0",
        "registration_sha256": digest,
        "training_rows": len(keys),
        "training_dates": int(keys.date.nunique()),
        "rows_per_date": PER_DATE,
        "maturity_cutoff": CUTOFF,
        "sampling_version": HASH_SAMPLING_VERSION,
        "sampling_seed": SAMPLING_SEED,
        "selected_ids_sha256": config["selected_ids_sha256"],
        "actual_trees": booster.num_trees(),
        "fit_seconds": fit_seconds,
        "materialize_seconds": fit_started - started,
        "model_sha256": sha256_file(tree),
        "bundle_sha256": sha256_file(work / "inference_bundle/bundle.json"),
        "golden_rows": len(fixture),
        "native_reload_error": parity(native, reloaded, "weekly reload"),
        "portable_raw_error": parity(native, predict_component(bundle["components"][0], fixture), "weekly portable raw"),
        "portable_rank_error": parity(expected_rank.to_numpy(), portable.prediction.to_numpy(), "weekly portable rank"),
        "runtime": runtime(),
        "memory_preflight": preflight,
        "resources": memory_snapshot(),
        "finished_utc": now(),
    }
    write_json(work / "summary.json", result, exclusive=True)
    work.rename(output / "fit")
    del model, booster, frame, matrix, labels
    print(json.dumps({key: result[key] for key in ("candidate", "training_rows", "training_dates", "fit_seconds", "portable_raw_error", "portable_rank_error")}), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else fit)(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
