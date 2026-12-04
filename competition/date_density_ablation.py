"""Consumed-development ablation for training-date density.

The three arms use one deterministic 2,048-stock sample on every available
weekly date. They differ only in which training dates are admitted. The frozen
K512 feature order, LightGBM recipe, validation support, and scoring code are
shared. This module never uploads, submits, stakes, or mutates production.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition.deterministic_sampling import select_per_date_hash_keys
from competition.fold_local_residual_ic_selection import BASE_PARAMS, TARGET, BENCHMARK
from competition.matched_neutralized_diagnostic import score_group
from competition.neutralized_diagnostic import NEUTRALIZER_COLUMNS, NEUTRALIZER_SOURCE
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores, max_drawdown

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "storage/datasets/v6.0/train.parquet"
VALIDATION_PATH = ROOT / "storage/datasets/v6.0/validation.parquet"
BENCHMARK_PATH = ROOT / "storage/datasets/v6.0/validation_benchmark_models.parquet"
FEATURES_JSON = ROOT / "example-scripts/numerai/v6.0/features.json"
P0_DIR = ROOT / "local_research/full_support_recipe_20261112"
OUTPUT = ROOT / "local_research/date_density_ablation_20261118"
ROWS_PER_DATE = 2048
DATE_STRIDES = {"every_4_weeks": 4, "every_2_weeks": 2, "weekly": 1}
FOLDS = {
    0: {"validation_start": 836, "validation_end": 939, "train_end": 821},
    1: {"validation_start": 940, "validation_end": 1096, "train_end": 925},
}
PARAMS = {**BASE_PARAMS, "max_bin": 255}
BOOTSTRAP = {"block_length": 13, "n_resamples": 4000, "seed": 20261118, "confidence": 0.95}
FLAGS = {
    "selection_eligible": False,
    "production_promotion": False,
    "submission_performed": False,
    "stake_performed": False,
    "official_nmmc": None,
}
VERSION = "date-density-ablation-v1"
PANEL_COLUMNS = ["id", "date", "era", "numerai_ticker", TARGET]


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


def ordered_ids_hash(ids: Iterable[str]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def write_json(path: str | Path, value: object, *, exclusive: bool = False) -> None:
    with Path(path).open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def runtime() -> dict:
    import importlib.metadata
    import lightgbm as lgb

    library = Path(lgb.basic._LIB._name).resolve()
    names = ("lightgbm", "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "numerai-tools")
    return {
        "python": platform.python_version(),
        "executable": str(Path(__import__("sys").executable).resolve()),
        "platform": platform.platform(),
        "lightgbm_library_sha256": sha256_file(library),
        "packages": {name: importlib.metadata.version(name) for name in names},
    }


def resources() -> dict:
    return {
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        "memory_max": Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if Path("/sys/fs/cgroup/memory.max").is_file()
        else None,
    }


def build_era_schedule(start: int, end: int, stride: int) -> list[int]:
    if start != 1 or end < start or stride <= 0:
        raise ValueError("date schedule must start at era 1, have positive stride, and end after start")
    if stride not in DATE_STRIDES.values():
        raise ValueError("stride is not one of the registered date densities")
    return list(range(start, end + 1, stride))


def validate_density_contract(schedules: dict[str, list[int]], *, train_end: int) -> None:
    if set(schedules) != set(DATE_STRIDES):
        raise ValueError("density schedule names differ from the registered arms")
    for name, stride in DATE_STRIDES.items():
        expected = build_era_schedule(1, train_end, stride)
        if schedules[name] != expected:
            raise ValueError(f"{name} schedule is not anchored at era 1 or has the wrong date density")


def _era_from_dates(values: pd.Series) -> pd.Series:
    dates = pd.to_datetime(values, format="%Y-%m-%d", errors="raise")
    offsets = (dates - pd.Timestamp("2003-01-03")).dt.days
    if (offsets < 0).any() or (offsets % 7).ne(0).any():
        raise ValueError("dates are outside the weekly Numerai calendar")
    return (offsets // 7 + 1).astype("int64")


def _date_for_era(era: int) -> str:
    return (pd.Timestamp("2003-01-03") + pd.Timedelta(weeks=era - 1)).strftime("%Y-%m-%d")


def select_training_keys(universe: pd.DataFrame, *, rows_per_date: int) -> pd.DataFrame:
    required = {"id", "date", "era", "numerai_ticker", TARGET}
    if not required.issubset(universe.columns) or universe.empty:
        raise ValueError("training universe is missing required columns")
    if universe.id.isna().any() or universe.id.duplicated().any():
        raise ValueError("training universe IDs must be unique and non-null")
    if universe.groupby("date").size().lt(rows_per_date).any():
        raise ValueError("a training date has insufficient population for the requested stock sample")
    if not np.isfinite(universe[TARGET].to_numpy(dtype=float)).all():
        raise ValueError("training universe contains nonfinite target values")
    base = universe[["id", "date"]].copy()
    sampled = select_per_date_hash_keys(base, rows_per_date)
    metadata = universe.set_index("id")[["date", "era", "numerai_ticker", TARGET]]
    aligned = metadata.loc[sampled.id].reset_index()
    if not np.array_equal(aligned.date.astype(str), sampled.date.astype(str)):
        raise ValueError("sampled metadata date changed")
    aligned["sampling_hash"] = sampled.sampling_hash.to_numpy()
    counts = aligned.groupby("era").size()
    if not counts.eq(rows_per_date).all():
        raise ValueError("sampled support does not contain the fixed rows per date")
    return aligned[["id", "date", "era", "numerai_ticker", TARGET, "sampling_hash"]]


def training_support_manifest(
    keys: pd.DataFrame,
    eras: Iterable[int],
    *,
    rows_per_date: int,
) -> dict:
    """Describe and validate one canonical density arm's training support.

    The support hash is based on IDs sorted by era and ID, so it is invariant to
    Parquet row-group or source-row ordering. The requested era set is exact and
    every selected era must contain the fixed stock count.
    """
    required = {"id", "era"}
    if not required.issubset(keys.columns) or keys.empty:
        raise ValueError("training support is missing required columns")
    if isinstance(rows_per_date, bool) or not isinstance(rows_per_date, int) or rows_per_date <= 0:
        raise ValueError("rows_per_date must be a positive integer")
    expected_eras = [int(era) for era in eras]
    if not expected_eras or len(set(expected_eras)) != len(expected_eras):
        raise ValueError("training support eras must be nonempty and unique")
    if keys["id"].isna().any() or keys["id"].duplicated().any():
        raise ValueError("training support IDs must be unique and non-null")
    try:
        observed_eras = keys["era"].astype("int64")
    except (TypeError, ValueError) as exc:
        raise ValueError("training support eras must be integers") from exc
    if not np.array_equal(keys["era"].to_numpy(), observed_eras.to_numpy()):
        raise ValueError("training support eras must be integer-valued")
    expected_set = set(expected_eras)
    observed_set = set(observed_eras.tolist())
    if observed_set != expected_set:
        raise ValueError("training support era support differs from the registered schedule")
    ordered = keys.assign(era=observed_eras).sort_values(["era", "id"], kind="stable")
    counts = ordered.groupby("era", sort=True).size()
    if not counts.eq(rows_per_date).all():
        raise ValueError("training support does not contain the required rows per era")
    ids = ordered["id"].astype(str).tolist()
    era_values = ordered["era"].astype(int).tolist()
    return {
        "rows": int(len(ordered)),
        "dates": int(len(expected_eras)),
        "first_era": int(min(expected_eras)),
        "last_era": int(max(expected_eras)),
        "rows_per_date": int(rows_per_date),
        "ordered_ids_sha256": ordered_ids_hash(ids),
        "ordered_eras_sha256": ordered_ids_hash([str(era) for era in era_values]),
    }


def load_key_universe(max_era: int = 1096) -> pd.DataFrame:
    frames = []
    max_date = _date_for_era(max_era)
    for path in (TRAIN_PATH, VALIDATION_PATH):
        frame = pd.read_parquet(path, columns=["date", "numerai_ticker", TARGET],
                                filters=[("date", "<=", max_date)], use_threads=False)
        frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m-%d")
        frame["id"] = frame.date + ":" + frame.numerai_ticker.astype(str)
        frame["era"] = _era_from_dates(frame.date)
        frames.append(frame[["id", "date", "era", "numerai_ticker", TARGET]])
    universe = pd.concat(frames, ignore_index=True)
    universe = universe.loc[universe.era.le(max_era)].reset_index(drop=True)
    if universe.id.duplicated().any():
        raise ValueError("raw source contains duplicate IDs")
    counts = universe.groupby("era").size()
    if counts.index.tolist() != list(range(1, max_era + 1)) or counts.lt(ROWS_PER_DATE).any():
        raise ValueError("raw source does not cover every weekly era with enough stocks")
    return universe


def load_features(fold: int) -> tuple[dict, list[str]]:
    path = P0_DIR / "frozen" / f"p1_fold{fold}_manifest.json"
    payload = json.loads(path.read_text())
    unsigned = dict(payload)
    digest = unsigned.pop("manifest_sha256", None)
    if digest != canonical_hash(unsigned):
        raise ValueError("frozen K512 feature manifest hash mismatch")
    if (payload.get("fold") != fold or payload.get("target") != TARGET
            or payload.get("selection_eligible") is not False
            or payload.get("production_promotion") is not False):
        raise ValueError("feature recipe fold, target, or eligibility contract differs")
    features = [str(item["feature"]) for item in payload["selected_features"]]
    metadata = json.loads(FEATURES_JSON.read_text())
    allowed = set(metadata["feature_sets"]["all"]) - {"feature_country"}
    if len(features) != 512 or len(set(features)) != 512 or not set(features).issubset(allowed):
        raise ValueError("frozen K512 manifest is not a valid numeric feature recipe")
    return payload, features


def materialize_panel(output: Path, fold: int, selected: pd.DataFrame, features: list[str]) -> dict:
    path = output / "frozen" / f"fold{fold}_weekly_panel.parquet"
    partial = path.with_suffix(path.suffix + ".partial")
    if path.exists() or partial.exists():
        raise FileExistsError(f"training panel already exists: {path}")
    wanted = selected.set_index("id", verify_integrity=True)
    writer = None
    seen: set[str] = set()
    rows_written = 0
    try:
        for source_path in (TRAIN_PATH, VALIDATION_PATH):
            parquet = pq.ParquetFile(source_path)
            required = {"date", "numerai_ticker", TARGET, *features}
            missing = sorted(required.difference(parquet.schema.names))
            if missing:
                raise ValueError(f"{source_path} is missing required features: {missing[:5]}")
            for row_group in range(parquet.num_row_groups):
                keys = parquet.read_row_group(row_group, columns=["date", "numerai_ticker"]).to_pandas()
                date = pd.to_datetime(keys.date, format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m-%d")
                ids = date + ":" + keys.numerai_ticker.astype(str)
                positions = np.flatnonzero(ids.isin(wanted.index).to_numpy())
                if not len(positions):
                    continue
                selected_ids = ids.iloc[positions].astype(str).tolist()
                if seen.intersection(selected_ids):
                    raise ValueError("raw sources contain duplicate selected IDs")
                table = parquet.read_row_group(
                    row_group, columns=["date", "numerai_ticker", TARGET, *features]
                ).take(pa.array(positions, type=pa.int64()))
                frame = table.to_pandas()
                frame.insert(0, "id", selected_ids)
                frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m-%d")
                frame["era"] = _era_from_dates(frame.date)
                expected = wanted.loc[selected_ids]
                if not np.array_equal(frame.date.to_numpy(), expected.date.to_numpy()):
                    raise ValueError("materialized panel date differs from frozen key")
                if not np.array_equal(frame["era"].to_numpy(), expected.era.to_numpy()):
                    raise ValueError("materialized panel era differs from frozen key")
                if not np.array_equal(frame.numerai_ticker.astype(str).to_numpy(), expected.numerai_ticker.astype(str).to_numpy()):
                    raise ValueError("materialized panel ticker differs from frozen key")
                if not np.allclose(frame[TARGET].to_numpy(dtype=float), expected[TARGET].to_numpy(dtype=float), rtol=0, atol=1e-7):
                    raise ValueError("materialized panel target differs from frozen key")
                frame = frame[[*PANEL_COLUMNS, *features]]
                out_table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(partial, out_table.schema, compression="zstd")
                elif not out_table.schema.equals(writer.schema, check_metadata=False):
                    raise ValueError("training panel schema changed")
                writer.write_table(out_table)
                seen.update(selected_ids)
                rows_written += len(frame)
    except Exception:
        if writer is not None:
            writer.close()
        partial.unlink(missing_ok=True)
        raise
    finally:
        if writer is not None:
            writer.close()
    if seen != set(wanted.index) or rows_written != len(selected):
        partial.unlink(missing_ok=True)
        raise ValueError(f"training panel support mismatch {rows_written}/{len(selected)}")
    partial.replace(path)
    result = {
        "path": str(path.resolve()),
        "rows": rows_written,
        "dates": int(selected.date.nunique()),
        "first_era": int(selected.era.min()),
        "last_era": int(selected.era.max()),
        "feature_count": len(features),
        "ordered_ids_sha256": ordered_ids_hash(
            pd.read_parquet(path, columns=["id"], use_threads=False).id.tolist()
        ),
        "sha256": sha256_file(path),
    }
    write_json(path.with_suffix(path.suffix + ".manifest.json"), result, exclusive=True)
    return result


def prepare(output: Path = OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing experiment: {output}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "frozen").mkdir()
    from competition import deterministic_sampling, fold_local_residual_ic_selection as selection
    from competition import matched_neutralized_diagnostic as matched
    from competition import neutralized_diagnostic as neutral
    from competition import neutralized_scoring as neutral_scoring
    from competition import scoring
    from competition import date_density_ablation_reporting as reporting

    sources = [TRAIN_PATH, VALIDATION_PATH, BENCHMARK_PATH, NEUTRALIZER_SOURCE, FEATURES_JSON,
               Path(__file__), Path(deterministic_sampling.__file__), Path(selection.__file__),
               Path(matched.__file__), Path(neutral.__file__), Path(neutral_scoring.__file__),
               Path(scoring.__file__), Path(reporting.__file__)]
    for fold in FOLDS:
        manifest_path = P0_DIR / "frozen" / f"p1_fold{fold}_manifest.json"
        sources.append(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        sources.append(Path(manifest["ranking_path"]))
    source_hashes = {str(path.resolve()): sha256_file(path) for path in sources}
    universe = load_key_universe(max_era=max(FOLDS[fold]["train_end"] for fold in FOLDS))
    sampled = select_training_keys(universe, rows_per_date=ROWS_PER_DATE)
    sampled.to_parquet(output / "frozen/common_sampled_keys.parquet", index=False, compression="zstd")
    sampled_hash = sha256_file(output / "frozen/common_sampled_keys.parquet")
    validation_support = _benchmark_frame()
    validation_rows_by_era = {
        str(int(era)): int(count)
        for era, count in validation_support.groupby("era").size().items()
    }
    expected_validation_eras = set(range(FOLDS[0]["validation_start"], FOLDS[1]["validation_end"] + 1))
    if set(map(int, validation_rows_by_era)) != expected_validation_eras:
        raise ValueError("benchmark validation support does not match the registered fold interval")
    folds = []
    for fold, definition in FOLDS.items():
        manifest, features = load_features(fold)
        train_keys = sampled.loc[sampled.era.le(definition["train_end"])].reset_index(drop=True)
        schedules = {name: build_era_schedule(1, definition["train_end"], stride) for name, stride in DATE_STRIDES.items()}
        validate_density_contract(schedules, train_end=definition["train_end"])
        panel = materialize_panel(output, fold, train_keys, features)
        panel_keys = pd.read_parquet(panel["path"], columns=["id", "era"], use_threads=False)
        training_support = {
            name: training_support_manifest(panel_keys.loc[panel_keys.era.isin(eras), ["id", "era"]], eras,
                                            rows_per_date=ROWS_PER_DATE)
            for name, eras in schedules.items()
        }
        folds.append(
            {
                "fold": fold,
                "train_end": definition["train_end"],
                "validation_start": definition["validation_start"],
                "validation_end": definition["validation_end"],
                "validation_eras": list(range(definition["validation_start"], definition["validation_end"] + 1)),
                "features": features,
                "feature_manifest_sha256": manifest["manifest_sha256"],
                "feature_order_sha256": ordered_ids_hash(features),
                "schedules": schedules,
                "train_rows_by_density": {name: len(eras) * ROWS_PER_DATE for name, eras in schedules.items()},
                "training_support_by_density": training_support,
                "panel": panel,
                "sampled_key_count": len(train_keys),
                "sampled_key_sha256": ordered_ids_hash(train_keys.id),
            }
        )
    registration = {
        "version": VERSION,
        "status": "PREPARED_NOT_FITTED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **FLAGS,
        "target": TARGET,
        "benchmark": BENCHMARK,
        "rows_per_date": ROWS_PER_DATE,
        "date_strides": DATE_STRIDES,
        "params": PARAMS,
        "bootstrap": BOOTSTRAP,
        "runtime": runtime(),
        "source_sha256": source_hashes,
        "common_sample_sha256": sampled_hash,
        "folds": folds,
        "validation_support": {
            "first_era": 836,
            "last_era": 1096,
            "rows": int(sum(validation_rows_by_era.values())),
            "first_date": _date_for_era(836),
            "last_date": _date_for_era(1096),
            "rows_by_era": validation_rows_by_era,
            "scoring_scope": "complete validation cross-sections from raw validation.parquet",
        },
        "limitations": [
            "All labels are consumed 2019-2023 development evidence.",
            "The deterministic hash sample differs from the legacy all_support sample, so legacy OOF scores are not causal controls.",
            "Neutralized benchmark contribution is a public-benchmark proxy, not official NMMC.",
            "No result authorizes production promotion, upload, submission, staking, or Top 1% claims.",
        ],
    }
    registration["registration_sha256"] = canonical_hash(registration)
    write_json(output / "registration.json", registration, exclusive=True)
    return registration


def load_registration(output: Path, *, allow_registered_runner_change: bool = False) -> dict:
    output = Path(output).resolve()
    registration = json.loads((output / "registration.json").read_text())
    unsigned = dict(registration)
    digest = unsigned.pop("registration_sha256", None)
    if digest != canonical_hash(unsigned) or registration.get("version") != VERSION:
        raise ValueError("registration hash or version mismatch")
    if registration.get("params") != PARAMS or registration.get("rows_per_date") != ROWS_PER_DATE:
        raise ValueError("registered model parameters changed")
    if any(registration.get(key) != value for key, value in FLAGS.items()):
        raise ValueError("production safety flags changed")
    if registration.get("runtime") != runtime():
        raise ValueError("runtime changed after preparation")
    common_keys = output / "frozen/common_sampled_keys.parquet"
    if sha256_file(common_keys) != registration["common_sample_sha256"]:
        raise ValueError("common sampled training keys changed")
    for path, expected in registration["source_sha256"].items():
        if sha256_file(path) != expected:
            if allow_registered_runner_change and Path(path).resolve() == Path(__file__).resolve():
                continue
            raise ValueError(f"source changed after preparation: {path}")
    for fold in registration["folds"]:
        panel = Path(fold["panel"]["path"])
        if sha256_file(panel) != fold["panel"]["sha256"]:
            raise ValueError(f"training panel changed: {panel}")
        validate_density_contract(fold["schedules"], train_end=fold["train_end"])
        panel_keys = pd.read_parquet(panel, columns=["id", "era"], use_threads=False)
        for density, eras in fold["schedules"].items():
            actual = training_support_manifest(
                panel_keys.loc[panel_keys.era.isin(eras), ["id", "era"]],
                eras,
                rows_per_date=registration["rows_per_date"],
            )
            if actual != fold["training_support_by_density"][density]:
                raise ValueError(f"training support differs from registration: fold {fold['fold']} {density}")
    return registration


def _float32_matrix(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    matrix = np.empty((len(frame), len(features)), dtype=np.float32, order="F")
    for column, feature in enumerate(features):
        values = frame[feature].to_numpy(copy=False)
        if values.dtype not in (np.dtype("int8"), np.dtype("float32"), np.dtype("float64")):
            raise ValueError(f"unexpected feature dtype for {feature}: {values.dtype}")
        matrix[:, column] = values
    if np.isinf(matrix).any():
        raise ValueError("training feature matrix contains infinity")
    return matrix


def fit(output: Path, density: str, fold: int) -> dict:
    import lightgbm as lgb

    output = Path(output).resolve()
    registration = load_registration(output)
    if density not in DATE_STRIDES or fold not in FOLDS:
        raise ValueError("unknown density arm or fold")
    folder = output / "fits" / f"{density}_fold{fold}"
    if folder.exists():
        raise FileExistsError(f"fit already exists: {folder}")
    folder.mkdir(parents=True)
    write_json(folder / "fit_attempt.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "density": density,
        "fold": fold,
        "registration_sha256": registration["registration_sha256"],
        "status": "FIT_ATTEMPT_STARTED",
    }, exclusive=True)
    entry = registration["folds"][fold]
    eras = entry["schedules"][density]
    features = entry["features"]
    columns = [*PANEL_COLUMNS, *features]
    panel = pd.read_parquet(entry["panel"]["path"], columns=columns, filters=[("era", "in", eras)], use_threads=False)
    if len(panel) != len(eras) * ROWS_PER_DATE or not panel.groupby("era").size().eq(ROWS_PER_DATE).all():
        raise ValueError("density arm does not have exactly 2,048 training rows per selected era")
    actual_support = training_support_manifest(panel[["id", "era"]], eras, rows_per_date=ROWS_PER_DATE)
    if actual_support != entry["training_support_by_density"][density]:
        raise ValueError("density arm support differs from its frozen registration")
    matrix = _float32_matrix(panel, features)
    frame = pd.DataFrame(matrix, columns=features, copy=False)
    if not np.shares_memory(frame.to_numpy(copy=False), matrix):
        raise ValueError("LightGBM input unexpectedly copied the training matrix")
    labels = panel[TARGET].to_numpy(dtype=np.float32, copy=True)
    started = time.monotonic()
    model = lgb.LGBMRegressor(**PARAMS).fit(frame, labels)
    fit_seconds = time.monotonic() - started
    if model.n_estimators_ != 300 or model.booster_.feature_name() != features:
        raise ValueError("fitted model structure differs from registration")
    model_path = folder / "model.txt"
    model.booster_.save_model(str(model_path))
    golden_x = matrix[:64].copy()
    golden_pred = np.asarray(model.predict(golden_x, num_threads=1), dtype=np.float64)
    np.savez(folder / "golden.npz", x=golden_x, prediction=golden_pred, features=np.asarray(features))
    reload_pred = np.asarray(lgb.Booster(model_file=str(model_path)).predict(golden_x, num_threads=1), dtype=np.float64)
    if not np.allclose(golden_pred, reload_pred, atol=1e-12, rtol=1e-12):
        raise ValueError("serialized model Golden prediction differs")
    result = {
        "status": "FITTED_CONSUMED_DIAGNOSTIC",
        "density": density,
        "fold": fold,
        "registration_sha256": registration["registration_sha256"],
        "training_eras": eras,
        "training_rows": len(panel),
        "feature_count": len(features),
        "feature_order_sha256": ordered_ids_hash(features),
        "params": PARAMS,
        "actual_trees": model.n_estimators_,
        "fit_seconds": fit_seconds,
        "model_sha256": sha256_file(model_path),
        "golden_sha256": sha256_file(folder / "golden.npz"),
        "golden_max_abs_error": float(np.max(np.abs(golden_pred - reload_pred))),
        "runtime": runtime(),
        "resources": resources(),
        **FLAGS,
    }
    write_json(folder / "fit.json", result, exclusive=True)
    del model, frame, matrix, panel
    gc.collect()
    return result


def _iter_validation_batches(features: list[str], start_era: int, end_era: int, batch_size: int = 8192):
    parquet = pq.ParquetFile(VALIDATION_PATH)
    columns = ["date", "numerai_ticker", TARGET, *features]
    first_date, last_date = _date_for_era(start_era), _date_for_era(end_era)
    date_index = parquet.schema.names.index("date")
    row_groups = []
    for index in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(index).column(date_index).statistics
        if stats is None or (stats.max >= first_date and stats.min <= last_date):
            row_groups.append(index)
    for batch in parquet.iter_batches(row_groups=row_groups, columns=columns,
                                     batch_size=batch_size, use_threads=False):
        frame = batch.to_pandas()
        frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m-%d")
        frame["era"] = _era_from_dates(frame.date)
        frame = frame.loc[frame.era.between(start_era, end_era)].copy()
        if frame.empty:
            continue
        frame.insert(0, "id", frame.date + ":" + frame.numerai_ticker.astype(str))
        yield frame


def predict(output: Path, density: str, fold: int) -> dict:
    import lightgbm as lgb

    output = Path(output).resolve()
    registration = load_registration(output)
    if density not in DATE_STRIDES or fold not in FOLDS:
        raise ValueError("unknown density arm or fold")
    fold_entry = registration["folds"][fold]
    folder = output / "fits" / f"{density}_fold{fold}"
    fit_record = json.loads((folder / "fit.json").read_text())
    model_path = folder / "model.txt"
    if fit_record["model_sha256"] != sha256_file(model_path):
        raise ValueError("fit model hash differs")
    if (fit_record.get("registration_sha256") != registration["registration_sha256"]
            or fit_record.get("density") != density or fit_record.get("fold") != fold
            or fit_record.get("actual_trees") != 300
            or fit_record.get("feature_order_sha256") != fold_entry["feature_order_sha256"]):
        raise ValueError("fit metadata differs from its frozen registration")
    prediction_path = folder / "predictions.parquet"
    partial = prediction_path.with_suffix(".parquet.partial")
    if prediction_path.exists() or partial.exists():
        raise FileExistsError("prediction already exists")
    features = fold_entry["features"]
    model = lgb.Booster(model_file=str(model_path))
    if model.feature_name() != features or model.num_trees() != 300:
        raise ValueError("model structure differs from frozen feature recipe")
    writer = None
    rows = 0
    era_counts: dict[int, int] = {}
    started = time.monotonic()
    try:
        for frame in _iter_validation_batches(features, fold_entry["validation_start"], fold_entry["validation_end"]):
            values = np.asarray(model.predict(frame[features], num_threads=1, validate_features=True), dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("nonfinite validation predictions")
            result = frame[["id", "date", "era", "numerai_ticker", TARGET]].copy()
            result["cv_fold"] = fold
            result["prediction"] = values
            table = pa.Table.from_pandas(result, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
            writer.write_table(table)
            rows += len(result)
            for era, count in result.groupby("era").size().items():
                era_counts[int(era)] = era_counts.get(int(era), 0) + int(count)
    except Exception:
        if writer is not None:
            writer.close()
        partial.unlink(missing_ok=True)
        raise
    finally:
        if writer is not None:
            writer.close()
    expected_rows_by_era = {
        int(era): int(count)
        for era, count in registration["validation_support"]["rows_by_era"].items()
        if fold_entry["validation_start"] <= int(era) <= fold_entry["validation_end"]
    }
    if era_counts != expected_rows_by_era:
        partial.unlink(missing_ok=True)
        raise ValueError("validation predictions do not cover the exact registered rows per era")
    partial.replace(prediction_path)
    result = {
        "status": "PREDICTED_COMPLETE_VALIDATION",
        "density": density,
        "fold": fold,
        "registration_sha256": registration["registration_sha256"],
        "rows": rows,
        "validation_eras": len(era_counts),
        "validation_rows_by_era": era_counts,
        "prediction_sha256": sha256_file(prediction_path),
        "seconds": time.monotonic() - started,
        "runtime": runtime(),
        **FLAGS,
    }
    write_json(folder / "predict.json", result, exclusive=True)
    return result


def _summary(values: pd.Series) -> dict:
    values = values.astype(float)
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    return {"mean": mean, "std": std, "sharpe": mean / std if std else None,
            "max_drawdown": max_drawdown(values.to_numpy()), "n_eras": int(len(values))}


def _benchmark_frame() -> pd.DataFrame:
    benchmark = pd.read_parquet(BENCHMARK_PATH,
                                filters=[("date", ">=", _date_for_era(836)),
                                         ("date", "<=", _date_for_era(1096))], use_threads=False)
    benchmark["date"] = pd.to_datetime(benchmark.date, format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m-%d")
    benchmark["id"] = benchmark.date + ":" + benchmark.numerai_ticker.astype(str)
    benchmark["era"] = _era_from_dates(benchmark.date)
    result = benchmark[["id", "date", "era", "numerai_ticker", BENCHMARK]].copy()
    if result.id.duplicated().any() or result.era.min() != 836 or result.era.max() != 1096:
        raise ValueError("public benchmark does not cover the registered validation interval")
    if not np.array_equal(result.id.to_numpy(), (result.date + ":" + result.numerai_ticker.astype(str)).to_numpy()):
        raise ValueError("public benchmark IDs do not match date and ticker")
    if result.groupby("era").size().lt(1).any() or result[BENCHMARK].isna().any():
        raise ValueError("public benchmark has incomplete or missing values")
    return result


def _validate_prediction_frame(
    frame: pd.DataFrame,
    registration: dict,
    *,
    expected_eras: set[int] | None = None,
) -> None:
    required = {"id", "date", "era", "numerai_ticker", "cv_fold", TARGET, "prediction"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("prediction frame is missing required columns")
    if frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError("prediction IDs must be unique and non-null")
    dates = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m-%d")
    tickers = frame.numerai_ticker.astype(str)
    expected_ids = dates + ":" + tickers
    if not np.array_equal(frame.id.astype(str).to_numpy(), expected_ids.to_numpy()):
        raise ValueError("prediction IDs do not match date and ticker")
    derived_eras = _era_from_dates(dates)
    try:
        eras = frame.era.astype("int64")
    except (TypeError, ValueError) as exc:
        raise ValueError("prediction eras must be integers") from exc
    if not np.array_equal(eras.to_numpy(), derived_eras.to_numpy()):
        raise ValueError("prediction dates and eras do not match")
    support = registration["validation_support"]
    expected_counts = {
        int(era): int(count)
        for era, count in support["rows_by_era"].items()
        if expected_eras is None or int(era) in expected_eras
    }
    counts = {int(era): int(count) for era, count in frame.groupby(eras).size().items()}
    if set(counts) != set(expected_counts) or counts != expected_counts:
        raise ValueError("prediction frame does not have exact registered full-cross-section support")
    expected_fold_by_era = {}
    for fold in registration["folds"]:
        for era in range(fold["validation_start"], fold["validation_end"] + 1):
            expected_fold_by_era[era] = fold["fold"]
    expected_folds = eras.map(expected_fold_by_era)
    if expected_folds.isna().any() or not np.array_equal(frame.cv_fold.to_numpy(), expected_folds.to_numpy()):
        raise ValueError("prediction fold labels do not match registered validation folds")
    if not np.array_equal(dates.to_numpy(), eras.map(_date_for_era).to_numpy()):
        raise ValueError("prediction calendar dates do not match era numbering")
    targets = frame[TARGET].to_numpy(dtype=float)
    predictions = frame.prediction.to_numpy(dtype=float)
    if (not np.isfinite(targets).all() or not np.isfinite(predictions).all()
            or not np.logical_and(targets >= 0, targets <= 1).all()):
        raise ValueError("prediction targets or values are invalid")


def _validate_prediction_alignment(reference: pd.DataFrame, candidate: pd.DataFrame) -> None:
    if set(reference.id) != set(candidate.id):
        raise ValueError("density arms do not have identical prediction IDs")
    aligned = candidate.set_index("id").loc[reference.id]
    for column in ("date", "era", "numerai_ticker", "cv_fold", TARGET):
        left = reference[column].to_numpy()
        right = aligned[column].to_numpy()
        if column == TARGET:
            equal = np.allclose(left.astype(float), right.astype(float), rtol=0, atol=1e-7)
        else:
            equal = np.array_equal(left.astype(str), right.astype(str))
        if not equal:
            raise ValueError(f"density arm metadata differs by ID: {column}")


def _prediction_frame(output: Path, density: str, registration: dict) -> pd.DataFrame:
    parts = []
    for fold in FOLDS:
        folder = output / "fits" / f"{density}_fold{fold}"
        record = json.loads((folder / "predict.json").read_text())
        path = folder / "predictions.parquet"
        if (record.get("prediction_sha256") != sha256_file(path)
                or record.get("registration_sha256") != registration["registration_sha256"]
                or record.get("density") != density or record.get("fold") != fold
                or record.get("status") != "PREDICTED_COMPLETE_VALIDATION"):
            raise ValueError("prediction hash differs")
        frame = pd.read_parquet(path, use_threads=False)
        fold_eras = set(range(FOLDS[fold]["validation_start"], FOLDS[fold]["validation_end"] + 1))
        _validate_prediction_frame(frame, registration, expected_eras=fold_eras)
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    _validate_prediction_frame(frame, registration)
    return frame


def _neutralizer_groups(batch_size: int = 8192):
    parquet = pq.ParquetFile(NEUTRALIZER_SOURCE)
    columns = ["date", "numerai_ticker", *NEUTRALIZER_COLUMNS]
    pending = None
    for batch in parquet.iter_batches(columns=columns, batch_size=batch_size, use_threads=False):
        frame = batch.to_pandas()
        frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m-%d")
        combined = pd.concat([pending, frame], ignore_index=True) if pending is not None else frame
        last_date = combined.date.iloc[-1]
        for date, group in combined.loc[combined.date.ne(last_date)].groupby("date", sort=False):
            group = group.copy()
            group["id"] = group.date + ":" + group.numerai_ticker.astype(str)
            yield date, group.set_index("id", verify_integrity=True).sort_index()
        pending = combined.loc[combined.date.eq(last_date)].copy()
    if pending is not None and not pending.empty:
        pending["id"] = pending.date + ":" + pending.numerai_ticker.astype(str)
        yield pending.date.iloc[0], pending.set_index("id", verify_integrity=True).sort_index()


def score(output: Path) -> dict:
    output = Path(output).resolve()
    generated_outputs = (
        output / "raw_per_era.csv",
        output / "neutralized_per_era.csv",
        output / "date_density_ablation.png",
        output / "summary.json",
        output / "experiment.md",
    )
    if any(path.exists() for path in generated_outputs):
        raise FileExistsError("score artifacts already exist; refusing to overwrite the frozen experiment")
    registration = load_registration(output)
    benchmark = _benchmark_frame()
    predictions = {
        density: _prediction_frame(output, density, registration)
        for density in DATE_STRIDES
    }
    reference = predictions["every_4_weeks"]
    benchmark = benchmark.loc[benchmark.era.between(836, 1096)].reset_index(drop=True)
    expected_rows_by_era = {
        int(era): int(count)
        for era, count in registration["validation_support"]["rows_by_era"].items()
    }
    benchmark_rows_by_era = {int(era): int(count) for era, count in benchmark.groupby("era").size().items()}
    if (len(benchmark) != registration["validation_support"]["rows"]
            or benchmark_rows_by_era != expected_rows_by_era):
        raise ValueError("public benchmark support changed after preparation")
    for frame in predictions.values():
        _validate_prediction_frame(frame, registration)
        _validate_prediction_alignment(reference, frame)
    expected_ids = set(benchmark.id)
    if any(set(frame.id) != expected_ids for frame in predictions.values()):
        raise ValueError("density arms do not have identical full validation support")
    cells = {}
    raw_per_era = []
    for density, frame in predictions.items():
        scored = frame[["id", "era", TARGET, "prediction", "cv_fold"]].copy()
        metrics = evaluate_predictions(scored, benchmark[["id", "era", BENCHMARK]])
        per_era = per_era_scores(scored, benchmark[["id", "era", BENCHMARK]])
        per_era["cv_fold"] = frame.groupby("era").cv_fold.first().reindex(per_era.index).to_numpy()
        per_era["density"] = density
        raw_per_era.append(per_era.reset_index())
        cells[density] = metrics
    merged = reference[["id", "date", "era", "numerai_ticker", TARGET, "cv_fold"]].copy()
    for density, frame in predictions.items():
        values = frame.set_index("id").loc[merged.id, "prediction"].to_numpy()
        merged[density] = values
    benchmark_indexed = benchmark.set_index("id").loc[merged.id]
    merged[BENCHMARK] = benchmark_indexed[BENCHMARK].to_numpy()
    neutral_records = []
    prediction_by_date = merged.set_index("id")
    expected_dates = set(merged.date)
    seen_dates = set()
    for date, neutralizers in _neutralizer_groups():
        if date not in expected_dates:
            continue
        ordered = prediction_by_date.loc[prediction_by_date.date.eq(date)].sort_index()
        if set(ordered.index) != set(neutralizers.index):
            raise ValueError(f"neutralizer support differs on {date}")
        neutralizers = neutralizers.loc[ordered.index]
        if len(ordered) < 1 or not np.isfinite(neutralizers[NEUTRALIZER_COLUMNS].to_numpy(dtype=float)).all():
            raise ValueError(f"invalid neutralizer values on {date}")
        values = score_group(
            ordered[list(DATE_STRIDES)],
            ordered[TARGET],
            neutralizers[NEUTRALIZER_COLUMNS],
            ordered[BENCHMARK],
        )
        for density, result in values.items():
            neutral_records.append({"date": date, "era": int(ordered.era.iloc[0]), "cv_fold": int(ordered.cv_fold.iloc[0]),
                                    "density": density, "rows": len(ordered), **result})
        seen_dates.add(date)
    if seen_dates != expected_dates:
        raise ValueError(f"neutralizer coverage differs: {len(seen_dates)}/{len(expected_dates)} dates")
    raw_table = pd.concat(raw_per_era, ignore_index=True)
    neutral_table = pd.DataFrame(neutral_records).sort_values(["era", "density"]).reset_index(drop=True)
    raw_table.to_csv(output / "raw_per_era.csv", index=False)
    neutral_table.to_csv(output / "neutralized_per_era.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for density in DATE_STRIDES:
        raw = raw_table.loc[raw_table.density.eq(density)].sort_values("era")
        neutral = neutral_table.loc[neutral_table.density.eq(density)].sort_values("era")
        axes[0].plot(raw.era, raw.bmc.cumsum(), label=density)
        axes[1].plot(neutral.era, neutral.neutral_bmc_proxy.cumsum(), label=density)
    axes[0].set_title("Cumulative public-benchmark BMC proxy")
    axes[1].set_title("Cumulative neutralized public-benchmark contribution proxy")
    axes[1].set_xlabel("Era")
    for axis in axes:
        axis.set_ylabel("Cumulative score")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "date_density_ablation.png", dpi=160)
    plt.close(figure)
    from competition.date_density_ablation_reporting import summarize_density_contrasts
    contrasts = summarize_density_contrasts(
        raw_table.assign(date=raw_table.era.astype(int).map(_date_for_era)),
        neutral_table,
    )
    primary = contrasts["weekly_minus_every_4_weeks"]["metrics"]["neutral_bmc_proxy"]
    primary_deltas = [*primary["fold_deltas"].values(), *primary["year_deltas"].values()]
    decision = "SUPPORTED_ON_CONSUMED_DEVELOPMENT_ONLY" if primary["paired"]["interval"][0] > 0 and all(x > 0 for x in primary_deltas) else "UNCONFIRMED"
    summary = {
        "status": "COMPLETED_CONSUMED_DEVELOPMENT_DIAGNOSTIC",
        **FLAGS,
        "registration_sha256": registration["registration_sha256"],
        "scores": cells,
        "contrasts": contrasts,
        "primary_diagnostic_decision": decision,
        "raw_per_era_sha256": sha256_file(output / "raw_per_era.csv"),
        "neutralized_per_era_sha256": sha256_file(output / "neutralized_per_era.csv"),
        "plot_sha256": sha256_file(output / "date_density_ablation.png"),
        "limitations": registration["limitations"],
    }
    write_json(output / "summary.json", summary, exclusive=True)
    report = [
        "# Training date-density ablation",
        "",
        "Status: `COMPLETED_CONSUMED_DEVELOPMENT_DIAGNOSTIC`",
        "",
        "The three arms use a common deterministic 2,048-stock weekly sample, frozen fold-local K512 features, and the same 300-tree LightGBM recipe. Only the training-date grid differs.",
        "",
        "| Arm | CORR | Raw BMC | Recent 200 BMC | Neutral corr | Neutral BMC proxy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for density in DATE_STRIDES:
        raw = cells[density]
        neutral = neutral_table.loc[neutral_table.density.eq(density)].set_index("era")
        report.append(f"| {density} | {raw['corr_mean']:.9f} | {raw['bmc_mean']:.9f} | {raw['bmc_last_200_eras']['mean']:.9f} | {neutral.neutral_corr.mean():.9f} | {neutral.neutral_bmc_proxy.mean():.9f} |")
    report += ["", "![Cumulative benchmark contribution diagnostics](date_density_ablation.png)", "",
               "## Paired density contrasts", ""]
    for name, contrast in contrasts.items():
        report.append(f"### {name.replace('_', ' ')}")
        for metric, result in contrast["metrics"].items():
            interval = result["paired"]["interval"]
            report.append(f"- `{metric}` delta {result['paired']['mean_delta']:+.9f}, 95% block interval [{interval[0]:+.9f}, {interval[1]:+.9f}], fold deltas {result['fold_deltas']}, year deltas {result['year_deltas']}")
    report += ["", f"Primary diagnostic decision: `{decision}`.", "All scores use consumed 2019-2023 labels. Neutral BMC is a public-benchmark proxy, not official NMMC. Secondary contrasts are exploratory. No arm is promoted or submitted by this run.", ""]
    (output / "experiment.md").write_text("\n".join(report), encoding="utf-8")
    return summary


def fit_all(output: Path) -> None:
    output = Path(output).resolve()
    load_registration(output)
    (output / "logs").mkdir(exist_ok=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    for density in DATE_STRIDES:
        for fold in FOLDS:
            log_path = output / "logs" / f"{density}_fold{fold}_fit.log"
            if log_path.exists():
                raise FileExistsError(f"fit log already exists: {log_path}")
            try:
                with log_path.open("x", encoding="utf-8") as log:
                    subprocess.run(
                        [sys.executable, "-m", "competition.date_density_ablation", "fit",
                         "--output", str(output), "--density", density, "--fold", str(fold)],
                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                        text=True, check=True, timeout=3600,
                    )
            except Exception as error:
                write_json(output / "logs" / f"{density}_fold{fold}_failure.json",
                           {"type": type(error).__name__, "message": str(error),
                            "log_sha256": sha256_file(log_path)}, exclusive=True)
                raise


def predict_all(output: Path) -> None:
    for density in DATE_STRIDES:
        for fold in FOLDS:
            predict(output, density, fold)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "fit-all", "predict", "predict-all", "score", "resume-score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--density", choices=tuple(DATE_STRIDES))
    parser.add_argument("--fold", type=int, choices=tuple(FOLDS))
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    elif args.command == "fit":
        if args.density is None or args.fold is None:
            parser.error("fit requires --density and --fold")
        fit(output, args.density, args.fold)
    elif args.command == "fit-all":
        fit_all(output)
    elif args.command == "predict":
        if args.density is None or args.fold is None:
            parser.error("predict requires --density and --fold")
        predict(output, args.density, args.fold)
    elif args.command == "predict-all":
        predict_all(output)
    elif args.command == "score":
        score(output)
    else:
        from competition.date_density_ablation_reporting import finalize
        finalize(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
