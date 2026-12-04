"""Paired weekly training-capacity diagnostic for Jupiter-60.

The runner compares a new 2,304-row-per-date weekly LightGBM arm with the
completed 2,048-row weekly arm from ``date_density_ablation``. It is a
consumed-development diagnostic and never uploads, submits, stakes, or changes
production state.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from competition import date_density_ablation as density
from competition.deterministic_sampling import select_per_date_hash_keys
from competition.matched_neutralized_diagnostic import score_group
from competition.neutralized_diagnostic import NEUTRALIZER_COLUMNS
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores

ROOT = Path(__file__).resolve().parents[1]
CONTROL_OUTPUT = ROOT / "local_research/date_density_ablation_20261118"
OUTPUT = ROOT / "local_research/weekly_capacity_ablation_20261118"
CONTROL_ARM = "weekly_2048"
CANDIDATE_ARM = "weekly_2304"
BASE_ROWS = 2048
CANDIDATE_ROWS = 2304
TARGET = density.TARGET
BENCHMARK = density.BENCHMARK
PARAMS = density.PARAMS
FOLDS = density.FOLDS
BOOTSTRAP = density.BOOTSTRAP
FLAGS = density.FLAGS
VERSION = "weekly-capacity-ablation-v1"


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


def ordered_ids_hash(ids) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def write_json(path: str | Path, value: object, *, exclusive: bool = False) -> None:
    with Path(path).open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def select_nested_capacity_keys(keys: pd.DataFrame, rows_per_date: int) -> pd.DataFrame:
    """Select a fixed hash prefix per date, refusing undersized dates."""
    required = {"id", "date"}
    if not required.issubset(keys.columns) or keys.empty:
        raise ValueError("capacity keys are missing required columns")
    counts = keys.groupby("date", sort=False).size()
    if counts.lt(rows_per_date).any():
        raise ValueError("insufficient population for requested capacity")
    selected = select_per_date_hash_keys(keys[["id", "date"]], rows_per_date)
    if not selected.groupby("date", sort=False).size().eq(rows_per_date).all():
        raise ValueError("capacity selection has incorrect per-date counts")
    return selected


def _attach_sampling_metadata(universe: pd.DataFrame, sampled: pd.DataFrame) -> pd.DataFrame:
    """Attach frozen universe metadata without changing the sampled row order."""
    required_universe = {"id", "date", "era", "numerai_ticker", TARGET}
    required_sample = {"id", "date", "sampling_hash"}
    if not required_universe.issubset(universe.columns) or not required_sample.issubset(sampled.columns):
        raise ValueError("sampling metadata is missing required columns")
    metadata = universe.set_index("id", verify_integrity=True)[
        ["date", "era", "numerai_ticker", TARGET]
    ]
    if sampled.id.isna().any() or sampled.id.duplicated().any() or not sampled.id.isin(metadata.index).all():
        raise ValueError("sampling metadata contains unknown or duplicate IDs")
    aligned = metadata.loc[sampled.id].reset_index()
    if not np.array_equal(aligned.date.astype(str).to_numpy(), sampled.date.astype(str).to_numpy()):
        raise ValueError("sampling metadata date differs from selected keys")
    aligned["sampling_hash"] = sampled.sampling_hash.to_numpy()
    return aligned[["id", "date", "era", "numerai_ticker", TARGET, "sampling_hash"]]


def _validate_capacity_support(frame: pd.DataFrame, rows_per_date: int) -> None:
    required = {"id", "date", "era"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("capacity support is missing required columns")
    if frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError("capacity support IDs must be unique and non-null")
    counts = frame.groupby("date", sort=False).size()
    if counts.empty or not counts.eq(rows_per_date).all():
        raise ValueError("capacity support has incorrect per-date counts")
    if frame.groupby("date", sort=False).era.nunique().ne(1).any():
        raise ValueError("capacity support has inconsistent era metadata")


def validate_nested_capacity_keys(
    small: pd.DataFrame,
    large: pd.DataFrame,
    *,
    small_rows: int,
    large_rows: int,
) -> None:
    """Require the smaller selected sample to be each date's larger prefix."""
    for label, frame, rows in (("small", small, small_rows), ("large", large, large_rows)):
        if frame.empty or frame.id.duplicated().any() or frame[["id", "date"]].isna().any().any():
            raise ValueError(f"{label} capacity keys are invalid")
        counts = frame.groupby("date", sort=False).size()
        if not counts.eq(rows).all():
            raise ValueError(f"{label} capacity keys have incorrect per-date counts")
    if list(small.date.drop_duplicates()) != list(large.date.drop_duplicates()):
        raise ValueError("capacity arms have different date support")
    small_ids_by_date = {
        date: group.id.tolist()
        for date, group in small.groupby("date", sort=False)
    }
    for date, large_group in large.groupby("date", sort=False):
        if small_ids_by_date[date] != large_group.head(small_rows).id.tolist():
            raise ValueError("small capacity is not the nested prefix of large capacity")


def validate_prediction_support(reference: pd.DataFrame, candidate: pd.DataFrame) -> None:
    """Require exact validation IDs and metadata, independent of row order."""
    if set(reference.id) != set(candidate.id):
        raise ValueError("exact validation IDs are required")
    aligned = candidate.set_index("id", verify_integrity=True).loc[reference.id]
    for column in ("date", "era", "cv_fold", TARGET):
        if column not in reference or column not in candidate:
            raise ValueError(f"prediction support is missing {column}")
        left, right = reference[column].to_numpy(), aligned[column].to_numpy()
        equal = np.allclose(left.astype(float), right.astype(float), rtol=0, atol=1e-7) if column == TARGET else np.array_equal(left, right)
        if not equal:
            raise ValueError(f"prediction support metadata differs in {column}")


def _validate_score_frame(frame: pd.DataFrame, arms: tuple[str, str]) -> None:
    required = {"date", "era", "cv_fold", "arm"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("score frame is missing required columns")
    if set(frame.arm) != set(arms) or frame.duplicated(["era", "arm"]).any():
        raise ValueError("score frame does not contain unique support for both capacity arms")
    supports = [set(group.era.astype(int)) for _, group in frame.groupby("arm")]
    if supports[0] != supports[1]:
        raise ValueError("capacity score arms have different era support")


def summarize_capacity_contrast(
    raw: pd.DataFrame,
    neutralized: pd.DataFrame,
    *,
    bootstrap: dict | None = None,
) -> dict:
    """Return paired raw and neutralized capacity contrasts."""
    bootstrap = bootstrap or BOOTSTRAP
    _validate_score_frame(raw, (CONTROL_ARM, CANDIDATE_ARM))
    _validate_score_frame(neutralized, (CONTROL_ARM, CANDIDATE_ARM))
    metrics = {
        "bmc": raw,
        "corr": raw,
        "neutral_bmc_proxy": neutralized,
        "neutral_corr": neutralized,
    }
    contrasts = {}
    for metric, frame in metrics.items():
        candidate = frame.loc[frame.arm.eq(CANDIDATE_ARM)].sort_values("era").set_index("era")
        control = frame.loc[frame.arm.eq(CONTROL_ARM)].sort_values("era").set_index("era")
        delta = candidate[metric] - control[metric]
        years = pd.to_datetime(candidate.date, format="%Y-%m-%d", errors="raise").dt.year
        contrasts[metric] = {
            **moving_block_bootstrap_delta(delta, **bootstrap),
            "recent_200_delta": float(delta.tail(200).mean()),
            "fold_deltas": {str(int(fold)): float(values.mean()) for fold, values in delta.groupby(candidate.cv_fold)},
            "year_deltas": {str(int(year)): float(values.mean()) for year, values in delta.groupby(years)},
        }
    primary = contrasts["neutral_bmc_proxy"]
    all_deltas = [*primary["fold_deltas"].values(), *primary["year_deltas"].values()]
    primary["primary_metric"] = "neutral_bmc_proxy"
    return {
        "primary_metric": "neutral_bmc_proxy",
        "primary_delta": primary,
        "metrics": contrasts,
        "primary_decision": "SUPPORTED_ON_CONSUMED_DEVELOPMENT_ONLY"
        if primary["interval"][0] > 0 and all(delta > 0 for delta in all_deltas)
        else "UNCONFIRMED",
    }


def _render_report(summary: dict) -> str:
    primary = summary["primary_contrast"]
    interval = primary["interval"]
    return "\n".join([
        "# Weekly training capacity ablation",
        "",
        "Status: `COMPLETED_CONSUMED_DEVELOPMENT_DIAGNOSTIC`",
        "",
        "The candidate adds rows per weekly training date while keeping the date grid, fold-local K512 features, LightGBM recipe, and validation support fixed.",
        "",
        "| Arm | Rows/date | CORR | Raw BMC | Neutral BMC proxy |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {arm} | {values['rows_per_date']} | {values['corr_mean']:.9f} | {values['bmc_mean']:.9f} | {values['neutral_bmc_proxy_mean']:.9f} |"
            for arm, values in summary["scores"].items()
        ],
        "",
        "## Primary contrast",
        "",
        f"`{CANDIDATE_ARM} - {CONTROL_ARM}` neutralized public-benchmark contribution proxy delta is `{primary['mean_delta']:+.9f}` with a 95% block interval `[{interval[0]:+.9f}, {interval[1]:+.9f}]`.",
        f"Fold deltas: `{primary['fold_deltas']}`. Calendar-year deltas: `{primary['year_deltas']}`.",
        "",
        f"Decision: `{summary['primary_decision']}`.",
        "",
        "The neutralized value is a public-benchmark contribution proxy on consumed 2019-2023 labels, not official NMMC. This run does not establish official NCORR/NMMC, production readiness, or Top 1% status. No model was uploaded, submitted, staked, or promoted.",
        "",
    ])


def _load_control_registration() -> dict:
    return density.load_registration(CONTROL_OUTPUT, allow_registered_runner_change=True)


def _read_control_registration_contract() -> dict:
    path = CONTROL_OUTPUT / "registration.json"
    registration = json.loads(path.read_text())
    unsigned = dict(registration)
    digest = unsigned.pop("registration_sha256", None)
    if digest != canonical_hash(unsigned) or registration.get("version") != density.VERSION:
        raise ValueError("control registration hash or version mismatch")
    return registration


def _control_predictions(control_registration: dict) -> pd.DataFrame:
    frame = density._prediction_frame(CONTROL_OUTPUT, "weekly", control_registration)
    return frame.rename(columns={"prediction": CONTROL_ARM})


def _validate_control_fit_receipt(
    record: dict,
    *,
    model_sha256: str,
    registration_sha256: str,
    fold: int,
    feature_order_sha256: str,
) -> None:
    if (
        record.get("status") != "FITTED_CONSUMED_DIAGNOSTIC"
        or record.get("registration_sha256") != registration_sha256
        or record.get("density") != "weekly"
        or record.get("fold") != fold
        or record.get("actual_trees") != 300
        or record.get("feature_order_sha256") != feature_order_sha256
        or record.get("model_sha256") != model_sha256
        or record.get("selection_eligible") is not False
        or record.get("production_promotion") is not False
        or record.get("submission_performed") is not False
        or record.get("stake_performed") is not False
    ):
        raise ValueError(f"control fit receipt differs for fold {fold}")


def _control_artifact_hashes(control_registration: dict) -> dict[str, str]:
    hashes = {}
    for fold in FOLDS:
        folder = CONTROL_OUTPUT / "fits" / f"weekly_fold{fold}"
        model_path = folder / "model.txt"
        fit_path = folder / "fit.json"
        model_hash = sha256_file(model_path)
        fit_record = json.loads(fit_path.read_text())
        control_fold = control_registration["folds"][fold]
        _validate_control_fit_receipt(
            fit_record,
            model_sha256=model_hash,
            registration_sha256=control_registration["registration_sha256"],
            fold=fold,
            feature_order_sha256=control_fold["feature_order_sha256"],
        )
        for name in ("fit.json", "model.txt", "predict.json", "predictions.parquet"):
            path = folder / name
            hashes[str(path.resolve())] = sha256_file(path)
    return hashes


def _source_hashes(control_registration: dict) -> dict[str, str]:
    paths = [
        density.FEATURES_JSON,
        Path(density.__file__), Path(__file__),
        ROOT / "competition/deterministic_sampling.py",
        ROOT / "competition/fold_local_residual_ic_selection.py",
        ROOT / "competition/matched_neutralized_diagnostic.py",
        ROOT / "competition/neutralized_diagnostic.py",
        ROOT / "competition/scoring.py",
        CONTROL_OUTPUT / "registration.json",
        CONTROL_OUTPUT / "summary.json",
        CONTROL_OUTPUT / "fits/weekly_fold0/fit.json",
        CONTROL_OUTPUT / "fits/weekly_fold0/model.txt",
        CONTROL_OUTPUT / "fits/weekly_fold0/predict.json",
        CONTROL_OUTPUT / "fits/weekly_fold0/predictions.parquet",
        CONTROL_OUTPUT / "fits/weekly_fold1/fit.json",
        CONTROL_OUTPUT / "fits/weekly_fold1/model.txt",
        CONTROL_OUTPUT / "fits/weekly_fold1/predict.json",
        CONTROL_OUTPUT / "fits/weekly_fold1/predictions.parquet",
    ]
    hashes = {
        str(path.resolve()): sha256_file(path)
        for path in paths
    }
    for path in (
        density.TRAIN_PATH,
        density.VALIDATION_PATH,
        density.BENCHMARK_PATH,
        density.NEUTRALIZER_SOURCE,
    ):
        resolved = str(path.resolve())
        expected = control_registration["source_sha256"].get(resolved)
        if expected is None:
            raise ValueError(f"control registration is missing input provenance: {resolved}")
        hashes[resolved] = expected
    return hashes


def _candidate_universe(max_era: int) -> pd.DataFrame:
    return density.load_key_universe(max_era=max_era)


def prepare(output: Path = OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite prepared experiment: {output}")
    control_registration = _load_control_registration()
    control_artifact_hashes = _control_artifact_hashes(control_registration)
    control = _control_predictions(control_registration)
    output.mkdir(parents=True, exist_ok=True)
    (output / "frozen").mkdir()
    (output / "fits").mkdir()
    control_path = output / "frozen/control_predictions.parquet"
    control.to_parquet(control_path, index=False, compression="zstd")
    frozen_files = {str(control_path.resolve()): sha256_file(control_path)}
    folds = []
    universe = _candidate_universe(max(definition["train_end"] for definition in FOLDS.values()))
    control_fold_keys = pd.read_parquet(CONTROL_OUTPUT / "frozen/common_sampled_keys.parquet")
    selected_large_all = select_nested_capacity_keys(universe, CANDIDATE_ROWS)
    for fold, definition in FOLDS.items():
        manifest, features = density.load_features(fold)
        fold_universe = universe.loc[universe.era.le(definition["train_end"])].reset_index(drop=True)
        selected_large = selected_large_all.loc[selected_large_all.date.isin(set(fold_universe.date))].reset_index(drop=True)
        expected_small = control_fold_keys.loc[control_fold_keys.era.le(definition["train_end"]), ["id", "date", "sampling_hash"]]
        expected_small = expected_small.reset_index(drop=True)
        selected_small = expected_small
        validate_nested_capacity_keys(selected_small, selected_large, small_rows=BASE_ROWS, large_rows=CANDIDATE_ROWS)
        selected_large = _attach_sampling_metadata(fold_universe, selected_large)
        keys_path = output / "frozen" / f"fold{fold}_training_keys.parquet"
        selected_large.to_parquet(keys_path, index=False, compression="zstd")
        frozen_files[str(keys_path.resolve())] = sha256_file(keys_path)
        panel = density.materialize_panel(output, fold, selected_large, features)
        frozen_files[panel["path"]] = panel["sha256"]
        schedules = density.build_era_schedule(1, definition["train_end"], 1)
        folds.append({
            "fold": fold,
            "train_end": definition["train_end"],
            "validation_start": definition["validation_start"],
            "validation_end": definition["validation_end"],
            "features": features,
            "feature_manifest_sha256": manifest["manifest_sha256"],
            "feature_order_sha256": ordered_ids_hash(features),
            "training_eras": schedules,
            "training_rows": len(schedules) * CANDIDATE_ROWS,
            "control_rows": len(schedules) * BASE_ROWS,
            "training_ids_sha256": ordered_ids_hash(selected_large.id.tolist()),
            "control_ids_sha256": ordered_ids_hash(selected_small.id.tolist()),
            "panel": panel,
        })
        del fold_universe, selected_small, selected_large
        gc.collect()
    registration = {
        "version": VERSION,
        "status": "PREPARED_NOT_FITTED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **FLAGS,
        "target": TARGET,
        "benchmark": BENCHMARK,
        "arms": {"control": CONTROL_ARM, "candidate": CANDIDATE_ARM},
        "rows_per_date": {CONTROL_ARM: BASE_ROWS, CANDIDATE_ARM: CANDIDATE_ROWS},
        "params": PARAMS,
        "bootstrap": BOOTSTRAP,
        "runtime": density.runtime(),
        "control_registration_sha256": control_registration["registration_sha256"],
        "control_prediction_sha256": {
            str(fold): control_artifact_hashes[
                str((CONTROL_OUTPUT / f"fits/weekly_fold{fold}/predictions.parquet").resolve())
            ]
            for fold in FOLDS
        },
        "control_artifacts_sha256": control_artifact_hashes,
        "source_sha256": _source_hashes(control_registration),
        "frozen_files_sha256": frozen_files,
        "folds": folds,
        "validation_support": control_registration["validation_support"],
        "limitations": [
            "All labels are consumed 2019-2023 development evidence.",
            "The neutralized public-benchmark value is a sampled-support proxy, not official NMMC.",
            "The 2,304-row arm is bounded by the minimum source population and does not use every available security.",
            "No result authorizes production promotion, upload, submission, staking, or Top 1% claims.",
        ],
    }
    registration["registration_sha256"] = canonical_hash(registration)
    write_json(output / "registration.json", registration, exclusive=True)
    return registration


def load_registration(output: Path, *, verify_input_sources: bool = True) -> dict:
    output = Path(output).resolve()
    registration = json.loads((output / "registration.json").read_text())
    unsigned = dict(registration)
    digest = unsigned.pop("registration_sha256", None)
    if digest != canonical_hash(unsigned) or registration.get("version") != VERSION:
        raise ValueError("registration hash or version mismatch")
    if registration.get("params") != PARAMS or registration.get("rows_per_date") != {CONTROL_ARM: BASE_ROWS, CANDIDATE_ARM: CANDIDATE_ROWS}:
        raise ValueError("registered capacity configuration changed")
    if any(registration.get(key) != value for key, value in FLAGS.items()):
        raise ValueError("production safety flags changed")
    if registration.get("runtime") != density.runtime():
        raise ValueError("runtime changed after preparation")
    large_input_paths = {
        str(path.resolve())
        for path in (
            density.TRAIN_PATH,
            density.VALIDATION_PATH,
            density.BENCHMARK_PATH,
            density.NEUTRALIZER_SOURCE,
        )
    }
    for path, expected in registration["source_sha256"].items():
        if not verify_input_sources and path in large_input_paths:
            continue
        if sha256_file(path) != expected:
            raise ValueError(f"source changed after preparation: {path}")
    for path, expected in registration["frozen_files_sha256"].items():
        if sha256_file(path) != expected:
            raise ValueError(f"frozen artifact changed after preparation: {path}")
    for path, expected in registration["control_artifacts_sha256"].items():
        if sha256_file(path) != expected:
            raise ValueError(f"control artifact changed after preparation: {path}")
    control_registration = _read_control_registration_contract()
    if control_registration["registration_sha256"] != registration["control_registration_sha256"]:
        raise ValueError("registered control model configuration changed")
    if _control_artifact_hashes(control_registration) != registration["control_artifacts_sha256"]:
        raise ValueError("registered control model artifacts changed")
    for fold in registration["folds"]:
        panel = Path(fold["panel"]["path"])
        keys = pd.read_parquet(Path(output) / "frozen" / f"fold{fold['fold']}_training_keys.parquet")
        if sha256_file(panel) != fold["panel"]["sha256"] or len(keys) != fold["training_rows"]:
            raise ValueError(f"fold {fold['fold']} frozen support changed")
        _validate_capacity_support(keys, CANDIDATE_ROWS)
        if ordered_ids_hash(keys.id.tolist()) != fold["training_ids_sha256"]:
            raise ValueError(f"fold {fold['fold']} training key order changed")
        panel_ids = pd.read_parquet(panel, columns=["id", "date", "era", "numerai_ticker", TARGET], use_threads=False)
        if len(panel_ids) != fold["training_rows"] or set(panel_ids.id) != set(keys.id):
            raise ValueError(f"fold {fold['fold']} panel support differs from frozen keys")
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


def fit(output: Path, fold: int) -> dict:
    import lightgbm as lgb

    output = Path(output).resolve()
    registration = load_registration(output, verify_input_sources=False)
    folder = output / "fits" / f"fold{fold}"
    if folder.exists():
        raise FileExistsError(f"fit already exists: {folder}")
    folder.mkdir(parents=True)
    entry = registration["folds"][fold]
    eras = entry["training_eras"]
    features = entry["features"]
    panel = pd.read_parquet(entry["panel"]["path"], columns=["id", "date", "era", "numerai_ticker", TARGET, *features], filters=[("era", "in", eras)], use_threads=False)
    if len(panel) != entry["training_rows"] or not panel.groupby("era").size().eq(CANDIDATE_ROWS).all():
        raise ValueError("candidate training support has incorrect capacity")
    matrix = _float32_matrix(panel, features)
    labels = panel[TARGET].to_numpy(dtype=np.float32, copy=True)
    started = time.monotonic()
    model = lgb.LGBMRegressor(**PARAMS).fit(pd.DataFrame(matrix, columns=features, copy=False), labels)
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
        "fold": fold,
        "registration_sha256": registration["registration_sha256"],
        "training_rows": len(panel),
        "training_eras": eras,
        "feature_count": len(features),
        "actual_trees": model.n_estimators_,
        "fit_seconds": fit_seconds,
        "model_sha256": sha256_file(model_path),
        "golden_sha256": sha256_file(folder / "golden.npz"),
        "golden_max_abs_error": float(np.max(np.abs(golden_pred - reload_pred))),
        "resources": density.resources(),
        **FLAGS,
    }
    write_json(folder / "fit.json", result, exclusive=True)
    del model, matrix, panel, labels
    gc.collect()
    return result


def fit_all(output: Path) -> None:
    for fold in FOLDS:
        fit(output, fold)


def predict(output: Path, fold: int) -> dict:
    import lightgbm as lgb

    output = Path(output).resolve()
    registration = load_registration(output, verify_input_sources=False)
    entry = registration["folds"][fold]
    folder = output / "fits" / f"fold{fold}"
    fit_record = json.loads((folder / "fit.json").read_text())
    model_path = folder / "model.txt"
    if fit_record["model_sha256"] != sha256_file(model_path):
        raise ValueError("fit model hash differs")
    prediction_path = folder / "predictions.parquet"
    if prediction_path.exists():
        raise FileExistsError("prediction already exists")
    model = lgb.Booster(model_file=str(model_path))
    writer = None
    rows = 0
    started = time.monotonic()
    try:
        for frame in density._iter_validation_batches(entry["features"], entry["validation_start"], entry["validation_end"]):
            values = np.asarray(model.predict(frame[entry["features"]], num_threads=1, validate_features=True), dtype=np.float64)
            result = frame[["id", "date", "era", "numerai_ticker", TARGET]].copy()
            result["cv_fold"] = fold
            result["prediction"] = values
            table = pa.Table.from_pandas(result, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(prediction_path, table.schema, compression="zstd")
            writer.write_table(table)
            rows += len(result)
    finally:
        if writer is not None:
            writer.close()
    expected = sum(int(count) for era, count in _validation_rows_by_era().items() if entry["validation_start"] <= int(era) <= entry["validation_end"])
    if rows != expected:
        prediction_path.unlink(missing_ok=True)
        raise ValueError("candidate prediction support is incomplete")
    result = {"status": "PREDICTED_COMPLETE_VALIDATION", "fold": fold,
              "registration_sha256": registration["registration_sha256"], "rows": rows,
              "prediction_sha256": sha256_file(prediction_path), "seconds": time.monotonic() - started, **FLAGS}
    write_json(folder / "predict.json", result, exclusive=True)
    return result


def predict_all(output: Path) -> None:
    for fold in FOLDS:
        predict(output, fold)


def _validation_rows_by_era() -> dict[int, int]:
    frame = density._benchmark_frame()
    return {int(era): int(count) for era, count in frame.groupby("era").size().items()}


def _score_arm_summaries(raw: pd.DataFrame, neutral: pd.DataFrame) -> dict:
    """Summarize both arms using explicit column access for pandas compatibility."""
    scores = {}
    for arm in (CONTROL_ARM, CANDIDATE_ARM):
        raw_arm = raw.loc[raw["arm"].eq(arm)]
        neutral_arm = neutral.loc[neutral["arm"].eq(arm)]
        scores[arm] = {
            "rows_per_date": BASE_ROWS if arm == CONTROL_ARM else CANDIDATE_ROWS,
            "corr_mean": float(raw_arm["corr"].mean()),
            "bmc_mean": float(raw_arm["bmc"].mean()),
            "neutral_bmc_proxy_mean": float(neutral_arm["neutral_bmc_proxy"].mean()),
            "bmc_last_200_eras": float(raw_arm.sort_values("era").tail(200)["bmc"].mean()),
        }
    return scores


def _candidate_predictions(output: Path, registration: dict) -> pd.DataFrame:
    parts = []
    for fold in FOLDS:
        folder = output / "fits" / f"fold{fold}"
        record = json.loads((folder / "predict.json").read_text())
        path = folder / "predictions.parquet"
        if record["prediction_sha256"] != sha256_file(path) or record["registration_sha256"] != registration["registration_sha256"]:
            raise ValueError("candidate prediction artifact hash differs")
        parts.append(pd.read_parquet(path, use_threads=False))
    return pd.concat(parts, ignore_index=True).rename(columns={"prediction": CANDIDATE_ARM})


def score(output: Path) -> dict:
    output = Path(output).resolve()
    if (output / "summary.json").exists():
        raise FileExistsError("score artifacts already exist")
    registration = load_registration(output)
    control = pd.read_parquet(output / "frozen/control_predictions.parquet", use_threads=False)
    candidate = _candidate_predictions(output, registration)
    validate_prediction_support(control, candidate)
    benchmark = density._benchmark_frame()
    support = control[["id", "date", "era", "cv_fold", TARGET]].copy()
    merged = support.copy()
    merged[CONTROL_ARM] = control.set_index("id").loc[merged.id, CONTROL_ARM].to_numpy()
    merged[CANDIDATE_ARM] = candidate.set_index("id").loc[merged.id, CANDIDATE_ARM].to_numpy()
    benchmark_indexed = benchmark.set_index("id").loc[merged.id]
    merged[BENCHMARK] = benchmark_indexed[BENCHMARK].to_numpy()
    raw_parts = []
    for arm in (CONTROL_ARM, CANDIDATE_ARM):
        scored = merged[["id", "era", TARGET, arm, "cv_fold"]].rename(columns={arm: "prediction"})
        scores = per_era_scores(scored, benchmark[["id", "era", BENCHMARK]], prediction_col="prediction")
        scores["date"] = scores.index.astype(int).map(density._date_for_era)
        scores["cv_fold"] = merged.groupby("era").cv_fold.first().reindex(scores.index).to_numpy()
        scores["arm"] = arm
        raw_parts.append(scores.reset_index())
    raw = pd.concat(raw_parts, ignore_index=True)
    neutral_parts = []
    expected_dates = set(merged.date)
    by_date = merged.set_index("id")
    seen = set()
    for date, neutralizers in density._neutralizer_groups():
        if date not in expected_dates:
            continue
        ordered = by_date.loc[by_date.date.eq(date)].sort_index()
        neutralizers = neutralizers.loc[ordered.index]
        values = score_group(ordered[[CONTROL_ARM, CANDIDATE_ARM]], ordered[TARGET], neutralizers[NEUTRALIZER_COLUMNS], ordered[BENCHMARK])
        for arm, result in values.items():
            neutral_parts.append({"date": date, "era": int(ordered.era.iloc[0]), "cv_fold": int(ordered.cv_fold.iloc[0]), "arm": arm, "rows": len(ordered), **result})
        seen.add(date)
    if seen != expected_dates:
        raise ValueError("neutralizer support is incomplete")
    neutral = pd.DataFrame(neutral_parts).sort_values(["era", "arm"]).reset_index(drop=True)
    contrast = summarize_capacity_contrast(raw, neutral)
    scores = _score_arm_summaries(raw, neutral)
    raw.to_csv(output / "raw_per_era.csv", index=False)
    neutral.to_csv(output / "neutralized_per_era.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for arm in (CONTROL_ARM, CANDIDATE_ARM):
        raw_arm = raw.loc[raw.arm.eq(arm)].sort_values("era")
        neutral_arm = neutral.loc[neutral.arm.eq(arm)].sort_values("era")
        axes[0].plot(raw_arm.era, raw_arm.bmc.cumsum(), label=arm)
        axes[1].plot(neutral_arm.era, neutral_arm.neutral_bmc_proxy.cumsum(), label=arm)
    axes[0].set_title("Cumulative public-benchmark BMC proxy")
    axes[1].set_title("Cumulative neutralized public-benchmark contribution proxy")
    axes[1].set_xlabel("Era")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "weekly_capacity_ablation.png", dpi=160)
    plt.close(figure)
    summary = {
        "status": "COMPLETED_CONSUMED_DEVELOPMENT_DIAGNOSTIC",
        **FLAGS,
        "registration_sha256": registration["registration_sha256"],
        "scores": scores,
        "primary_contrast": contrast["primary_delta"],
        "metric_contrasts": contrast["metrics"],
        "primary_decision": contrast["primary_decision"],
        "raw_per_era_sha256": sha256_file(output / "raw_per_era.csv"),
        "neutralized_per_era_sha256": sha256_file(output / "neutralized_per_era.csv"),
        "plot_sha256": sha256_file(output / "weekly_capacity_ablation.png"),
        "limitations": registration["limitations"],
    }
    write_json(output / "summary.json", summary, exclusive=True)
    (output / "experiment.md").write_text(_render_report(summary), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "fit-all", "predict", "predict-all", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--fold", type=int, choices=tuple(FOLDS))
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    elif args.command == "fit":
        if args.fold is None:
            parser.error("fit requires --fold")
        fit(output, args.fold)
    elif args.command == "fit-all":
        fit_all(output)
    elif args.command == "predict":
        if args.fold is None:
            parser.error("predict requires --fold")
        predict(output, args.fold)
    elif args.command == "predict-all":
        predict_all(output)
    else:
        score(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
