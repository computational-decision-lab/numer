#!/usr/bin/env python3
"""Run the isolated feature-universe x training-sample diagnostic.

The diagnostic compares the same v6 development support under four cells:

    medium x 150,000 rows/fold
    medium x all available rows/fold
    all    x 150,000 rows/fold
    all    x all available rows/fold

It reuses ``run_training`` and the model adapter from ``tree_research`` but
keeps all configs, data snapshots, predictions and reports under a new local
research directory.  The current hosted model and production paths are never
modified.  Scores are development BMC diagnostics, not official NMMC.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "example-scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO / "numerai") not in sys.path:
    sys.path.insert(0, str(REPO / "numerai"))
CPU_DATA = REPO / "numerai/v6.0/jupiter_cpu"
RAW_DATA = ROOT / "storage/datasets/v6.0"
FEATURES_JSON = REPO / "numerai/v6.0/features.json"
SCALE_DATA = CPU_DATA / "scale.parquet"
BENCHMARK = CPU_DATA / "development_benchmark.parquet"
EXPERIMENT = Path(
    os.environ.get(
        "NUMERAI_2X2_EXPERIMENT_DIR",
        str(ROOT / "local_research/diagnostic_feature_sample_2x2_20261109"),
    )
).expanduser().resolve()
ALL_DATA = EXPERIMENT / "datasets/all_support.parquet"
TARGET = "target_jupiter_60"
FEATURE_SET_NAMES = {"medium": "diagnostic_medium", "all": "diagnostic_all"}
FOLDS = [
    {"validation_start": 836, "validation_end": 939},
    {"validation_start": 940, "validation_end": 1096},
]
BASE_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.04,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 500,
    "colsample_bytree": 0.5,
    "subsample": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_state": 20261104,
    "n_jobs": 1,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_feature_sets() -> dict[str, list[str]]:
    payload = json.loads(FEATURES_JSON.read_text(encoding="utf-8"))
    feature_sets = payload.get("feature_sets", {})
    result: dict[str, list[str]] = {}
    for name in ("medium", "all"):
        values = [str(value) for value in feature_sets.get(name, [])]
        if not values or len(values) != len(set(values)):
            raise ValueError(f"features.json has no unique {name} feature set")
        if "feature_country" not in values:
            raise ValueError(f"{name} feature set is missing feature_country")
        result[name] = values
    if not set(result["medium"]).issubset(result["all"]):
        raise ValueError("medium feature set is not a subset of all")
    return result


def _support_frame() -> Any:
    import pandas as pd

    if not SCALE_DATA.is_file():
        raise FileNotFoundError(SCALE_DATA)
    support = pd.read_parquet(SCALE_DATA, columns=["id", "date", "era"])
    required = {"id", "date", "era"}
    if not required.issubset(support.columns) or support.empty:
        raise ValueError("scale support is empty or missing id/date/era")
    if support["id"].duplicated().any():
        raise ValueError("scale support has duplicate ids")
    support["id"] = support["id"].astype("string")
    support["date"] = support["date"].astype("string")
    return support


def _raw_source_paths() -> list[Path]:
    paths = [RAW_DATA / "train.parquet", RAW_DATA / "validation.parquet"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing raw v6 source(s): " + ", ".join(missing))
    return paths


def build_all_support_dataset(*, force: bool = False) -> dict[str, Any]:
    """Materialize all official features on exactly the medium scale support.

    The source files are read row-group by row-group.  Only rows whose
    ``date:ticker`` key occurs in ``jupiter_cpu/scale.parquet`` are retained.
    This keeps the comparison support fixed while avoiding a full raw-panel
    pandas load.  The output row order is source order; the runner patches the
    local CV sampler to use an ID hash, so the 150k cells receive identical
    target-independent rows despite that ordering difference.
    """
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    features = _load_feature_sets()["all"]
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    dataset_manifest = ALL_DATA.with_suffix(ALL_DATA.suffix + ".manifest.json")
    if ALL_DATA.exists() and dataset_manifest.exists() and not force:
        payload = json.loads(dataset_manifest.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise ValueError(f"existing all dataset is incomplete: {ALL_DATA}")
        if payload.get("support_sha256") != sha256_file(SCALE_DATA):
            raise ValueError("existing all dataset was built from a different scale support")
        if payload.get("feature_count") != len(features):
            raise ValueError("existing all dataset feature count differs from features.json")
        return payload
    if ALL_DATA.exists() or dataset_manifest.exists():
        raise FileExistsError(
            f"refusing to overwrite partial or stale all dataset: {ALL_DATA}; use --force only after review"
        )

    support = _support_frame()
    support_ids = set(support["id"].astype(str))
    support_eras = dict(zip(support["id"].astype(str), support["era"].astype("int64"), strict=True))
    expected_rows = len(support)
    source_paths = _raw_source_paths()
    raw_columns = ["date", "numerai_ticker", TARGET, *features]
    output_columns = ["id", "date", "era", TARGET, *features]
    partial = ALL_DATA.with_suffix(ALL_DATA.suffix + ".partial")
    ALL_DATA.parent.mkdir(parents=True, exist_ok=True)
    if partial.exists():
        raise FileExistsError(f"refusing to reuse partial dataset: {partial}")

    writer: pq.ParquetWriter | None = None
    seen: set[str] = set()
    rows_written = 0
    started = time.perf_counter()
    try:
        for source_path in source_paths:
            parquet = pq.ParquetFile(source_path)
            missing_columns = sorted(set(raw_columns).difference(parquet.schema.names))
            if missing_columns:
                raise ValueError(f"{source_path} missing raw columns: {missing_columns[:10]}")
            for row_group in range(parquet.num_row_groups):
                keys = parquet.read_row_group(
                    row_group, columns=["date", "numerai_ticker", TARGET]
                ).to_pandas()
                ids = keys["date"].astype(str) + ":" + keys["numerai_ticker"].astype(str)
                positions = np.flatnonzero(ids.isin(support_ids).to_numpy())
                if not len(positions):
                    del keys, ids
                    continue
                selected_ids = ids.iloc[positions].tolist()
                duplicates = set(selected_ids).intersection(seen)
                if duplicates:
                    raise ValueError(f"raw sources contain duplicate support ids: {next(iter(duplicates))}")
                seen.update(selected_ids)
                table = parquet.read_row_group(row_group, columns=raw_columns)
                table = table.take(pa.array(positions, type=pa.int64()))
                frame = table.to_pandas()
                frame["id"] = selected_ids
                frame["era"] = np.asarray([support_eras[value] for value in selected_ids], dtype="int64")
                frame["date"] = frame["date"].astype(str)
                frame = frame[["id", "date", "era", TARGET, *features]]
                output = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(partial, output.schema, compression="zstd")
                elif not output.schema.equals(writer.schema, check_metadata=False):
                    raise ValueError("all dataset schema changed between source row groups")
                writer.write_table(output)
                rows_written += len(frame)
                print(
                    json.dumps(
                        {
                            "event": "all_support_row_group",
                            "source": source_path.name,
                            "row_group": row_group,
                            "rows_written": rows_written,
                        }
                    ),
                    flush=True,
                )
                del keys, ids, table, frame, output
                gc.collect()
    finally:
        if writer is not None:
            writer.close()
    if rows_written != expected_rows or len(seen) != expected_rows:
        partial.unlink(missing_ok=True)
        missing = sorted(support_ids.difference(seen))[:5]
        raise ValueError(
            f"all support coverage mismatch: wrote {rows_written}/{expected_rows}; missing examples={missing}"
        )
    partial.replace(ALL_DATA)
    payload = {
        "version": "diagnostic-all-on-medium-support-v1",
        "status": "complete",
        "created_utc": _utc_now(),
        "target": TARGET,
        "feature_count": len(features),
        "features_sha256": hashlib.sha256(
            json.dumps(features, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "support_path": str(SCALE_DATA),
        "support_sha256": sha256_file(SCALE_DATA),
        "source_paths": [str(path) for path in source_paths],
        "source_sha256": {str(path): sha256_file(path) for path in source_paths},
        "output_path": str(ALL_DATA),
        "output_sha256": sha256_file(ALL_DATA),
        "rows": rows_written,
        "first_era": int(support["era"].min()),
        "last_era": int(support["era"].max()),
        "row_order": "raw source order; training sampler uses stable id hash",
        "elapsed_seconds": time.perf_counter() - started,
        "period_status": "consumed_development_diagnostic",
        "selection_eligible": False,
    }
    dataset_manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _stable_subset_data(data: Any, max_samples: int, seed: int) -> Any:
    """Select rows by ID hash so medium/all cells share training rows."""
    import numpy as np
    import pandas as pd

    from agents.code.modeling.utils.model_data import ModelDataBatch

    total = len(data.X)
    if total <= max_samples:
        return data
    if data.id is None:
        rng = np.random.default_rng(seed)
        indices = rng.choice(total, size=max_samples, replace=False)
    else:
        ids = pd.Series(data.id, dtype="string")
        hashes = pd.util.hash_pandas_object(ids, index=False).to_numpy(dtype=np.uint64)
        # XOR makes the seed explicit while keeping selection independent of y.
        order = np.argsort(hashes ^ np.uint64(seed), kind="mergesort")
        indices = order[:max_samples]
    return ModelDataBatch(
        X=data.X.iloc[indices],
        y=data.y.iloc[indices],
        era=data.era.iloc[indices],
        id=data.id.iloc[indices] if data.id is not None else None,
    )


def _build_memory_lean_data_loader(
    *, full: Any, x_cols: list[str], era_col: str, target_col: str, id_col: str | None
):
    """Select feature columns before row filtering to avoid a full-width copy."""
    from agents.code.modeling.utils.model_data import ModelDataBatch

    class MemoryLeanLoader:
        def load(self, eras: Iterable[Any]) -> ModelDataBatch:
            mask = full[era_col].isin(eras)
            return ModelDataBatch(
                X=full.loc[mask, x_cols],
                y=full.loc[mask, target_col],
                era=full.loc[mask, era_col],
                id=full.loc[mask, id_col] if id_col else None,
            )

    return MemoryLeanLoader()


def _config(
    name: str,
    *,
    feature_set: str,
    data_path: Path,
    max_train_samples: int | None,
    excluded_features: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "data": {
            "data_version": "v6.0",
            "feature_set": feature_set,
            "target_col": TARGET,
            "era_col": "era",
            "id_col": "id",
            "full_data_path": str(data_path),
            "benchmark_data_path": str(BENCHMARK),
            "benchmark_model": "lgbm_jupiter_60",
            "embargo_eras": 13,
        },
        "preprocessing": {"nan_missing_all_twos": False, "missing_value": 2.0},
        "model": {
            "type": "LGBMRegressor",
            "params": dict(BASE_PARAMS),
            "x_groups": ["features"],
            "excluded_features": list(excluded_features or []),
        },
        "training": {
            "max_train_samples": max_train_samples,
            "sample_seed": 20261104,
            "cv": {
                "enabled": True,
                "embargo": 13,
                "min_train_size": 100,
                "folds": FOLDS,
            },
        },
        "output": {
            "results_name": name,
            "baselines_dir": str(REPO / "numerai/agents/baselines"),
        },
        "research_contract": {
            "diagnostic": "feature_set x training_sample_size",
            "cell": name,
            "same_support_source": str(SCALE_DATA),
            "sample_selection": "stable pandas id hash (process-local CV adapter)",
            "period_status": "consumed_development_diagnostic",
            "selection_eligible": False,
            "production_mutation": False,
        },
    }


def _paths() -> Iterable[tuple[str, str, Path, int | None]]:
    return (
        ("medium_150k", FEATURE_SET_NAMES["medium"], SCALE_DATA, 150000),
        ("medium_full", FEATURE_SET_NAMES["medium"], SCALE_DATA, None),
        ("all_150k", FEATURE_SET_NAMES["all"], ALL_DATA, 150000),
        ("all_full", FEATURE_SET_NAMES["all"], ALL_DATA, None),
    )


def _prepare_dirs() -> None:
    for name in ("configs", "results", "predictions", "logs"):
        (EXPERIMENT / name).mkdir(parents=True, exist_ok=True)


def validate_contract(*, require_all: bool = False) -> dict[str, Any]:
    import pyarrow.parquet as pq

    feature_sets = _load_feature_sets()
    support = _support_frame()
    benchmark = pq.ParquetFile(BENCHMARK)
    if not {"id", "era", "lgbm_jupiter_60"}.issubset(benchmark.schema.names):
        raise ValueError("development benchmark is missing required columns")
    if require_all and not ALL_DATA.is_file():
        raise FileNotFoundError(f"all support dataset is missing: {ALL_DATA}; run prepare-all")
    payload = {
        "version": "diagnostic-feature-sample-2x2-v1",
        "checked_utc": _utc_now(),
        "feature_sets": {name: {"count": len(values), "numeric_count": len([v for v in values if v != "feature_country"])} for name, values in feature_sets.items()},
        "support": {
            "path": str(SCALE_DATA),
            "sha256": sha256_file(SCALE_DATA),
            "rows": len(support),
            "eras": int(support["era"].nunique()),
            "first_era": int(support["era"].min()),
            "last_era": int(support["era"].max()),
        },
        "benchmark": {"path": str(BENCHMARK), "sha256": sha256_file(BENCHMARK), "columns": benchmark.schema.names},
        "all_dataset": {"path": str(ALL_DATA), "exists": ALL_DATA.is_file()},
        "period_status": "consumed_development_diagnostic",
        "selection_eligible": False,
    }
    _prepare_dirs()
    (EXPERIMENT / "CONTRACT.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _run_cell(name: str, feature_set: str, data_path: Path, max_train_samples: int | None) -> dict[str, Any]:
    import json as json_module

    from competition import tree_research
    from agents.code.modeling.utils import numerai_cv
    from agents.code.modeling.utils import pipeline as pipeline_module

    config_path = EXPERIMENT / "configs" / f"{name}.json"
    result_path = EXPERIMENT / "results" / f"{name}.json"
    prediction_path = EXPERIMENT / "predictions" / f"{name}.parquet"
    feature_sets = _load_feature_sets()
    mapping = {
        FEATURE_SET_NAMES["medium"]: feature_sets["medium"],
        FEATURE_SET_NAMES["all"]: feature_sets["all"],
    }
    if feature_set not in mapping:
        raise ValueError(f"unknown configured feature set: {feature_set}")
    selected_features = mapping[feature_set]
    config = _config(
        name,
        feature_set=feature_set,
        data_path=data_path,
        max_train_samples=max_train_samples,
        excluded_features=["feature_country"] if "feature_country" in selected_features else [],
    )
    if result_path.exists():
        if not config_path.is_file() or json_module.loads(config_path.read_text()) != config:
            raise ValueError(f"cached result {name} has a different config")
        return json_module.loads(result_path.read_text())
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    original_load_features = pipeline_module.load_features
    original_build_loader = pipeline_module.build_model_data_loader
    original_subset = numerai_cv._subset_data
    pipeline_module.load_features = lambda _napi, _version, selected: mapping[selected]
    pipeline_module.build_model_data_loader = _build_memory_lean_data_loader
    numerai_cv._subset_data = _stable_subset_data
    tree_research.install_local_models()
    started = time.perf_counter()
    _log("training_started", name=name, feature_set=feature_set, max_train_samples=max_train_samples)
    try:
        predictions, generated_result = pipeline_module.run_training(
            config_path, output_dir_override=EXPERIMENT
        )
    finally:
        pipeline_module.load_features = original_load_features
        pipeline_module.build_model_data_loader = original_build_loader
        numerai_cv._subset_data = original_subset
    # run_training writes to the expected paths; guard against a future output
    # resolver change so the cell remains self-contained.
    if Path(predictions).resolve() != prediction_path.resolve():
        Path(predictions).replace(prediction_path)
    if Path(generated_result).resolve() != result_path.resolve():
        Path(generated_result).replace(result_path)
    result = json_module.loads(result_path.read_text())
    _log(
        "training_finished",
        name=name,
        elapsed_seconds=time.perf_counter() - started,
        metrics=result.get("metrics"),
        predictions=str(prediction_path),
    )
    return result


def _log(event: str, **values: Any) -> None:
    _prepare_dirs()
    payload = {"event": event, "time_utc": _utc_now(), **values}
    with (EXPERIMENT / "logs/progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def run_cells(selected: set[str]) -> list[dict[str, Any]]:
    validate_contract(require_all=bool(selected.intersection({"all_150k", "all_full"})))
    if selected.intersection({"all_150k", "all_full"}) and not ALL_DATA.is_file():
        build_all_support_dataset()
    outputs = []
    for name, feature_set, path, limit in _paths():
        if name in selected:
            outputs.append(_run_cell(name, feature_set, path, limit))
    return outputs


def summarize() -> dict[str, Any]:
    import pandas as pd

    from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores

    rows: list[dict[str, Any]] = []
    baseline_keys = None
    benchmark = pd.read_parquet(BENCHMARK)
    for name, feature_set, path, limit in _paths():
        result_path = EXPERIMENT / "results" / f"{name}.json"
        prediction_path = EXPERIMENT / "predictions" / f"{name}.parquet"
        config_path = EXPERIMENT / "configs" / f"{name}.json"
        if not result_path.is_file() or not prediction_path.is_file() or not config_path.is_file():
            continue
        prediction = pd.read_parquet(prediction_path)
        keys = prediction[["id", "era"]].astype({"id": "string", "era": "string"}).sort_values(["era", "id"]).reset_index(drop=True)
        if baseline_keys is None:
            baseline_keys = keys
        elif not keys.equals(baseline_keys):
            raise ValueError(f"{name} OOF support differs from the first completed cell")
        metrics = evaluate_predictions(prediction, benchmark)
        rows.append(
            {
                "cell": name,
                "feature_set": feature_set,
                "feature_count": len(_load_feature_sets()["medium" if feature_set == FEATURE_SET_NAMES["medium"] else "all"]),
                "numeric_feature_count": len([v for v in _load_feature_sets()["medium" if feature_set == FEATURE_SET_NAMES["medium"] else "all"] if v != "feature_country"]),
                "max_train_samples": limit,
                "oof_rows": metrics["coverage"]["prediction_rows"],
                "oof_eras": metrics["coverage"]["n_eras"],
                "corr_mean": metrics["corr"]["mean"],
                "bmc_mean": metrics["bmc"]["mean"],
                "bmc_last_200_mean": metrics["bmc_last_200_eras"]["mean"],
                "bmc_sharpe": metrics["bmc"]["sharpe"],
                "corr_max_drawdown": metrics["corr"]["max_drawdown"],
                "bmc_max_drawdown": metrics["bmc"]["max_drawdown"],
                "prediction_path": str(prediction_path),
                "prediction_sha256": sha256_file(prediction_path),
                "result_path": str(result_path),
            }
        )
    if not rows:
        raise FileNotFoundError("no completed diagnostic cells")
    frame = pd.DataFrame(rows)
    frame.to_csv(EXPERIMENT / "diagnostic_summary.csv", index=False)
    completed_cells = {row["cell"] for row in rows}
    missing_cells = sorted({name for name, *_ in _paths()}.difference(completed_cells))
    per_cell_scores = {
        row["cell"]: per_era_scores(
            pd.read_parquet(EXPERIMENT / "predictions" / f"{row['cell']}.parquet"),
            benchmark,
        )
        for row in rows
    }
    baseline_scores = per_cell_scores["medium_150k"]
    bootstrap_rows = []
    for cell, scores in per_cell_scores.items():
        if cell == "medium_150k":
            continue
        bootstrap_rows.append(
            {
                "cell": cell,
                "bmc_delta_vs_medium_150k": moving_block_bootstrap_delta(
                    scores["bmc"], baseline_scores["bmc"], block_length=min(13, len(scores))
                ),
                "corr_delta_vs_medium_150k": moving_block_bootstrap_delta(
                    scores["corr"], baseline_scores["corr"], block_length=min(13, len(scores)), seed=20261110
                ),
            }
        )
    payload = {
        "version": "diagnostic-feature-sample-2x2-v1",
        "created_utc": _utc_now(),
        "target": TARGET,
        "benchmark": str(BENCHMARK),
        "support": str(SCALE_DATA),
        "rows": rows,
        "paired_block_bootstrap_vs_medium_150k": bootstrap_rows,
        "interpretation": {
            "primary_metric": "development BMC proxy",
            "official_nmmc_available": False,
            "fresh_independent_test": False,
            "production_promotion": False,
            "matrix_complete": not missing_cells,
            "missing_cells": missing_cells,
        },
    }
    (EXPERIMENT / "diagnostic_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Feature universe x training sample diagnostic",
        "",
        f"Created UTC: `{payload['created_utc']}`",
        "",
        "All rows use the same medium scale `(id, era)` support and the same two chronological folds. The 150k cells use a process-local ID-hash sampler so medium and all receive identical training IDs; full cells use every available training row. This is a consumed 2019-2023 development diagnostic.",
        "",
        "BMC is contribution to the supplied LightGBM benchmark. It is not official NMMC, and none of these cells is production-approved.",
        "",
        f"Matrix complete: `{not missing_cells}`. Missing cells: `{', '.join(missing_cells) if missing_cells else 'none'}`.",
        "",
        "| Cell | Features | Max train rows | OOF rows | CORR | BMC | Last 200 BMC | BMC Sharpe |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        limit = "full" if row["max_train_samples"] is None else f"{row['max_train_samples']:,}"
        lines.append(
            f"| `{row['cell']}` | {row['numeric_feature_count']:,} numeric | {limit} | {row['oof_rows']:,} | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | {row['bmc_sharpe'] if row['bmc_sharpe'] is not None else 'NA'} |"
        )
    lines += [
        "",
        "## Paired block bootstrap versus medium_150k",
        "",
        "The intervals below are paired by era on the same sampled support. They describe consumed development history and are not independent-test confidence intervals.",
        "",
        "| Cell | BMC delta mean | BMC interval | CORR delta mean | CORR interval |",
        "|---|---:|---|---:|---|",
    ]
    for bootstrap in bootstrap_rows:
        bmc = bootstrap["bmc_delta_vs_medium_150k"]
        corr = bootstrap["corr_delta_vs_medium_150k"]
        lines.append(
            f"| `{bootstrap['cell']}` | {bmc['mean_delta']:+.6f} | [{bmc['interval'][0]:+.6f}, {bmc['interval'][1]:+.6f}] | {corr['mean_delta']:+.6f} | [{corr['interval'][0]:+.6f}, {corr['interval'][1]:+.6f}] |"
        )
    lines += [
        "",
        "## Decision use",
        "",
        "Interpret the four cells jointly: a stable all-versus-medium effect indicates feature-universe value; a stable full-versus-150k effect indicates training-sample value. Any selection requires chronological confirmation and prospective shadow evaluation. These development results must not be reported as fresh holdout or NMMC evidence.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "./example-scripts/.venv/bin/python competition/diagnostic_feature_sample_runner.py validate",
        "./example-scripts/.venv/bin/python competition/diagnostic_feature_sample_runner.py prepare-all",
        "./example-scripts/.venv/bin/python competition/diagnostic_feature_sample_runner.py run",
        "./example-scripts/.venv/bin/python competition/diagnostic_feature_sample_runner.py summarize",
        "```",
    ]
    (EXPERIMENT / "DIAGNOSTIC_FEATURE_SAMPLE_2X2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def _parse_cells(value: str) -> set[str]:
    valid = {name for name, *_ in _paths()}
    selected = {part.strip() for part in value.split(",") if part.strip()}
    unknown = selected.difference(valid)
    if unknown:
        raise ValueError(f"unknown cell(s): {sorted(unknown)}; valid={sorted(valid)}")
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "prepare-all", "run", "summarize"])
    parser.add_argument("--cells", default=",".join(name for name, *_ in _paths()), help="comma-separated cells for run")
    parser.add_argument("--force", action="store_true", help="allow a new all-support materialization only when no output exists")
    args = parser.parse_args(argv)
    if args.command == "validate":
        print(json.dumps(validate_contract(), indent=2))
    elif args.command == "prepare-all":
        validate_contract()
        print(json.dumps(build_all_support_dataset(force=args.force), indent=2))
    elif args.command == "run":
        selected = _parse_cells(args.cells)
        run_cells(selected)
        summarize()
    else:
        summarize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
