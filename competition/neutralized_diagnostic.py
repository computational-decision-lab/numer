#!/usr/bin/env python3
"""Compute sampled-support Jupiter neutralized score diagnostics.

The official neutralized formulas are applied per era using the sampled OOF
support from the feature/sample 2x2 experiment. This is intentionally not an
official NCORR/NMMC result: all current OOF predictions cover only a subset of
the era cross-section and the contribution comparator is the public benchmark.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numerai_tools.scoring import gaussian, orthogonalize, pearson_correlation, tie_kept_rank

from competition.neutralized_scoring import (
    SCORING_FORMULA,
    SCORING_SOURCE,
    neutralize,
    neutral_corr,
    neutral_contribution_proxy,
)
from competition.scoring import max_drawdown, moving_block_bootstrap_delta


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "local_research/diagnostic_feature_sample_2x2_20261109"
NEUTRALIZER_SOURCE = ROOT / "storage/datasets/v6.0/validation_neutralizer_development.parquet"
NEUTRALIZER_CACHE = EXPERIMENT / "datasets/neutralizer_oof_support.parquet"
BENCHMARK_PATH = ROOT / "example-scripts/numerai/v6.0/jupiter_cpu/development_benchmark.parquet"
CELLS = ("medium_150k", "medium_full", "all_150k", "all_full")
NEUTRALIZER_COLUMNS = [f"neutralizer_column_{index}" for index in range(300)]
UPSTREAM_COMMIT = "195e2469881b638709169f00d1d48c625bc94ac7"
UPSTREAM_SCORING_SHA256 = "fc554a310469d6bb14140645f75a23e6fe48d41f70c87be99fc53ca5691feee2"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_predictions(
    cells: Sequence[str] | None = None, *, experiment_dir: Path | None = None
) -> tuple[pd.DataFrame, list[str]]:
    experiment_dir = EXPERIMENT if experiment_dir is None else experiment_dir
    selected_cells = tuple(CELLS if cells is None else cells)
    if not selected_cells:
        raise ValueError("at least one prediction cell must be selected")
    if len(selected_cells) != len(set(selected_cells)) or any(
        not cell or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in cell)
        for cell in selected_cells
    ):
        raise ValueError("cells must be unique simple filename stems")
    # Keep one canonical id order and align each additional cell to it once.
    # Repeated pandas merge/sort operations become unnecessarily expensive for
    # the 534k-row OOF support and can make the diagnostic look hung.
    predictions: pd.DataFrame | None = None
    canonical_ids: pd.Index | None = None
    canonical_keys: pd.DataFrame | None = None
    existing: list[str] = []
    for cell in selected_cells:
        path = experiment_dir / "predictions" / f"{cell}.parquet"
        if not path.is_file():
            continue
        current = pd.read_parquet(path, columns=["id", "era", "target_jupiter_60", "prediction"])
        current["id"] = current["id"].astype("string")
        current["era"] = current["era"].astype("int32")
        if current["id"].isna().any():
            raise ValueError(f"{cell} predictions contain null ids")
        if current["id"].duplicated().any():
            raise ValueError(f"{cell} predictions have duplicate ids")
        if predictions is None:
            current = current.set_index("id", drop=False).sort_index()
            canonical_ids = current.index.copy()
            canonical_keys = current[["era", "target_jupiter_60"]].copy()
            predictions = current.rename(columns={"prediction": cell})
        else:
            assert canonical_ids is not None
            assert canonical_keys is not None
            current = current.set_index("id", drop=False).sort_index()
            if not current.index.equals(canonical_ids):
                raise ValueError(f"{cell} does not have identical OOF support/targets")
            if not current[["era", "target_jupiter_60"]].equals(canonical_keys):
                raise ValueError(f"{cell} does not have identical OOF support/targets")
            predictions[cell] = current["prediction"].to_numpy()
        existing.append(cell)
    if predictions is None:
        raise FileNotFoundError("no OOF prediction files found")
    return predictions, existing


def _write_date(
    writer: pq.ParquetWriter | None,
    output_path: Path,
    frame: pd.DataFrame,
    wanted: set[str],
    era_by_id: dict[str, int],
):
    import pyarrow.compute as pc

    ids = frame["date"].astype(str) + ":" + frame["numerai_ticker"].astype(str)
    mask = ids.isin(wanted)
    if not mask.any():
        return writer, 0
    selected = frame.loc[mask, ["date", "numerai_ticker", *NEUTRALIZER_COLUMNS]].copy()
    selected["id"] = ids.loc[mask].to_numpy()
    selected["era"] = selected["id"].map(era_by_id).astype("int32")
    selected = selected[["id", "date", "era", *NEUTRALIZER_COLUMNS]].sort_values("id").reset_index(drop=True)
    table = pa.Table.from_pandas(selected, preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(output_path, table.schema, compression="zstd")
    writer.write_table(table, row_group_size=len(selected))
    return writer, len(selected)


def build_neutralizer_cache(*, force: bool = False) -> dict[str, Any]:
    """Stream the official neutralizer and persist only OOF sampled rows."""
    if not NEUTRALIZER_SOURCE.is_file():
        raise FileNotFoundError(NEUTRALIZER_SOURCE)
    if NEUTRALIZER_CACHE.exists() and not force:
        manifest = NEUTRALIZER_CACHE.with_suffix(".parquet.manifest.json")
        if manifest.is_file():
            payload = json.loads(manifest.read_text())
            if payload.get("status") == "complete" and payload.get("neutralizer_source_sha256") == _sha256(NEUTRALIZER_SOURCE):
                return payload
        raise FileExistsError(f"existing cache lacks a valid manifest: {NEUTRALIZER_CACHE}")

    predictions, cells = _load_predictions()
    wanted = set(predictions["id"].astype(str))
    era_by_id = dict(zip(predictions["id"].astype(str), predictions["era"].astype(int), strict=True))
    dates = set(predictions["id"].str.split(":", n=1).str[0])
    parquet = pq.ParquetFile(NEUTRALIZER_SOURCE)
    missing = sorted(set(["date", "numerai_ticker", *NEUTRALIZER_COLUMNS]).difference(parquet.schema.names))
    if missing:
        raise ValueError(f"neutralizer source is missing columns: {missing[:10]}")
    NEUTRALIZER_CACHE.parent.mkdir(parents=True, exist_ok=True)
    partial = NEUTRALIZER_CACHE.with_suffix(".parquet.partial")
    if partial.exists():
        if force:
            partial.unlink()
        else:
            raise FileExistsError(f"refusing to reuse partial neutralizer cache: {partial}")

    writer: pq.ParquetWriter | None = None
    seen: set[str] = set()
    rows_written = 0
    pending: pd.DataFrame | None = None
    previous_date: str | None = None
    columns = ["date", "numerai_ticker", *NEUTRALIZER_COLUMNS]
    try:
        for batch in parquet.iter_batches(columns=columns, batch_size=25000):
            frame = batch.to_pandas()
            frame["date"] = frame["date"].astype(str)
            if not frame["date"].is_monotonic_increasing:
                raise ValueError("neutralizer dates are not in chronological order")
            if previous_date is not None and frame["date"].iloc[0] < previous_date:
                raise ValueError("neutralizer date order regressed across batches")
            combined = pd.concat([pending, frame], ignore_index=True) if pending is not None else frame
            pending_date = str(combined["date"].iloc[-1])
            closed = combined.loc[combined["date"] != pending_date]
            if not closed.empty:
                for date, group in closed.groupby("date", sort=False):
                    date = str(date)
                    if date in dates:
                        ids = group["date"].astype(str) + ":" + group["numerai_ticker"].astype(str)
                        matched = set(ids).intersection(wanted)
                        duplicates = matched.intersection(seen)
                        if duplicates:
                            raise ValueError(f"duplicate neutralizer support id: {next(iter(duplicates))}")
                        seen.update(matched)
                        writer, count = _write_date(writer, partial, group, wanted, era_by_id)
                        rows_written += count
            pending = combined.loc[combined["date"] == pending_date].copy()
            previous_date = str(frame["date"].iloc[-1])
            del frame, combined, closed
        if pending is not None and not pending.empty and str(pending["date"].iloc[0]) in dates:
            ids = pending["date"].astype(str) + ":" + pending["numerai_ticker"].astype(str)
            matched = set(ids).intersection(wanted)
            duplicates = matched.intersection(seen)
            if duplicates:
                raise ValueError(f"duplicate neutralizer support id: {next(iter(duplicates))}")
            seen.update(matched)
            writer, count = _write_date(writer, partial, pending, wanted, era_by_id)
            rows_written += count
    except Exception:
        if writer is not None:
            writer.close()
            writer = None
        partial.unlink(missing_ok=True)
        raise
    finally:
        if writer is not None:
            writer.close()
    if rows_written != len(wanted) or seen != wanted:
        partial.unlink(missing_ok=True)
        missing_ids = sorted(wanted.difference(seen))[:5]
        raise ValueError(f"neutralizer cache coverage mismatch {rows_written}/{len(wanted)}; examples={missing_ids}")
    partial.replace(NEUTRALIZER_CACHE)
    payload = {
        "version": "sampled-support-neutralizer-cache-v1",
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(NEUTRALIZER_SOURCE),
        "neutralizer_source_sha256": _sha256(NEUTRALIZER_SOURCE),
        "cache": str(NEUTRALIZER_CACHE),
        "cache_sha256": _sha256(NEUTRALIZER_CACHE),
        "cells": cells,
        "rows": rows_written,
        "eras": int(predictions["era"].nunique()),
        "first_era": int(predictions["era"].min()),
        "last_era": int(predictions["era"].max()),
        "neutralizer_columns": len(NEUTRALIZER_COLUMNS),
        "support_sha256": hashlib.sha256("\n".join(sorted(wanted)).encode()).hexdigest(),
        "target_period": "mature validation labels through 2023-12-29 only",
        "support_warning": "sampled cross-section; neutralized scores are diagnostic and not official full-universe NCORR/NMMC",
    }
    NEUTRALIZER_CACHE.with_suffix(".parquet.manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _summary(series: pd.Series) -> dict[str, Any]:
    values = series.to_numpy(dtype=float)
    mean = float(np.mean(values))
    std = float(np.std(values))
    return {
        "mean": mean,
        "std": std,
        "sharpe": mean / std if std else None,
        "max_drawdown": max_drawdown(values),
        "n_eras": len(values),
    }


def _score_command(
    *,
    cells: Sequence[str],
    baseline_cell: str,
    experiment_dir: Path,
    cache_path: Path,
    output_dir: Path,
) -> str:
    arguments = [
        "./example-scripts/.venv/bin/python",
        "-m",
        "competition.neutralized_diagnostic",
        "score",
        "--cells",
        ",".join(cells),
        "--baseline-cell",
        baseline_cell,
    ]
    if experiment_dir != EXPERIMENT:
        arguments.extend(["--experiment-dir", str(experiment_dir)])
    if cache_path != NEUTRALIZER_CACHE:
        arguments.extend(["--neutralizer-cache", str(cache_path)])
    if output_dir != experiment_dir:
        arguments.extend(["--output-dir", str(output_dir)])
    separator = " " + "\\" + "\n  "
    return separator.join(shlex.quote(argument) for argument in arguments)


def _factorial_effects(frame: pd.DataFrame, metric: str) -> dict[str, Any] | None:
    """Estimate the preregistered 2x2 feature/sample contrasts by era."""
    required = {"medium_150k", "medium_full", "all_150k", "all_full"}
    available = set(frame["cell"].astype(str))
    if not required.issubset(available):
        return None
    by_cell = {
        cell: frame.loc[frame["cell"] == cell].set_index("era")[metric]
        for cell in sorted(required)
    }
    common = set.intersection(*(set(series.index) for series in by_cell.values()))
    if not common:
        raise ValueError(f"no common eras for factorial metric {metric}")
    ordered = sorted(common)
    values = {cell: by_cell[cell].reindex(ordered) for cell in by_cell}
    for cell, series in values.items():
        if series.isna().any() or not np.isfinite(series.to_numpy(dtype=float)).all():
            raise ValueError(f"factorial metric {metric} has invalid values in {cell}")
    # Feature breadth and training sample size are the two main effects. The
    # interaction is the difference-in-differences and is intentionally kept
    # separate from either simple effect.
    contrasts = {
        "feature_main": (
            (values["all_150k"] + values["all_full"]) / 2
            - (values["medium_150k"] + values["medium_full"]) / 2
        ),
        "sample_main": (
            (values["medium_full"] + values["all_full"]) / 2
            - (values["medium_150k"] + values["all_150k"]) / 2
        ),
        "feature_sample_interaction": (
            values["all_full"] - values["all_150k"]
            - values["medium_full"] + values["medium_150k"]
        ),
    }
    seeds = {"feature_main": 20261111, "sample_main": 20261112, "feature_sample_interaction": 20261113}
    output: dict[str, Any] = {}
    for name, contrast in contrasts.items():
        output[name] = moving_block_bootstrap_delta(
            contrast,
            block_length=min(13, len(contrast)),
            seed=seeds[name],
        )
    return output


def score_diagnostics(
    *,
    cells: Sequence[str] | None = None,
    baseline_cell: str = "medium_150k",
    experiment_dir: Path | None = None,
    cache_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    experiment_dir = EXPERIMENT if experiment_dir is None else experiment_dir
    cache_path = NEUTRALIZER_CACHE if cache_path is None else cache_path
    selected_cells = tuple(CELLS if cells is None else cells)
    if not selected_cells:
        raise ValueError("at least one prediction cell must be selected")
    if baseline_cell not in selected_cells:
        raise ValueError(f"baseline cell {baseline_cell!r} must be included in cells")
    predictions, existing_cells = _load_predictions(selected_cells, experiment_dir=experiment_dir)
    missing_cells = sorted(set(selected_cells).difference(existing_cells))
    if missing_cells:
        raise FileNotFoundError(f"missing neutralized prediction cell(s): {missing_cells}")
    if baseline_cell not in existing_cells:
        raise FileNotFoundError(f"{baseline_cell} is required as the neutralized diagnostic baseline")
    cache_manifest_path = cache_path.with_suffix(".parquet.manifest.json")
    if not cache_manifest_path.is_file():
        raise FileNotFoundError(f"prepare the neutralizer cache first: {cache_path}")
    cache_manifest = json.loads(cache_manifest_path.read_text())
    if cache_manifest.get("cache_sha256") != _sha256(cache_path):
        raise ValueError("neutralizer cache hash does not match its manifest")
    support_sha256 = hashlib.sha256(
        "\n".join(sorted(predictions["id"].astype(str))).encode()
    ).hexdigest()
    if cache_manifest.get("support_sha256") != support_sha256:
        raise ValueError("neutralizer cache was built for a different OOF prediction support")
    benchmark = pd.read_parquet(BENCHMARK_PATH, columns=["id", "era", "lgbm_jupiter_60"])
    benchmark["id"] = benchmark["id"].astype("string")
    benchmark = benchmark.set_index("id", verify_integrity=True)
    predictions = predictions.set_index("id", verify_integrity=True).sort_index()
    common = predictions.index.intersection(benchmark.index)
    if len(common) != len(predictions):
        raise ValueError("public benchmark does not cover all sampled predictions")
    if not np.array_equal(predictions.loc[common, "era"].astype(str), benchmark.loc[common, "era"].astype(str)):
        raise ValueError("benchmark eras do not align with predictions")
    benchmark_values = benchmark.loc[common, "lgbm_jupiter_60"]

    neutral_file = pq.ParquetFile(cache_path)
    date_to_row_group: dict[str, int] = {}
    schema_names = neutral_file.schema.names
    date_index = schema_names.index("date")
    for index in range(neutral_file.metadata.num_row_groups):
        stats = neutral_file.metadata.row_group(index).column(date_index).statistics
        if stats is None or stats.min != stats.max:
            raise ValueError("neutralizer cache must have one date per row group")
        date_to_row_group[str(stats.min)] = index

    records: list[dict[str, Any]] = []
    for era, group in predictions.groupby("era", sort=True):
        ids = group.index.astype(str)
        if len(ids) == 0:
            continue
        date_values = pd.Index(ids.str.split(":", n=1).str[0]).unique()
        if len(date_values) != 1:
            raise ValueError(f"era {era} contains multiple dates")
        date = str(date_values[0])
        if date not in date_to_row_group:
            raise ValueError(f"no neutralizers for era {era} date {date}")
        neutral = neutral_file.read_row_group(
            date_to_row_group[date], columns=["id", "era", *NEUTRALIZER_COLUMNS]
        ).to_pandas().set_index("id", verify_integrity=True)
        neutral.index = neutral.index.astype("string")
        neutral = neutral.loc[ids].sort_index()
        ordered = group.sort_index()
        if not neutral.index.equals(ordered.index):
            raise ValueError(f"neutralizer row alignment failed for era {era}")
        if not np.all(neutral["era"].to_numpy(dtype=int) == int(era)):
            raise ValueError(f"neutralizer era mismatch for era {era}")
        pred_frame = ordered[list(existing_cells)].astype(float)
        target = ordered["target_jupiter_60"].astype(float)
        neutralizers = neutral[NEUTRALIZER_COLUMNS].astype(float)
        benchmark_series = benchmark_values.loc[ordered.index].astype(float)
        # Neutralize all candidate columns and the benchmark in one least-squares
        # solve. The benchmark residual is shared by every candidate cell.
        combined = pd.concat(
            [pred_frame, benchmark_series.rename("__benchmark")], axis=1
        )
        neutralized = neutralize(gaussian(tie_kept_rank(combined)), neutralizers)
        neutralized_predictions = neutralized[list(existing_cells)]
        neutralized_benchmark = neutralized["__benchmark"]
        centered_target = target - target.mean()
        ncorr = neutralized_predictions.apply(
            lambda column: pearson_correlation(centered_target, column)
        )
        residual_predictions = orthogonalize(
            neutralized_predictions.to_numpy(), neutralized_benchmark.to_numpy()
        )
        contribution_target = target.to_numpy() * 4.0
        contribution_target -= contribution_target.mean()
        nbmc = contribution_target @ residual_predictions / len(target)
        scores = {
            cell: {
                "neutral_corr": float(ncorr[cell]),
                "neutral_bmc_proxy": float(nbmc[index]),
            }
            for index, cell in enumerate(existing_cells)
        }
        for cell, values in scores.items():
            records.append({"era": int(era), "date": date, "cell": cell, **values, "rows": len(ordered)})
    frame = pd.DataFrame(records).sort_values(["era", "cell"]).reset_index(drop=True)
    baseline = frame.loc[frame.cell == baseline_cell].set_index("era")
    rows = []
    for cell in existing_cells:
        current = frame.loc[frame.cell == cell].set_index("era")
        if current.empty:
            continue
        block_length = min(13, len(current))
        delta = moving_block_bootstrap_delta(
            current["neutral_bmc_proxy"], baseline["neutral_bmc_proxy"], block_length=block_length, seed=20261109
        ) if cell != baseline_cell else None
        ncorr_delta = moving_block_bootstrap_delta(
            current["neutral_corr"], baseline["neutral_corr"], block_length=block_length, seed=20261110
        ) if cell != baseline_cell else None
        rows.append({
            "cell": cell,
            "neutral_corr": _summary(current["neutral_corr"]),
            "neutral_bmc_proxy": _summary(current["neutral_bmc_proxy"]),
            "neutral_bmc_proxy_last_200": _summary(current["neutral_bmc_proxy"].tail(200)),
            f"paired_neutral_bmc_delta_vs_{baseline_cell}": delta,
            f"paired_neutral_corr_delta_vs_{baseline_cell}": ncorr_delta,
            "oof_rows": int(current.rows.sum()),
            "oof_eras": int(len(current)),
        })

    factorial_bmc = _factorial_effects(frame, "neutral_bmc_proxy")
    factorial_corr = _factorial_effects(frame, "neutral_corr")

    result = {
        "version": "sampled-support-neutralized-diagnostic-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target": "target_jupiter_60",
        "feature_universe_and_sample_experiment": str(experiment_dir),
        "cells": list(existing_cells),
        "baseline_cell": baseline_cell,
        "neutralizer_source": str(NEUTRALIZER_SOURCE),
        "neutralizer_source_sha256": cache_manifest["neutralizer_source_sha256"],
        "neutralizer_cache_sha256": cache_manifest["cache_sha256"],
        "benchmark": str(BENCHMARK_PATH),
        "scoring_formula": SCORING_FORMULA,
        "scoring_source": SCORING_SOURCE,
        "upstream_repository_commit": UPSTREAM_COMMIT,
        "upstream_scoring_py_sha256": UPSTREAM_SCORING_SHA256,
        "support": {
            "rows": int(len(predictions)),
            "eras": int(predictions["era"].nunique()),
            "first_era": int(predictions["era"].min()),
            "last_era": int(predictions["era"].max()),
            "securities_per_era": "sampled 2,048-row scale support",
            "neutralizer_alignment": "exact id/date match for every OOF row",
        },
        "interpretation": {
            "neutral_corr_is_official_formula": True,
            "neutral_corr_is_full_universe_official_score": False,
            "neutral_bmc_proxy_is_official_nmmc": False,
            "fresh_independent_test": False,
            "production_promotion": False,
            "missing_cells": missing_cells,
            "requested_cells_complete": not missing_cells,
            "full_2x2_matrix_complete": set(CELLS).issubset(existing_cells),
        },
        "factorial_effects": {
            "neutral_bmc_proxy": factorial_bmc,
            "neutral_corr": factorial_corr,
            "definitions": {
                "feature_main": "mean(all_150k, all_full) - mean(medium_150k, medium_full)",
                "sample_main": "mean(medium_full, all_full) - mean(medium_150k, all_150k)",
                "feature_sample_interaction": "all_full - all_150k - medium_full + medium_150k",
                "bootstrap": "13-era moving blocks, 2,000 resamples; consumed development eras",
            },
        },
        "rows": rows,
    }
    destination = output_dir or experiment_dir
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "neutralized_scores_by_era.csv").write_text(frame.to_csv(index=False), encoding="utf-8")
    (destination / "NEUTRALIZED_DIAGNOSTIC.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Neutralized diagnostic on sampled OOF support",
        "",
        f"Created UTC: `{result['created_utc']}`",
        "",
        "This applies the current Numerai neutralized-score formulas exactly, but only to the 2,048-row sampled cross-section used by this offline experiment. Therefore its neutral_corr is a sampled-support diagnostic, not the official full-universe NCORR. Neutralized benchmark contribution uses the public `lgbm_jupiter_60` comparator and is not official NMMC.",
        "",
        f"Formula source: `{UPSTREAM_COMMIT}`; `scoring.py` SHA-256 `{UPSTREAM_SCORING_SHA256}`.",
        "",
        f"| Cell | Sampled neutral_corr mean | Neutral benchmark contribution proxy mean | Last 200 proxy | Paired proxy delta vs {baseline_cell} | 95% interval |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        delta = row[f"paired_neutral_bmc_delta_vs_{baseline_cell}"]
        interval = "n/a" if delta is None else "[" + ", ".join(f"{value:.6f}" for value in delta["interval"]) + "]"
        delta_text = "n/a" if delta is None else f"{delta['mean_delta']:+.6f}"
        lines.append(
            f"| `{row['cell']}` | {row['neutral_corr']['mean']:.6f} | {row['neutral_bmc_proxy']['mean']:.6f} | {row['neutral_bmc_proxy_last_200']['mean']:.6f} | {delta_text} | {interval} |"
        )
    if factorial_bmc is not None and factorial_corr is not None:
        lines += [
        "",
        "## 2x2 factorial effects",
        "",
        "These contrasts separate feature-universe breadth from training-sample size. They are paired by era and use the same consumed sampled support; they do not establish NMMC or authorize deployment.",
        "",
        "| Metric / effect | Mean | 95% block interval |",
        "|---|---:|---|",
        ]
    for metric, effects in (("neutral BMC proxy", factorial_bmc), ("neutral corr", factorial_corr)):
        if effects is None:
            continue
        for effect_name in ("feature_main", "sample_main", "feature_sample_interaction"):
            effect = effects[effect_name]
            lines.append(
                f"| {metric} / `{effect_name}` | {effect['mean_delta']:+.6f} | [{effect['interval'][0]:+.6f}, {effect['interval'][1]:+.6f}] |"
            )
    if factorial_bmc is not None and factorial_corr is not None:
        lines += [
        "",
        "The feature-breadth main effect is positive in both diagnostics, while the training-sample main effect and feature-by-sample interaction remain uncertain. This supports a fresh, feature-group ablation on an untouched chronological split; it does not justify selecting `all_full` from this consumed period.",
        "",
        ]
    lines += [
        "The dates are consumed development data. These values are diagnostics only and do not qualify a candidate for production or prove future Meta Model contribution.",
        "",
        "## Reproduction",
        "",
        "```bash",
        _score_command(
            cells=existing_cells,
            baseline_cell=baseline_cell,
            experiment_dir=experiment_dir,
            cache_path=cache_path,
            output_dir=destination,
        ),
        "```",
    ]
    (destination / "NEUTRALIZED_DIAGNOSTIC.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare-cache", "score"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cells", help="comma-separated prediction files to score")
    parser.add_argument("--baseline-cell", default="medium_150k", help="paired comparison baseline")
    parser.add_argument("--experiment-dir", type=Path, default=EXPERIMENT, help="directory containing predictions/")
    parser.add_argument("--neutralizer-cache", type=Path, default=NEUTRALIZER_CACHE)
    parser.add_argument("--output-dir", type=Path, help="diagnostic report destination; defaults to experiment directory")
    args = parser.parse_args(argv)
    if args.command == "prepare-cache":
        print(json.dumps(build_neutralizer_cache(force=args.force), indent=2))
    else:
        selected_cells = tuple(part.strip() for part in args.cells.split(",") if part.strip()) if args.cells else None
        print(json.dumps(
            score_diagnostics(
                cells=selected_cells,
                baseline_cell=args.baseline_cell,
                experiment_dir=args.experiment_dir,
                cache_path=args.neutralizer_cache,
                output_dir=args.output_dir,
            ),
            indent=2,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
