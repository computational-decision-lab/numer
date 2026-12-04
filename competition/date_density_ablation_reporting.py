"""Validate and finalize date-density scores from completed per-era artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from competition import date_density_ablation as experiment


def _require_unique_support(frame: pd.DataFrame, label: str) -> None:
    if frame.duplicated(["era", "density"]).any():
        raise ValueError(f"{label} has duplicate era/density records")
    if set(frame.density) != set(experiment.DATE_STRIDES):
        raise ValueError(f"{label} does not contain all registered density arms")
    shared_eras = None
    for density, group in frame.groupby("density"):
        eras = set(group.era.astype(int))
        if len(group) != len(eras):
            raise ValueError(f"{label} has duplicate era support for {density}")
        if shared_eras is None:
            shared_eras = eras
        elif eras != shared_eras:
            raise ValueError(f"{label} arms do not share the same era support")


def summarize_density_contrasts(
    raw_per_era: pd.DataFrame,
    neutralized_per_era: pd.DataFrame,
    *,
    bootstrap: dict | None = None,
) -> dict:
    """Summarize paired density contrasts, preserving era/date alignment."""
    bootstrap = bootstrap or experiment.BOOTSTRAP
    for frame, required, label in (
        (raw_per_era, {"date", "era", "cv_fold", "density", "corr", "bmc"}, "raw scores"),
        (neutralized_per_era,
         {"date", "era", "cv_fold", "density", "neutral_corr", "neutral_bmc_proxy"},
         "neutralized scores"),
    ):
        if not required.issubset(frame.columns) or frame.empty:
            raise ValueError(f"{label} are missing required columns")
        _require_unique_support(frame, label)
        numeric_columns = required.difference({"date", "density"})
        if not np.isfinite(frame[list(numeric_columns)].to_numpy(dtype=float)).all():
            raise ValueError(f"{label} contain nonfinite values")

    comparisons = [
        ("weekly", "every_4_weeks", "PRIMARY"),
        ("every_2_weeks", "every_4_weeks", "SECONDARY"),
        ("weekly", "every_2_weeks", "SECONDARY"),
    ]
    contrasts = {}
    metric_sources = (
        (raw_per_era, ("bmc",)),
        (neutralized_per_era, ("neutral_bmc_proxy", "neutral_corr")),
    )
    for candidate, baseline, priority in comparisons:
        contrast = {"candidate": candidate, "baseline": baseline, "priority": priority, "metrics": {}}
        for frame, metrics in metric_sources:
            candidate_rows = frame.loc[frame.density.eq(candidate)].sort_values("era").set_index("era")
            baseline_rows = frame.loc[frame.density.eq(baseline)].sort_values("era").set_index("era")
            if not candidate_rows.index.equals(baseline_rows.index):
                raise ValueError(f"{candidate} and {baseline} era supports differ")
            for metric in metrics:
                delta = candidate_rows[metric] - baseline_rows[metric]
                years = pd.to_datetime(candidate_rows.date, format="%Y-%m-%d", errors="raise").dt.year
                contrast["metrics"][metric] = {
                    "paired": experiment.moving_block_bootstrap_delta(delta, **bootstrap),
                    "recent_200_delta": float(delta.tail(200).mean()),
                    "fold_deltas": {
                        str(int(fold)): float(values.mean())
                        for fold, values in delta.groupby(candidate_rows.cv_fold)
                    },
                    "year_deltas": {
                        str(int(year)): float(values.mean())
                        for year, values in delta.groupby(years)
                    },
                }
        contrasts[f"{candidate}_minus_{baseline}"] = contrast
    return contrasts


def _score_summary(scores: pd.DataFrame, *, include_per_fold: bool = True) -> dict:
    scores = scores.sort_values("era").set_index("era")
    corr = experiment._summary(scores["corr"])
    bmc = experiment._summary(scores["bmc"])
    return {
        "corr_mean": corr["mean"],
        "bmc_mean": bmc["mean"],
        "corr": corr,
        "bmc": bmc,
        "bmc_last_200_eras": experiment._summary(scores["bmc"].tail(200)),
        "spearman_with_benchmark_mean": float(scores["spearman_with_benchmark"].mean()),
        "coverage": {
            "prediction_rows": int(scores.rows.sum()),
            "benchmark_rows": int(scores.benchmark_rows.sum()),
            "fraction": 1.0,
            "n_eras": int(len(scores)),
            "first_era": str(scores.index[0]),
            "last_era": str(scores.index[-1]),
        },
        "per_fold": {
            str(int(fold)): _score_summary(group.reset_index(), include_per_fold=False)
            for fold, group in scores.groupby("cv_fold", sort=False)
        } if include_per_fold and "cv_fold" in scores else {},
    }


def _validate_score_artifacts(output: Path, registration: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_path = output / "raw_per_era.csv"
    neutral_path = output / "neutralized_per_era.csv"
    plot_path = output / "date_density_ablation.png"
    if not all(path.is_file() for path in (raw_path, neutral_path, plot_path)):
        raise FileNotFoundError("completed per-era score artifacts or plot are missing")
    if plot_path.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("cumulative score plot is not a valid PNG")

    expected_rows = {
        int(era): int(count)
        for era, count in registration["validation_support"]["rows_by_era"].items()
    }
    expected_fold = {
        era: fold["fold"]
        for fold in registration["folds"]
        for era in range(fold["validation_start"], fold["validation_end"] + 1)
    }
    raw = pd.read_csv(raw_path)
    _require_unique_support(raw, "raw scores")
    raw["date"] = raw.era.astype(int).map(experiment._date_for_era)
    raw_rows = raw.era.astype(int).map(expected_rows)
    raw_folds = raw.era.astype(int).map(expected_fold)
    if (raw_rows.isna().any() or not raw.rows.eq(raw_rows).all()
            or not raw.benchmark_rows.eq(raw_rows).all() or not raw.coverage.eq(1.0).all()
            or not np.array_equal(raw.cv_fold.to_numpy(), raw_folds.to_numpy())):
        raise ValueError("raw per-era results differ from registered validation support")

    neutral = pd.read_csv(neutral_path)
    _require_unique_support(neutral, "neutralized scores")
    neutral_rows = neutral.era.astype(int).map(expected_rows)
    neutral_folds = neutral.era.astype(int).map(expected_fold)
    expected_dates = neutral.era.astype(int).map(experiment._date_for_era)
    if (neutral_rows.isna().any() or not neutral.rows.eq(neutral_rows).all()
            or not np.array_equal(neutral.cv_fold.to_numpy(), neutral_folds.to_numpy())
            or not np.array_equal(neutral.date.astype(str).to_numpy(), expected_dates.to_numpy())):
        raise ValueError("neutralized per-era results differ from registered validation support")

    for density in experiment.DATE_STRIDES:
        for fold, definition in experiment.FOLDS.items():
            folder = output / "fits" / f"{density}_fold{fold}"
            fit_record = json.loads((folder / "fit.json").read_text())
            predict_record = json.loads((folder / "predict.json").read_text())
            model_path = folder / "model.txt"
            golden_path = folder / "golden.npz"
            predictions_path = folder / "predictions.parquet"
            expected_prediction_rows = sum(
                count for era, count in expected_rows.items()
                if definition["validation_start"] <= era <= definition["validation_end"]
            )
            if (fit_record.get("registration_sha256") != registration["registration_sha256"]
                    or fit_record.get("density") != density or fit_record.get("fold") != fold
                    or fit_record.get("feature_count") != 512 or fit_record.get("actual_trees") != 300
                    or fit_record.get("model_sha256") != experiment.sha256_file(model_path)
                    or fit_record.get("golden_sha256") != experiment.sha256_file(golden_path)
                    or fit_record.get("golden_max_abs_error") != 0.0):
                raise ValueError(f"fitted model artifact differs from registration: {density} fold {fold}")
            if (predict_record.get("registration_sha256") != registration["registration_sha256"]
                    or predict_record.get("density") != density or predict_record.get("fold") != fold
                    or predict_record.get("status") != "PREDICTED_COMPLETE_VALIDATION"
                    or predict_record.get("rows") != expected_prediction_rows
                    or predict_record.get("prediction_sha256") != experiment.sha256_file(predictions_path)):
                raise ValueError(f"prediction artifact differs from registration: {density} fold {fold}")
    return raw, neutral


def _artifact_hashes(output: Path) -> dict:
    paths = [
        output / "registration.json",
        output / "raw_per_era.csv",
        output / "neutralized_per_era.csv",
        output / "date_density_ablation.png",
        Path(experiment.__file__),
        Path(__file__),
    ]
    for density in experiment.DATE_STRIDES:
        for fold in experiment.FOLDS:
            folder = output / "fits" / f"{density}_fold{fold}"
            paths.extend((folder / "fit.json", folder / "model.txt", folder / "golden.npz",
                          folder / "predict.json", folder / "predictions.parquet"))
    return {str(path.resolve()): experiment.sha256_file(path) for path in paths}


def _execution_summary(output: Path) -> dict:
    result = {}
    for density in experiment.DATE_STRIDES:
        folds = {}
        for fold in experiment.FOLDS:
            folder = output / "fits" / f"{density}_fold{fold}"
            fit = json.loads((folder / "fit.json").read_text())
            prediction = json.loads((folder / "predict.json").read_text())
            folds[str(fold)] = {
                "training_rows": fit["training_rows"],
                "training_eras": len(fit["training_eras"]),
                "fit_seconds": fit["fit_seconds"],
                "peak_rss_bytes": fit["resources"]["peak_rss_bytes"],
                "prediction_rows": prediction["rows"],
                "predict_seconds": prediction["seconds"],
            }
        result[density] = {
            "folds": folds,
            "total_fit_seconds": sum(item["fit_seconds"] for item in folds.values()),
            "total_predict_seconds": sum(item["predict_seconds"] for item in folds.values()),
            "max_peak_rss_bytes": max(item["peak_rss_bytes"] for item in folds.values()),
        }
    return result


def _render_report(summary: dict, raw: pd.DataFrame, neutral: pd.DataFrame) -> str:
    lines = [
        "# Training date-density ablation",
        "",
        "Status: `COMPLETED_CONSUMED_DEVELOPMENT_DIAGNOSTIC`",
        "",
        "The three arms use a common deterministic 2,048-stock weekly sample, frozen fold-local K512 features, and the same 300-tree LightGBM recipe. Only the training-date grid differs.",
        "",
        "Summary generation resumed from the completed per-era raw and neutralized score tables after aggregation and report-rendering errors. Model fitting, prediction, and per-era scoring were not repeated.",
        "",
        "| Arm | CORR | Raw BMC | Recent 200 BMC | Neutral corr | Neutral BMC proxy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for density in experiment.DATE_STRIDES:
        raw_group = raw.loc[raw.density.eq(density)]
        neutral_group = neutral.loc[neutral.density.eq(density)]
        lines.append(
            f"| {density} | {raw_group['corr'].mean():.9f} | {raw_group['bmc'].mean():.9f} "
            f"| {raw_group.sort_values('era').tail(200)['bmc'].mean():.9f} "
            f"| {neutral_group['neutral_corr'].mean():.9f} "
            f"| {neutral_group['neutral_bmc_proxy'].mean():.9f} |"
        )
    lines += ["", "![Cumulative benchmark contribution diagnostics](date_density_ablation.png)", "",
              "## Execution cost", "",
              "| Arm | Total fit minutes | Total prediction minutes | Peak RSS GiB |",
              "|---|---:|---:|---:|"]
    for density, execution in summary["execution"].items():
        lines.append(
            f"| {density} | {execution['total_fit_seconds'] / 60:.2f} "
            f"| {execution['total_predict_seconds'] / 60:.2f} "
            f"| {execution['max_peak_rss_bytes'] / 1024**3:.2f} |"
        )
    lines += [
              "",
              "## Paired density contrasts", ""]
    for name, contrast in summary["contrasts"].items():
        lines.append(f"### {name.replace('_', ' ')}")
        for metric, result in contrast["metrics"].items():
            interval = result["paired"]["interval"]
            lines.append(
                f"- `{metric}` delta {result['paired']['mean_delta']:+.9f}, 95% block interval "
                f"[{interval[0]:+.9f}, {interval[1]:+.9f}], fold deltas {result['fold_deltas']}, "
                f"year deltas {result['year_deltas']}"
            )
    lines += [
        "",
        f"Primary diagnostic decision: `{summary['primary_diagnostic_decision']}`.",
        "All scores use consumed 2019-2023 labels. Neutral BMC is a public-benchmark proxy, not official NMMC. Secondary contrasts are exploratory. No arm is promoted or submitted by this run.",
        "",
    ]
    return "\n".join(lines)


def _write_exclusive(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(content)
    try:
        os.link(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    temporary.unlink()


def finalize(output: Path) -> dict:
    output = Path(output).resolve()
    summary_path = output / "summary.json"
    report_path = output / "experiment.md"
    if summary_path.exists() or report_path.exists():
        raise FileExistsError("final report already exists; refusing to overwrite it")

    registration = experiment.load_registration(output, allow_registered_runner_change=True)
    raw, neutral = _validate_score_artifacts(output, registration)
    contrasts = summarize_density_contrasts(raw, neutral)
    primary = contrasts["weekly_minus_every_4_weeks"]["metrics"]["neutral_bmc_proxy"]
    all_deltas = [*primary["fold_deltas"].values(), *primary["year_deltas"].values()]
    decision = (
        "SUPPORTED_ON_CONSUMED_DEVELOPMENT_ONLY"
        if primary["paired"]["interval"][0] > 0 and all(delta > 0 for delta in all_deltas)
        else "UNCONFIRMED"
    )
    scores = {
        density: _score_summary(raw.loc[raw.density.eq(density)])
        for density in experiment.DATE_STRIDES
    }
    artifact_hashes = _artifact_hashes(output)
    report_source_hash = experiment.sha256_file(Path(__file__))
    runner_path = str(Path(experiment.__file__).resolve())
    registered_runner_hash = registration["source_sha256"][runner_path]
    current_runner_hash = experiment.sha256_file(runner_path)
    summary = {
        "status": "COMPLETED_CONSUMED_DEVELOPMENT_DIAGNOSTIC",
        **experiment.FLAGS,
        "registration_sha256": registration["registration_sha256"],
        "scores": scores,
        "execution": _execution_summary(output),
        "contrasts": contrasts,
        "primary_diagnostic_decision": decision,
        "raw_per_era_sha256": artifact_hashes[str((output / 'raw_per_era.csv').resolve())],
        "neutralized_per_era_sha256": artifact_hashes[str((output / 'neutralized_per_era.csv').resolve())],
        "plot_sha256": artifact_hashes[str((output / 'date_density_ablation.png').resolve())],
        "summary_generator_sha256": report_source_hash,
        "registered_runner_source_sha256": registered_runner_hash,
        "recovery_runner_source_sha256": current_runner_hash,
        "runner_source_changed_during_summary_recovery": registered_runner_hash != current_runner_hash,
        "scored_artifact_sha256": artifact_hashes,
        "summary_recovered_from_per_era_artifacts": True,
        "summary_created_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": registration["limitations"],
    }
    report = _render_report(summary, raw, neutral)
    summary_content = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _write_exclusive(summary_path, summary_content)
    _write_exclusive(report_path, report)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    finalize(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
