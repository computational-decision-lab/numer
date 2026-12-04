"""Score a fixed blend of raw-label and benchmark-residual Jupiter predictions.

The parent residual experiment supplies immutable, matched OOF predictions. This
module only creates local fixed-weight diagnostics. It never fits, uploads,
submits, stakes, or changes a production model.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numerai_tools.scoring import gaussian, tie_kept_rank

from competition import benchmark_residual_experiment as parent
from competition.matched_neutralized_diagnostic import score_group
from competition.neutralized_diagnostic import NEUTRALIZER_COLUMNS
from competition.scoring import max_drawdown, moving_block_bootstrap_delta, per_era_scores


ROOT = Path(__file__).resolve().parents[1]
PARENT_OUTPUT = ROOT / "local_research/benchmark_residual_20261118"
DEFAULT_OUTPUT = ROOT / "local_research/benchmark_residual_blend_20261118"
TARGET = parent.TARGET
BENCHMARK = parent.BENCHMARK
CACHE = parent.CACHE
RAW = "matched_raw"
RESIDUAL = "matched_residual"
WEIGHTS = (0.00, 0.10, 0.20, 0.25, 0.30)
PRIMARY_WEIGHT = 0.25
BOOTSTRAP = dict(parent.BOOTSTRAP)
FLAGS = dict(parent.p0.FLAGS)
VERSION = "benchmark-residual-blend-v1"
COMPONENTS = (RAW, RESIDUAL)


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


def write_json(path: str | Path, value: object, *, exclusive: bool = False) -> None:
    with Path(path).open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def blend_name(weight: float) -> str:
    return f"blend_residual_{weight:.2f}"


def _validate_weight(weight: float) -> float:
    value = float(weight)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("residual weight must be finite and in [0, 1]")
    return value


def normalized_components(frame: pd.DataFrame, components: Iterable[str] = COMPONENTS) -> pd.DataFrame:
    """Apply tie-kept rank and Gaussian transform independently within each era."""
    columns = tuple(components)
    if columns != COMPONENTS:
        raise ValueError(f"components must be exactly {COMPONENTS}")
    required = {"era", *columns}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("component frame is missing required columns")
    if not frame.index.is_unique:
        raise ValueError("component frame index must be unique")
    if not np.isfinite(frame[list(columns)].to_numpy(dtype=float)).all():
        raise ValueError("component predictions must be finite")
    values = pd.DataFrame(index=frame.index, columns=columns, dtype=float)
    for _, group in frame.groupby("era", sort=False):
        transformed = gaussian(tie_kept_rank(group[list(columns)].astype(float)))
        values.loc[group.index, list(columns)] = transformed.to_numpy(dtype=float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("normalized component predictions must be finite")
    return values


def materialize_blends(frame: pd.DataFrame, weights: Iterable[float] = WEIGHTS) -> pd.DataFrame:
    """Return raw components plus the predeclared normalized fixed-weight blends."""
    normalized = normalized_components(frame)
    result = frame[list(COMPONENTS)].copy()
    seen: set[float] = set()
    for raw_weight in weights:
        weight = _validate_weight(raw_weight)
        if weight in seen:
            raise ValueError("blend weights must be unique")
        seen.add(weight)
        result[blend_name(weight)] = (1.0 - weight) * normalized[RAW] + weight * normalized[RESIDUAL]
    return result


def validate_prediction_support(reference: pd.DataFrame, candidate: pd.DataFrame) -> None:
    """Require identical ordered OOF support and target metadata."""
    required = ["id", "date", "era", TARGET, "cv_fold"]
    for label, frame in (("reference", reference), ("candidate", candidate)):
        if not set(required).issubset(frame.columns) or frame.empty:
            raise ValueError(f"{label} support is missing required columns")
        if frame.id.isna().any() or frame.id.duplicated().any():
            raise ValueError(f"{label} support has null or duplicate IDs")
    left = reference[required].reset_index(drop=True)
    right = candidate[required].reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True, check_categorical=False)
    except AssertionError as error:
        raise ValueError("prediction supports differ") from error


def _read_parent_predictions() -> pd.DataFrame:
    paths = {name: PARENT_OUTPUT / "predictions" / f"{name}.parquet" for name in COMPONENTS}
    frames = {}
    for name, path in paths.items():
        frame = pd.read_parquet(path)
        required = {"id", "date", "era", TARGET, "cv_fold", "prediction"}
        if not required.issubset(frame.columns):
            raise ValueError(f"parent prediction is missing columns: {path}")
        frame = frame[["id", "date", "era", TARGET, "cv_fold", "prediction"]].copy()
        frame["id"] = frame["id"].astype(str)
        if not np.isfinite(frame.prediction.to_numpy(dtype=float)).all():
            raise ValueError(f"parent prediction contains nonfinite values: {path}")
        frames[name] = frame.rename(columns={"prediction": name})
    reference = frames[RAW][["id", "date", "era", TARGET, "cv_fold"]]
    validate_prediction_support(reference, frames[RESIDUAL])
    merged = reference.copy()
    merged[RAW] = frames[RAW][RAW].to_numpy(dtype=float)
    merged[RESIDUAL] = frames[RESIDUAL][RESIDUAL].to_numpy(dtype=float)
    if merged.groupby("era", sort=False).size().ne(2048).any():
        raise ValueError("parent support must contain exactly 2,048 rows per era")
    if merged.groupby("date", sort=False).era.nunique().ne(1).any():
        raise ValueError("parent support has inconsistent date/era metadata")
    return merged


def _parent_contract() -> tuple[dict, dict, pd.DataFrame]:
    registration = parent.load_registration(PARENT_OUTPUT)
    summary = json.loads((PARENT_OUTPUT / "summary.json").read_text(encoding="utf-8"))
    if summary.get("registration_sha256") != registration["registration_sha256"]:
        raise ValueError("parent summary registration differs")
    if summary.get("status") != "COMPLETED_CONSUMED_DEVELOPMENT":
        raise ValueError("parent residual experiment is not complete")
    frame = _read_parent_predictions()
    if len(frame) != summary.get("rows") or frame.era.nunique() != summary.get("eras"):
        raise ValueError("parent summary support differs from prediction files")
    return registration, summary, frame


def _input_hashes(output: Path, parent_registration: dict) -> dict[str, str]:
    paths = [
        PARENT_OUTPUT / "PREREGISTRATION.json",
        PARENT_OUTPUT / "summary.json",
        PARENT_OUTPUT / "per_era.csv",
        PARENT_OUTPUT / "predictions/matched_raw.parquet",
        PARENT_OUTPUT / "predictions/matched_residual.parquet",
        CACHE,
        Path(parent.__file__),
        Path(__file__),
        ROOT / "competition/matched_neutralized_diagnostic.py",
        ROOT / "competition/neutralized_scoring.py",
        ROOT / "competition/scoring.py",
        output / "predictions/matched_raw.parquet",
        output / "predictions/matched_residual.parquet",
    ]
    hashes = {str(path.resolve()): sha256_file(path) for path in paths}
    if hashes[str((PARENT_OUTPUT / "PREREGISTRATION.json").resolve())] != sha256_file(PARENT_OUTPUT / "PREREGISTRATION.json"):
        raise ValueError("parent registration hash bookkeeping failed")
    if parent_registration.get("registration_sha256") is None:
        raise ValueError("parent registration has no digest")
    return hashes


def prepare(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite prepared blend experiment: {output}")
    parent_registration, parent_summary, frame = _parent_contract()
    output.mkdir(parents=True, exist_ok=True)
    predictions = output / "predictions"
    predictions.mkdir()
    for name in COMPONENTS:
        source = PARENT_OUTPUT / "predictions" / f"{name}.parquet"
        shutil.copy2(source, predictions / source.name)
    copied = _read_child_predictions(output)
    registration = {
        "version": VERSION,
        "status": "PREPARED_NOT_SCORED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **FLAGS,
        "target": TARGET,
        "benchmark": BENCHMARK,
        "parent_registration_sha256": parent_registration["registration_sha256"],
        "parent_summary_sha256": sha256_file(PARENT_OUTPUT / "summary.json"),
        "weights": list(WEIGHTS),
        "primary_weight": PRIMARY_WEIGHT,
        "component_formula": "per-era tie-kept rank -> Gaussian for each component; weighted sum; final score applies canonical rank/Gaussian",
        "bootstrap": BOOTSTRAP,
        "runtime": parent.p0.runtime(),
        "support": {
            "rows": len(frame),
            "eras": int(frame.era.nunique()),
            "rows_per_era": 2048,
            "first_era": int(frame.era.min()),
            "last_era": int(frame.era.max()),
            "period": "consumed development 2019-2023",
        },
        "parent_prediction_sha256": {
            name: sha256_file(PARENT_OUTPUT / "predictions" / f"{name}.parquet") for name in COMPONENTS
        },
        "child_prediction_sha256": {
            name: sha256_file(predictions / f"{name}.parquet") for name in COMPONENTS
        },
        "input_sha256": {},
        "limitations": [
            "All labels and predictions are consumed 2019-2023 development evidence.",
            "Neutralized public-benchmark contribution is an offline proxy, not official NMMC.",
            "The fixed grid is diagnostic; no weight is selected for production.",
            "No result authorizes production promotion, upload, submission, staking, or Top 1% claims.",
        ],
    }
    registration["input_sha256"] = _input_hashes(output, parent_registration)
    registration["registration_sha256"] = canonical_hash(registration)
    write_json(output / "PREREGISTRATION.json", registration, exclusive=True)
    return registration


def _read_child_predictions(output: Path) -> pd.DataFrame:
    frames = {}
    for name in COMPONENTS:
        path = output / "predictions" / f"{name}.parquet"
        frame = pd.read_parquet(path)
        frame["id"] = frame["id"].astype(str)
        frames[name] = frame.rename(columns={"prediction": name})
    reference = frames[RAW][["id", "date", "era", TARGET, "cv_fold"]]
    validate_prediction_support(reference, frames[RESIDUAL])
    result = reference.copy()
    result[RAW] = frames[RAW][RAW].to_numpy(dtype=float)
    result[RESIDUAL] = frames[RESIDUAL][RESIDUAL].to_numpy(dtype=float)
    return result


def load_registration(output: Path) -> dict:
    output = Path(output).resolve()
    registration = json.loads((output / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    unsigned = dict(registration)
    digest = unsigned.pop("registration_sha256", None)
    if digest != canonical_hash(unsigned):
        raise ValueError("blend registration hash mismatch")
    if (registration.get("version") != VERSION or tuple(registration.get("weights", ())) != WEIGHTS
            or registration.get("primary_weight") != PRIMARY_WEIGHT
            or registration.get("runtime") != parent.p0.runtime()
            or registration.get("parent_registration_sha256") is None):
        raise ValueError("blend registration or runtime differs")
    parent_registration, _, _ = _parent_contract()
    if parent_registration["registration_sha256"] != registration["parent_registration_sha256"]:
        raise ValueError("parent registration differs")
    for path, expected in registration["input_sha256"].items():
        if sha256_file(path) != expected:
            raise ValueError(f"registered input differs: {path}")
    return registration


def _summary(scores: pd.DataFrame, metric: str) -> dict:
    series = scores[metric]
    return {
        "mean": float(series.mean()),
        "std": float(series.std(ddof=0)),
        "max_drawdown": max_drawdown(series),
        "recent_200": float(series.tail(200).mean()),
        "by_fold": {str(int(fold)): float(group[metric].mean()) for fold, group in scores.groupby("cv_fold")},
    }


def _score_cells(frame: pd.DataFrame, cells: list[str]) -> dict[str, pd.DataFrame]:
    benchmark = parent.read_benchmark()
    benchmark_values = parent.align_benchmark(frame[["id", "era"]], benchmark)
    frame = frame.copy()
    frame[BENCHMARK] = benchmark_values.to_numpy(dtype=float)
    neutral = parent.neutral_scores(frame, cells)
    outputs: dict[str, pd.DataFrame] = {}
    benchmark_frame = frame[["id", "era", BENCHMARK]].copy()
    for cell in cells:
        predictions = frame[["id", "era", TARGET, "cv_fold", cell]].rename(columns={cell: "prediction"})
        raw_scores = per_era_scores(predictions, benchmark_frame, prediction_col="prediction", benchmark_col=BENCHMARK)
        raw_scores["date"] = frame.groupby("era", sort=False).date.first().reindex(raw_scores.index).to_numpy()
        outputs[cell] = raw_scores.join(neutral[cell], validate="one_to_one")
    return outputs


def _contrast(candidate: pd.DataFrame, baseline: pd.DataFrame) -> dict[str, object]:
    output: dict[str, object] = {}
    for metric in ("corr", "bmc", "neutral_corr", "neutral_bmc_proxy"):
        delta = candidate[metric] - baseline[metric]
        fold_values = {str(int(fold)): float(values.mean()) for fold, values in delta.groupby(candidate.cv_fold)}
        years = pd.to_datetime(candidate["date"], format="%Y-%m-%d", errors="raise").dt.year
        output[metric] = {
            "full": moving_block_bootstrap_delta(delta, **BOOTSTRAP),
            "recent_200": moving_block_bootstrap_delta(delta.tail(200), **BOOTSTRAP),
            "fold_deltas": fold_values,
            "year_deltas": {str(int(year)): float(values.mean()) for year, values in delta.groupby(years)},
        }
    return output


def _prediction_correlations(frame: pd.DataFrame, cells: list[str]) -> dict[str, dict[str, float]]:
    values = frame[cells].astype(float)
    return {
        "pearson": values.corr(method="pearson").round(12).to_dict(),
        "spearman": values.corr(method="spearman").round(12).to_dict(),
    }


def _render_report(summary: dict) -> str:
    rows = summary["grid"]
    primary = summary["primary_contrast"]["neutral_bmc_proxy"]
    lines = [
        "# Benchmark-residual fixed blend diagnostic",
        "",
        "Status: `COMPLETED_CONSUMED_DEVELOPMENT_DIAGNOSTIC`",
        "",
        "This read-only experiment blends the existing raw-label and public-benchmark-residual Jupiter-60 predictions on identical 2,048-row-per-era support.",
        "",
        "## Fixed grid",
        "",
        "Each component is tie-kept ranked and Gaussian transformed within era before the fixed weighted sum. The final score uses the canonical Numerai rank/Gaussian and neutralization path.",
        "",
        "| Residual weight | CORR | Raw BMC | Neutral corr | Neutral BMC proxy | Delta vs raw |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['residual_weight']:.2f} | {row['corr_mean']:.9f} | {row['bmc_mean']:.9f} | {row['neutral_corr_mean']:.9f} | {row['neutral_bmc_proxy_mean']:.9f} | {row['primary_delta_mean']:+.9f} [{row['primary_delta_interval'][0]:+.9f}, {row['primary_delta_interval'][1]:+.9f}] |"
        )
    lines.extend([
        "",
        "## Primary hypothesis",
        "",
        f"The predeclared primary is residual weight `{PRIMARY_WEIGHT:.2f}`. Its neutralized public-benchmark contribution proxy delta versus the raw-label control is `{primary['full']['mean_delta']:+.9f}` with a 95% 13-era block interval `[{primary['full']['interval'][0]:+.9f}, {primary['full']['interval'][1]:+.9f}]`.",
        f"Fold deltas: `{primary['fold_deltas']}`. Calendar-year deltas: `{primary['year_deltas']}`. Recent-200 mean delta: `{primary['recent_200']['mean_delta']:+.9f}`.",
        "",
        f"Decision: `{summary['primary_decision']}`.",
        "",
        "The proxy uses the public benchmark in place of the Numerai Meta Model. It is not official NMMC or NCORR. All labels are consumed 2019-2023 development evidence, so this result cannot establish fresh out-of-sample skill, Top 1% rank, or production readiness. No upload, submission, stake, or production promotion occurred.",
        "",
    ])
    return "\n".join(lines)


def score(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    if (output / "summary.json").exists():
        raise FileExistsError(output / "summary.json")
    registration = load_registration(output)
    frame = _read_child_predictions(output)
    blends = materialize_blends(frame)
    for name in [blend_name(weight) for weight in WEIGHTS]:
        frame[name] = blends[name].to_numpy(dtype=float)
    cells = [RAW, RESIDUAL, *[blend_name(weight) for weight in WEIGHTS]]
    scores = _score_cells(frame, cells)
    records = []
    summaries = {}
    for cell in cells:
        current = scores[cell].copy()
        current["cell"] = cell
        current["era"] = current.index.astype(int)
        records.append(current.reset_index(drop=True))
        summaries[cell] = {
            "corr": _summary(scores[cell], "corr"),
            "bmc": _summary(scores[cell], "bmc"),
            "neutral_corr": _summary(scores[cell], "neutral_corr"),
            "neutral_bmc_proxy": _summary(scores[cell], "neutral_bmc_proxy"),
            "mean_spearman_with_benchmark": float(scores[cell].spearman_with_benchmark.mean()),
        }
    per_era = pd.concat(records, ignore_index=True).sort_values(["era", "cell"])
    per_era_path = output / "per_era.csv"
    per_era.to_csv(per_era_path, index=False)
    raw_scores = scores[RAW]
    contrasts = {}
    grid = []
    for weight in WEIGHTS:
        cell = blend_name(weight)
        contrast = _contrast(scores[cell], raw_scores)
        contrasts[cell] = contrast
        primary = contrast["neutral_bmc_proxy"]["full"]
        grid.append({
            "residual_weight": weight,
            "cell": cell,
            "corr_mean": summaries[cell]["corr"]["mean"],
            "bmc_mean": summaries[cell]["bmc"]["mean"],
            "neutral_corr_mean": summaries[cell]["neutral_corr"]["mean"],
            "neutral_bmc_proxy_mean": summaries[cell]["neutral_bmc_proxy"]["mean"],
            "primary_delta_mean": primary["mean_delta"],
            "primary_delta_interval": primary["interval"],
            "recent_200_delta": contrast["neutral_bmc_proxy"]["recent_200"]["mean_delta"],
        })
    primary_cell = blend_name(PRIMARY_WEIGHT)
    primary_contrast = contrasts[primary_cell]
    primary_metric = primary_contrast["neutral_bmc_proxy"]["full"]
    all_directional = [*primary_contrast["neutral_bmc_proxy"]["fold_deltas"].values(),
                       *primary_contrast["neutral_bmc_proxy"]["year_deltas"].values()]
    decision = (
        "SUPPORTED_ON_CONSUMED_DEVELOPMENT_ONLY"
        if primary_metric["interval"][0] > 0
        and primary_contrast["neutral_bmc_proxy"]["recent_200"]["mean_delta"] > 0
        and all(value > 0 for value in all_directional)
        else "UNCONFIRMED"
    )
    correlations = _prediction_correlations(frame, [RAW, RESIDUAL, primary_cell])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for weight in WEIGHTS:
        cell = blend_name(weight)
        current = scores[cell].sort_index()
        axes[0].plot(current.index, current.bmc.cumsum(), label=f"residual {weight:.2f}")
        axes[1].plot(current.index, current.neutral_bmc_proxy.cumsum(), label=f"residual {weight:.2f}")
    axes[0].set_title("Cumulative public-benchmark BMC proxy")
    axes[1].set_title("Cumulative neutralized public-benchmark contribution proxy")
    axes[1].set_xlabel("Era")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(ncol=3)
    figure.tight_layout()
    plot_path = output / "benchmark_residual_blend.png"
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)
    summary = {
        "status": "COMPLETED_CONSUMED_DEVELOPMENT_DIAGNOSTIC",
        "registration_sha256": registration["registration_sha256"],
        "rows": len(frame),
        "eras": int(frame.era.nunique()),
        "primary_weight": PRIMARY_WEIGHT,
        "scores": summaries,
        "grid": grid,
        "contrasts_vs_raw": contrasts,
        "primary_contrast": primary_contrast,
        "primary_decision": decision,
        "prediction_correlations": correlations,
        "per_era_sha256": sha256_file(per_era_path),
        "plot_sha256": sha256_file(plot_path),
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
        "official_nmmc": None,
        "limitations": registration["limitations"],
    }
    write_json(output / "summary.json", summary, exclusive=True)
    (output / "experiment.md").write_text(_render_report(summary), encoding="utf-8")
    print(json.dumps({"primary_decision": decision, "primary_delta": primary_metric["mean_delta"],
                      "primary_interval": primary_metric["interval"]}, ensure_ascii=False), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.output)
    else:
        score(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
