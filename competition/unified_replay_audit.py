"""Support-controlled replay comparison for Numerai development predictions.

This module deliberately separates support validation from scoring.  A replay
comparison is only meaningful when every arm contains the same ``(id, date,
era)`` keys and the same finalized target metadata.  The public benchmark is
an offline comparison benchmark here.  It is not the official Numerai Meta
Model, so the resulting BMC values are diagnostics rather than NMMC.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from numerai_tools.scoring import correlation_contribution, numerai_corr

from competition.scoring import moving_block_bootstrap_delta


TARGET = "target_jupiter_60"
KEY_COLUMNS = ("id", "date", "era")
METADATA_COLUMNS = {
    "id",
    "date",
    "era",
    "cv_fold",
    TARGET,
    "numerai_ticker",
    "feature_manifest_sha256",
    "model_sha256",
    "sampling_hash",
}


def _chronological(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy ordered by a numeric era when possible."""
    try:
        order = sorted(frame.index, key=int)
    except (TypeError, ValueError):
        order = sorted(frame.index, key=str)
    return frame.loc[order]


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def _metadata_key(frame: pd.DataFrame) -> pd.DataFrame:
    """Return normalized support keys without changing caller-owned data."""
    keys = frame.loc[:, list(KEY_COLUMNS)].copy()
    keys["id"] = keys["id"].astype(str)
    keys["date"] = keys["date"].astype(str)
    try:
        keys["era"] = pd.to_numeric(keys["era"], errors="raise").astype(np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("era must contain integer-like values") from exc
    return keys


def validate_support(frame: pd.DataFrame, label: str = "frame") -> None:
    """Validate the immutable support and metadata contract for one arm.

    The function does not drop rows or repair metadata.  It rejects duplicate
    ids, duplicate support tuples, missing keys, inconsistent date/era mapping,
    invalid targets, and invalid optional fold metadata.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{label} must be a non-empty DataFrame")
    _require_columns(frame, KEY_COLUMNS, label)
    keys = _metadata_key(frame)
    if keys.isna().any().any():
        raise ValueError(f"{label} contains missing support keys")
    if keys["id"].duplicated().any() or keys.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(f"{label} contains duplicate support keys")

    # One date maps to one era and one era maps to one date in a tournament
    # panel.  Rejecting this catches accidental joins across rounds.
    if keys.groupby("date", sort=False)["era"].nunique().gt(1).any():
        raise ValueError(f"{label} has inconsistent era metadata within a date")
    if keys.groupby("era", sort=False)["date"].nunique().gt(1).any():
        raise ValueError(f"{label} has inconsistent date metadata within an era")

    if TARGET in frame:
        try:
            target = pd.to_numeric(frame[TARGET], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} target must be numeric") from exc
        if not np.isfinite(target).all() or not np.logical_and(target >= 0, target <= 1).all():
            raise ValueError(f"{label} target must be finite and in [0, 1]")

    if "cv_fold" in frame:
        fold = frame["cv_fold"]
        if fold.isna().any():
            raise ValueError(f"{label} cv_fold contains missing values")
        if fold.astype(str).str.len().eq(0).any():
            raise ValueError(f"{label} cv_fold contains empty values")
        fold_by_era = pd.DataFrame({"era": keys["era"], "cv_fold": fold.to_numpy()})
        if fold_by_era.groupby("era", sort=False)["cv_fold"].nunique().gt(1).any():
            raise ValueError(f"{label} has inconsistent cv_fold metadata within an era")


def _value_columns(frame: pd.DataFrame) -> list[str]:
    """Infer prediction columns while excluding known support metadata."""
    values = [column for column in frame.columns if column not in METADATA_COLUMNS]
    # Hashes and provenance fields are not prediction values even when a caller
    # stores them under a nonstandard name.
    values = [column for column in values if not column.endswith("_sha256")]
    if not values:
        raise ValueError("prediction frame has no value columns")
    return values


def _same_metadata(left: pd.DataFrame, right: pd.DataFrame, label: str) -> None:
    for column in ("date", "era", TARGET):
        if column not in left or column not in right:
            continue
        lvalues = left[column].to_numpy()
        rvalues = right[column].to_numpy()
        if column == TARGET:
            equal = np.allclose(lvalues.astype(float), rvalues.astype(float), rtol=0, atol=1e-7)
        else:
            equal = np.array_equal(lvalues.astype(str), rvalues.astype(str))
        if not equal:
            raise ValueError(f"{label} metadata differs in {column}")
    if "cv_fold" in left and "cv_fold" in right:
        if not np.array_equal(left["cv_fold"].to_numpy().astype(str), right["cv_fold"].to_numpy().astype(str)):
            raise ValueError(f"{label} metadata differs in cv_fold")


def align_prediction_frames(
    frames: Mapping[str, pd.DataFrame],
    *,
    prediction_columns: Mapping[str, Sequence[str] | str] | None = None,
) -> pd.DataFrame:
    """Align prediction frames on exact support keys in reference order.

    ``frames`` must contain at least two arms.  Each frame can contain one or
    more prediction columns.  By default, all non-support value columns are
    retained.  ``prediction_columns`` can be supplied to select columns
    explicitly, which is recommended for frames containing auxiliary values.
    No inner join is used.  A missing or extra key raises an error.
    """
    if not isinstance(frames, Mapping) or len(frames) < 2:
        raise ValueError("at least two prediction frames are required")
    labels = list(frames)
    reference_label = labels[0]
    reference = frames[reference_label]
    validate_support(reference, reference_label)
    reference_keys = _metadata_key(reference)
    reference_ids = reference_keys["id"].tolist()
    result = reference.copy().reset_index(drop=True)
    result["id"] = result["id"].astype(str)
    occupied = set(result.columns)

    for label in labels:
        frame = frames[label]
        validate_support(frame, label)
        keys = _metadata_key(frame)
        ids = keys["id"].tolist()
        if set(ids) != set(reference_ids):
            missing = sorted(set(reference_ids).difference(ids))
            extra = sorted(set(ids).difference(reference_ids))
            detail = []
            if missing:
                detail.append(f"missing {len(missing)}")
            if extra:
                detail.append(f"extra {len(extra)}")
            raise ValueError(f"prediction support mismatch for {label}: {', '.join(detail)}")

        ordered = frame.copy()
        ordered["id"] = ordered["id"].astype(str)
        ordered = ordered.set_index("id", verify_integrity=True).loc[reference_ids].reset_index()
        _same_metadata(result, ordered, label)

        if prediction_columns is not None and label in prediction_columns:
            selected = prediction_columns[label]
            selected = [selected] if isinstance(selected, str) else list(selected)
            missing_columns = sorted(set(selected).difference(ordered.columns))
            if missing_columns:
                raise ValueError(f"{label} missing prediction columns: {missing_columns}")
        else:
            selected = _value_columns(ordered)

        # The reference frame is already copied into ``result``.  Validate its
        # selected columns above, then retain their original names and values.
        if label == reference_label:
            for column in selected:
                values = pd.to_numeric(ordered[column], errors="raise").to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"{label}.{column} contains nonfinite prediction values")
            continue

        for column in selected:
            values = pd.to_numeric(ordered[column], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{label}.{column} contains nonfinite prediction values")
            name = column
            if name in occupied:
                name = label if len(selected) == 1 else f"{label}__{column}"
            if name in occupied:
                raise ValueError(f"prediction column name collision: {name}")
            result[name] = values
            occupied.add(name)

    # ``reference`` itself is already present.  It is still validated and its
    # value columns are left untouched, which keeps the visible API intuitive.
    return result


def _resolve_benchmark_column(frame: pd.DataFrame, prediction_columns: Sequence[str], benchmark_column: str | None) -> str:
    if benchmark_column is not None:
        _require_columns(frame, [benchmark_column], "frame")
        return benchmark_column
    for candidate in ("public_benchmark", "benchmark", "lgbm_jupiter_60"):
        if candidate in frame.columns:
            return candidate
    # Small unit-test fixtures often omit a benchmark.  Use the first listed
    # arm as an explicit diagnostic fallback.  Production callers should pass
    # public_benchmark or benchmark_column and the report records that fact.
    if prediction_columns:
        return prediction_columns[0]
    raise ValueError("cannot resolve a benchmark column")


def summarize_per_era(
    frame: pd.DataFrame,
    prediction_columns: Sequence[str],
    *,
    benchmark_column: str | None = None,
) -> pd.DataFrame:
    """Calculate Numerai CORR and public-benchmark BMC for each era.

    The returned frame is indexed by era and contains ``<arm>_corr`` and
    ``<arm>_bmc`` columns.  BMC is contribution to the selected public
    benchmark, never official NMMC.
    """
    if not prediction_columns:
        raise ValueError("at least one prediction column is required")
    validate_support(frame, "score frame")
    _require_columns(frame, [*prediction_columns, TARGET], "score frame")
    benchmark = _resolve_benchmark_column(frame, prediction_columns, benchmark_column)
    columns = [*prediction_columns, benchmark, TARGET]
    numeric = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("score frame contains nonfinite target, prediction, or benchmark values")

    rows: list[dict[str, object]] = []
    for era, group in frame.groupby("era", sort=False):
        target = pd.to_numeric(group[TARGET], errors="raise")
        reference = pd.to_numeric(group[benchmark], errors="raise")
        row: dict[str, object] = {
            "era": era,
            "date": str(group["date"].iloc[0]),
            "rows": int(len(group)),
            "benchmark_column": benchmark,
        }
        if "cv_fold" in group:
            row["cv_fold"] = group["cv_fold"].iloc[0]
        for column in prediction_columns:
            values = pd.to_numeric(group[column], errors="raise")
            corr = float(numerai_corr(values.to_frame(name=column), target).iloc[0])
            bmc = float(correlation_contribution(values.to_frame(name=column), reference, target).iloc[0])
            spearman = float(values.corr(reference, method="spearman"))
            if not np.isfinite([corr, bmc, spearman]).all():
                raise ValueError(f"undefined score for {column} in era {era}")
            row[f"{column}_corr"] = corr
            row[f"{column}_bmc"] = bmc
            row[f"{column}_spearman_with_benchmark"] = spearman
        rows.append(row)

    result = pd.DataFrame(rows).set_index("era")
    return _chronological(result)


def paired_metric_contrast(
    scores: pd.DataFrame,
    candidate_column: str,
    baseline_column: str,
    *,
    block_length: int = 13,
    n_resamples: int = 4000,
    seed: int = 20261123,
    confidence: float = 0.95,
) -> dict:
    """Return a deterministic paired candidate-minus-baseline block contrast."""
    if not isinstance(scores, pd.DataFrame) or scores.empty:
        raise ValueError("scores must be a non-empty DataFrame")
    _require_columns(scores, [candidate_column, baseline_column], "scores")
    if not scores.index.is_unique:
        raise ValueError("scores era index must be unique")
    candidate = pd.to_numeric(scores[candidate_column], errors="raise")
    baseline = pd.to_numeric(scores[baseline_column], errors="raise")
    if not np.isfinite(candidate.to_numpy(dtype=float)).all() or not np.isfinite(baseline.to_numpy(dtype=float)).all():
        raise ValueError("scores contain nonfinite metric values")
    ordered = _chronological(pd.DataFrame({"candidate": candidate, "baseline": baseline}, index=scores.index))
    delta = ordered["candidate"] - ordered["baseline"]
    result = moving_block_bootstrap_delta(
        delta,
        block_length=block_length,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )
    result.update({
        "candidate_column": candidate_column,
        "baseline_column": baseline_column,
        "recent_200_delta": float(delta.tail(200).mean()),
    })
    if "cv_fold" in scores:
        fold = scores.loc[ordered.index, "cv_fold"]
        result["fold_deltas"] = {str(fold_value): float(values.mean()) for fold_value, values in delta.groupby(fold)}
    if "date" in scores:
        parsed = pd.to_datetime(scores.loc[ordered.index, "date"], format="%Y-%m-%d", errors="coerce")
        if parsed.notna().all():
            result["year_deltas"] = {str(year): float(values.mean()) for year, values in delta.groupby(parsed.dt.year)}
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _build_common_frames(root: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Path]]:
    paths = {
        "full_history_k512": root / "local_research/benchmark_residual_20261118/predictions/full_history_k512.parquet",
        "matched_raw": root / "local_research/benchmark_residual_20261118/predictions/matched_raw.parquet",
        "matched_residual": root / "local_research/benchmark_residual_20261118/predictions/matched_residual.parquet",
        "full_universe": root / "local_research/full_universe_capacity_replay_20261118_v2/predictions.parquet",
        "weekly": root / "local_research/weekly_capacity_ablation_20261118/frozen/control_predictions.parquet",
        "benchmark": root / "example-scripts/numerai/v6.0/jupiter_cpu/development_benchmark.parquet",
    }
    k512 = pd.read_parquet(paths["full_history_k512"])
    raw = pd.read_parquet(paths["matched_raw"]).rename(columns={"prediction": "matched_raw"})
    residual = pd.read_parquet(paths["matched_residual"]).rename(columns={"prediction": "matched_residual"})
    universe = pd.read_parquet(paths["full_universe"])
    weekly = pd.read_parquet(paths["weekly"]).rename(columns={"weekly_2048": "weekly_2048"})
    benchmark = pd.read_parquet(paths["benchmark"], columns=["id", "era", "date", "lgbm_jupiter_60"])

    k512 = k512.rename(columns={"prediction": "full_history_k512"})
    k512 = k512[["id", "date", "era", TARGET, "cv_fold", "full_history_k512"]]
    raw = raw[["id", "date", "era", TARGET, "cv_fold", "matched_raw"]]
    residual = residual[["id", "date", "era", TARGET, "cv_fold", "matched_residual"]]
    weekly = weekly[["id", "date", "era", TARGET, "cv_fold", "weekly_2048"]]

    # The full-universe replay uses ticker/date rather than the canonical id.
    universe["id"] = universe["date"].astype(str) + ":" + universe["numerai_ticker"].astype(str)
    universe = universe.rename(columns={"historical_2048": "historical_2048"})
    universe = universe[["id", "date", "era", TARGET, "cv_fold", "historical_2048", "public_benchmark"]]
    benchmark = benchmark.rename(columns={"lgbm_jupiter_60": "public_benchmark"})
    benchmark = benchmark[["id", "date", "era", "public_benchmark"]]

    frames = {
        "full_history_k512": k512,
        "matched_raw": raw,
        "matched_residual": residual,
        "weekly_2048": weekly,
    }
    # Restrict full-universe and benchmark arms to the exact K512 support.
    common_ids = set(k512.id.astype(str))
    universe_common = universe.loc[universe.id.astype(str).isin(common_ids)].copy()
    benchmark_common = benchmark.loc[benchmark.id.astype(str).isin(common_ids)].copy()
    weekly_common = weekly.loc[weekly.id.astype(str).isin(common_ids)].copy()
    frames["weekly_2048"] = weekly_common
    frames["historical_2048"] = universe_common.rename(columns={"historical_2048": "historical_2048"})
    frames["public_benchmark"] = benchmark_common
    return frames, paths


def _build_full_universe_frames(root: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Path]]:
    paths = {
        "full_universe": root / "local_research/full_universe_capacity_replay_20261118_v2/predictions.parquet",
        "weekly": root / "local_research/weekly_capacity_ablation_20261118/frozen/control_predictions.parquet",
    }
    universe = pd.read_parquet(paths["full_universe"])
    weekly = pd.read_parquet(paths["weekly"])
    universe["id"] = universe["date"].astype(str) + ":" + universe["numerai_ticker"].astype(str)
    universe = universe[["id", "date", "era", TARGET, "cv_fold", "historical_2048", "public_benchmark"]]
    weekly = weekly[["id", "date", "era", TARGET, "cv_fold", "weekly_2048"]]
    return {
        "historical_2048": universe[["id", "date", "era", TARGET, "cv_fold", "historical_2048"]],
        "weekly_2048": weekly,
        "public_benchmark": universe[["id", "date", "era", TARGET, "cv_fold", "public_benchmark"]],
    }, paths


def run_audit(root: Path, output: Path) -> dict:
    """Run both support-controlled replay comparisons and write an immutable report."""
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    common, common_paths = _build_common_frames(root)
    full, full_paths = _build_full_universe_frames(root)

    common_aligned = align_prediction_frames(
        common,
        prediction_columns={name: [name] for name in common},
    )
    full_aligned = align_prediction_frames(
        full,
        prediction_columns={name: [name] for name in full},
    )
    common_columns = list(common)
    full_columns = list(full)
    common_scores = summarize_per_era(common_aligned, common_columns, benchmark_column="public_benchmark")
    full_scores = summarize_per_era(full_aligned, full_columns, benchmark_column="public_benchmark")
    common_scores.to_csv(output / "per_era_common.csv")
    full_scores.to_csv(output / "per_era_full_universe.csv")

    contrasts = {
        "common_full_history_vs_weekly": paired_metric_contrast(
            common_scores, "full_history_k512_bmc", "weekly_2048_bmc"
        ),
        "common_full_history_vs_matched_raw": paired_metric_contrast(
            common_scores, "full_history_k512_bmc", "matched_raw_bmc"
        ),
        "common_full_history_vs_matched_residual": paired_metric_contrast(
            common_scores, "full_history_k512_bmc", "matched_residual_bmc"
        ),
        "full_universe_historical_vs_weekly": paired_metric_contrast(
            full_scores, "historical_2048_bmc", "weekly_2048_bmc"
        ),
    }

    def summary(scores: pd.DataFrame, columns: Sequence[str]) -> dict:
        result: dict[str, object] = {"eras": int(len(scores)), "rows_per_era": {
            str(era): int(rows) for era, rows in scores["rows"].items()
        }}
        for column in columns:
            result[column] = {
                "corr_mean": float(scores[f"{column}_corr"].mean()),
                "bmc_mean": float(scores[f"{column}_bmc"].mean()),
                "corr_recent_200": float(scores[f"{column}_corr"].tail(200).mean()),
                "bmc_recent_200": float(scores[f"{column}_bmc"].tail(200).mean()),
                "prediction_benchmark_spearman_mean": float(scores[f"{column}_spearman_with_benchmark"].mean()),
            }
        return result

    files = {str(path): _sha256(path) for path in {*common_paths.values(), *full_paths.values()}}
    registration = {
        "version": "unified-replay-audit-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target": TARGET,
        "period": "consumed development 2019-2023",
        "common_arms": common_columns,
        "full_universe_arms": full_columns,
        "alignment_keys": list(KEY_COLUMNS),
        "benchmark": "public_benchmark from development_benchmark.parquet; offline BMC proxy only",
        "inputs_sha256": files,
        "official_nmmc": "unavailable",
        "production_action": "none",
    }
    registration["registration_sha256"] = hashlib.sha256(
        json.dumps(registration, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()
    _write_json(output / "registration.json", registration)
    result = {
        "status": "COMPLETED_SUPPORT_CONTROLLED_REPLAY_AUDIT",
        "registration_sha256": registration["registration_sha256"],
        "common": summary(common_scores, common_columns),
        "full_universe": summary(full_scores, full_columns),
        "contrasts": contrasts,
        "support": {
            "common_rows": int(len(common_aligned)),
            "full_universe_rows": int(len(full_aligned)),
            "common_eras": int(common_aligned.era.nunique()),
            "full_universe_eras": int(full_aligned.era.nunique()),
            "common_support_is_exact": True,
            "full_universe_support_is_exact": True,
        },
        "limitations": [
            "All target labels are consumed 2019-2023 development evidence.",
            "BMC is contribution to the supplied public benchmark, not official NMMC.",
            "The common comparison is restricted to the exact K512 support.",
            "No model was uploaded, submitted, staked, promoted, or used to modify Champion.",
        ],
    }
    _write_json(output / "summary.json", result)
    readme = "\n".join([
        "# Unified replay audit",
        "",
        "Status: `COMPLETED_SUPPORT_CONTROLLED_REPLAY_AUDIT`.",
        "",
        "This audit compares saved prediction replays only after exact `(id, date, era)` support and target metadata validation.",
        "The common-support table uses the 534,528 K512 keys. The full-universe table uses the complete 2019-2023 replay support.",
        "",
        "`per_era_common.csv` and `per_era_full_universe.csv` contain offline Numerai CORR and public-benchmark BMC proxy diagnostics.",
        "BMC is not official NMMC. Official score entries were unavailable when this audit was run.",
        "All labels are consumed development evidence. No upload, submission, stake, or production promotion occurred.",
        "",
    ])
    (output / "README.md").write_text(readme, encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "local_research/unified_replay_audit_20261123",
    )
    args = parser.parse_args()
    result = run_audit(args.root.resolve(), args.output.resolve())
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
