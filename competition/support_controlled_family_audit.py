"""Support-controlled comparison across different Alpha feature families.

Longer lookbacks and different transformations can produce different finite
feature support.  This read-only audit takes the exact intersection of finite
support for each candidate family before scoring every prediction on the same
rows.  It is intended for fair diagnostics such as a 52-week history-rank
versus 52-week trailing-slope comparison.

The audit uses the public benchmark contribution proxy only.  It does not
claim official NMMC, select an Alpha, change a registry state, upload a model,
submit predictions, stake NMR, or modify the hosted Champion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from competition.scoring import max_drawdown, moving_block_bootstrap_delta, per_era_scores


TARGET = "target_jupiter_60"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(base: int, *parts: str) -> int:
    """Derive a reproducible bounded seed independent of CLI argument order."""
    payload = "|".join((str(int(base)), *(str(part) for part in parts))).encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    return (int(base) + offset) % (2**32 - 1)


def _prediction_id(frame: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(frame["date"], utc=True, errors="raise").dt.strftime("%Y-%m-%d")
    return dates + ":" + frame["numerai_ticker"].astype(str)


def _resolve_tile_path(manifest_path: Path, value: str | Path) -> Path:
    path = Path(value)
    candidates = [path]
    if not path.is_absolute():
        candidates.extend((manifest_path.parent / path, manifest_path.parent / path.name))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"tile referenced by {manifest_path} is missing: {value}")


def _feature_columns(tile: Mapping[str, Any], horizon: int, suffix: str) -> list[str]:
    features = [str(value) for value in tile.get("features", [])]
    if not features:
        raise ValueError("tile has no feature list")
    return [f"{feature}{suffix.format(horizon=int(horizon))}" for feature in features]


def build_transform_support(
    manifest_path: str | Path,
    *,
    horizon: int,
    suffix: str,
    require_all_features: bool = True,
) -> tuple[pd.Series, dict[str, Any]]:
    """Return finite `(date, ticker)` support for one generated family.

    All generated columns in every tile are checked by default.  This is
    stricter than checking one representative column and prevents a feature
    block with a partial missing mask from silently widening the support.
    """
    manifest_path = Path(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise ValueError(f"transform tile manifest is not complete: {manifest_path}")
    tiles = list(payload.get("tiles", []))
    if not tiles:
        raise ValueError(f"transform tile manifest contains no tiles: {manifest_path}")

    reference_keys: pd.DataFrame | None = None
    finite_rows: np.ndarray | None = None
    total_cells = 0
    finite_cells = 0
    feature_count = 0
    tile_metadata: list[dict[str, Any]] = []

    for tile in tiles:
        path = _resolve_tile_path(manifest_path, str(tile["path"]))
        columns = _feature_columns(tile, horizon, suffix)
        parquet = pq.ParquetFile(path)
        missing = sorted(set(columns).difference(parquet.schema.names))
        if missing:
            raise ValueError(f"tile {path} is missing generated columns: {missing[:5]}")
        frame = pd.read_parquet(path, columns=["numerai_ticker", "date", *columns])
        keys = frame[["numerai_ticker", "date"]].copy()
        keys["date"] = pd.to_datetime(keys["date"], utc=True, errors="raise")
        if keys.duplicated().any():
            raise ValueError(f"tile contains duplicate ticker/date keys: {path}")
        if reference_keys is None:
            reference_keys = keys.reset_index(drop=True)
            finite_rows = np.ones(len(frame), dtype=bool)
        elif not keys.reset_index(drop=True).equals(reference_keys):
            raise ValueError(f"tile support key order differs: {path}")
        values = frame[columns].to_numpy(dtype=np.float64)
        mask = np.isfinite(values)
        finite_rows &= mask.all(axis=1) if require_all_features else mask.any(axis=1)
        total_cells += int(mask.size)
        finite_cells += int(mask.sum())
        feature_count += len(columns)
        tile_metadata.append({
            "path": str(path),
            "sha256": _sha256(path),
            "feature_count": len(columns),
            "rows": len(frame),
            "cell_coverage": float(mask.mean()) if mask.size else 0.0,
            "rows_with_all_finite_fraction": float(mask.all(axis=1).mean()) if len(mask) else 0.0,
        })

    assert reference_keys is not None and finite_rows is not None
    ids = _prediction_id(reference_keys)
    support = pd.Series(finite_rows, index=ids, name="finite_support").sort_index()
    metadata = {
        "manifest": {"path": str(manifest_path), "sha256": _sha256(manifest_path)},
        "horizon_weeks": int(horizon),
        "suffix": suffix,
        "require_all_features": bool(require_all_features),
        "rows": int(len(reference_keys)),
        "feature_count": int(feature_count),
        "finite_rows": int(finite_rows.sum()),
        "finite_row_fraction": float(finite_rows.mean()) if len(finite_rows) else 0.0,
        "finite_cell_fraction": float(finite_cells / total_cells) if total_cells else 0.0,
        "tiles": tile_metadata,
    }
    return support, metadata


def _load_prediction(path: str | Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    required = {"id", "era", TARGET, "prediction"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"prediction file is missing columns {missing}: {path}")
    if frame["id"].duplicated().any():
        raise ValueError(f"prediction file has duplicate ids: {path}")
    return frame


def _prediction_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame[["id", "era"]]
        .astype({"id": "string", "era": "string"})
        .sort_values(["era", "id"], kind="mergesort")
        .reset_index(drop=True)
    )


def _fold_metrics(scores: pd.DataFrame) -> dict[str, Any]:
    if "cv_fold" not in scores:
        return {}
    return {
        str(fold): {
            "eras": int(len(group)),
            "corr_mean": float(group["corr"].mean()),
            "bmc_mean": float(group["bmc"].mean()),
        }
        for fold, group in scores.groupby("cv_fold", sort=False)
    }


def run_audit(
    *,
    raw_prediction_path: str | Path,
    candidate_prediction_paths: Mapping[str, str | Path],
    candidate_supports: Mapping[str, pd.Series],
    support_metadata: Mapping[str, Mapping[str, Any]],
    benchmark_path: str | Path,
    primary_comparison: tuple[str, str] | None = None,
    block_length: int = 13,
    bootstrap_resamples: int = 2000,
    seed: int = 20261108,
) -> dict[str, Any]:
    """Evaluate raw and family candidates on one exact support intersection."""
    if not candidate_prediction_paths:
        raise ValueError("at least one candidate prediction is required")
    unknown_support = sorted(set(candidate_prediction_paths).difference(candidate_supports))
    if unknown_support:
        raise ValueError(f"missing support for candidates: {unknown_support}")
    if primary_comparison is None and len(candidate_prediction_paths) >= 2:
        primary_comparison = tuple(sorted(candidate_prediction_paths)[:2])
    if primary_comparison is not None and (
        len(primary_comparison) != 2
        or primary_comparison[0] == primary_comparison[1]
        or any(name not in candidate_prediction_paths for name in primary_comparison)
    ):
        raise ValueError("primary_comparison must name two distinct registered candidates")
    raw = _load_prediction(raw_prediction_path)
    candidates = {name: _load_prediction(path) for name, path in candidate_prediction_paths.items()}
    raw_keys = _prediction_keys(raw)
    for name, frame in candidates.items():
        if not _prediction_keys(frame).equals(raw_keys):
            raise ValueError(f"{name} does not have exact raw-control id/era support")
    common_ids = set(raw["id"].astype(str))
    finite_oof_ids: dict[str, set[str]] = {}
    for name, support in candidate_supports.items():
        finite_ids = set(support.index[support.to_numpy(dtype=bool)].astype(str))
        finite_oof_ids[name] = set(raw["id"].astype(str)) & finite_ids
        common_ids &= finite_oof_ids[name]
    if not common_ids:
        raise ValueError("candidate support intersection is empty")
    benchmark = pd.read_parquet(benchmark_path)
    prediction_paths = {"raw_control": str(raw_prediction_path), **{name: str(path) for name, path in candidate_prediction_paths.items()}}
    support_sets = {
        name: {
            "finite_oof_rows": int(len(ids)),
            "finite_oof_fraction": float(len(ids) / len(raw)) if len(raw) else 0.0,
            "only_candidate_finite_vs_other": int(len(ids - set.intersection(*(finite_oof_ids[other] for other in finite_oof_ids if other != name))))
            if len(finite_oof_ids) > 1 else 0,
        }
        for name, ids in finite_oof_ids.items()
    }

    def evaluate_cohort(cohort_ids: set[str], *, cohort_seed: int) -> dict[str, Any]:
        cohort_raw = raw[raw["id"].astype(str).isin(cohort_ids)].copy()
        baseline_scores = per_era_scores(cohort_raw, benchmark)
        frames: dict[str, pd.DataFrame] = {"raw_control": cohort_raw, **{
            name: frame[frame["id"].astype(str).isin(cohort_ids)].copy()
            for name, frame in candidates.items()
        }}
        score_store: dict[str, pd.DataFrame] = {"raw_control": baseline_scores}
        rows: list[dict[str, Any]] = []
        for name, frame in frames.items():
            scores = baseline_scores if name == "raw_control" else per_era_scores(frame, benchmark)
            score_store[name] = scores
            if not scores.index.equals(baseline_scores.index):
                raise ValueError(f"{name} has different era support inside evaluation cohort")
            if name == "raw_control":
                delta = {"mean_delta": 0.0, "interval": [0.0, 0.0], "bootstrap_positive_fraction": 0.0}
                candidate_seed = None
            else:
                candidate_seed = _stable_seed(int(cohort_seed), "candidate", name)
                delta = moving_block_bootstrap_delta(
                    scores["bmc"], baseline_scores["bmc"],
                    block_length=min(int(block_length), len(scores)),
                    n_resamples=int(bootstrap_resamples),
                    seed=candidate_seed,
                )
            rows.append({
                "candidate": name,
                "support_rows": int(len(frame)),
                "support_eras": int(len(scores)),
                "corr_mean": float(scores["corr"].mean()),
                "bmc_mean": float(scores["bmc"].mean()),
                "bmc_last_200_mean": float(scores["bmc"].tail(200).mean()),
                "avg_corr_with_benchmark": float(scores["spearman_with_benchmark"].mean()),
                "paired_bmc_delta_vs_raw": float(delta["mean_delta"]),
                "paired_bmc_delta_interval": [float(value) for value in delta["interval"]],
                "paired_bmc_delta_positive_fraction": float(delta["bootstrap_positive_fraction"]),
                "paired_bootstrap_seed": candidate_seed,
                "paired_bootstrap_resamples": int(bootstrap_resamples),
                "paired_bootstrap_block_length": int(block_length),
                "bmc_max_drawdown": float(max_drawdown(scores["bmc"])),
                "prediction_sha256": _sha256(Path(prediction_paths[name])),
                "prediction_path": prediction_paths[name],
                "per_fold": _fold_metrics(scores),
            })

        pairwise: list[dict[str, Any]] = []
        names = sorted(candidate_prediction_paths)
        for left_index, left in enumerate(names):
            for right in names[left_index + 1:]:
                if primary_comparison is not None and {left, right} == set(primary_comparison):
                    left, right = primary_comparison
                left_scores = score_store[left]["bmc"]
                right_scores = score_store[right]["bmc"]
                delta = moving_block_bootstrap_delta(
                    left_scores, right_scores,
                    block_length=min(int(block_length), len(left_scores)),
                    n_resamples=int(bootstrap_resamples),
                    seed=_stable_seed(int(cohort_seed), "pair", *sorted((left, right))),
                )
                pairwise.append({
                    "left": left,
                    "right": right,
                    "mean_bmc_delta_left_minus_right": float(delta["mean_delta"]),
                    "interval": [float(value) for value in delta["interval"]],
                    "bootstrap_positive_fraction": float(delta["bootstrap_positive_fraction"]),
                    "bootstrap_seed": _stable_seed(int(cohort_seed), "pair", *sorted((left, right))),
                    "bootstrap_resamples": int(bootstrap_resamples),
                })
        return {
            "support_rows": int(len(cohort_ids)),
            "support_eras": int(len(baseline_scores)),
            "rows": rows,
            "pairwise": pairwise,
        }

    common_cohort = evaluate_cohort(common_ids, cohort_seed=int(seed))
    full_oof_cohort = evaluate_cohort(set(raw["id"].astype(str)), cohort_seed=int(seed) + 10_000)

    return {
        "version": "support-controlled-family-audit-v1",
        "created_utc": _utc_now(),
        "target": TARGET,
        "raw_control": {"path": str(raw_prediction_path), "sha256": _sha256(Path(raw_prediction_path))},
        "benchmark": {"path": str(benchmark_path), "sha256": _sha256(Path(benchmark_path))},
        "candidates": prediction_paths,
        "support": {
            "common_rows": int(len(common_ids)),
            "common_eras": common_cohort["support_eras"],
            "common_support_is_intersection": True,
            "raw_oof_rows": int(len(raw)),
            "raw_oof_eras": int(raw["era"].nunique()),
            "candidate_finite_oof": support_sets,
            "candidate_masks_identical_on_oof": len({frozenset(ids) for ids in finite_oof_ids.values()}) == 1,
            "candidate_metadata": {name: dict(value) for name, value in support_metadata.items()},
        },
        "primary_comparison": None if primary_comparison is None else {
            "left": primary_comparison[0],
            "right": primary_comparison[1],
            "metric": "paired per-era BMC proxy difference on common finite transform support",
        },
        "bootstrap": {
            "block_length_eras": int(block_length),
            "resamples": int(bootstrap_resamples),
            "base_seed": int(seed),
            "cohort_seed_offsets": {
                "common_finite_transform_support": 0,
                "complete_oof_prediction_support": 10000,
            },
            "named_seed_derivation": "(cohort seed + first 4 bytes of SHA-256 over base|label|stable candidate names) modulo 2^32-1",
            "confidence": 0.95,
        },
        "rows": common_cohort["rows"],
        "pairwise": common_cohort["pairwise"],
        "cohorts": {
            "common_finite_transform_support": common_cohort,
            "complete_oof_prediction_support": full_oof_cohort,
        },
        "evidence_scope": "consumed 2019-2023 development diagnostic",
        "metric_policy": "offline CORR and BMC proxy; BMC/NBMC is not official NMMC",
        "selection_status": "diagnostic_only_no_production_promotion",
        "governance": {
            "selection_eligible": False,
            "automatic_upload": False,
            "automatic_submission": False,
            "automatic_staking": False,
            "champion_modified": False,
        },
    }


def render_report(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Support-Controlled Alpha Family Audit",
        "",
        "This read-only diagnostic evaluates raw control and multiple feature families on the exact intersection of finite `(date, ticker)` support. It controls coverage differences but uses consumed development data; BMC proxy is not official NMMC.",
        "",
        f"- Target: `{payload['target']}`.",
        f"- Common support: `{payload['support']['common_rows']:,}` rows / `{payload['support']['common_eras']}` eras.",
        "- Production state: unchanged; no upload, submission, stake or Champion mutation.",
        "",
        "| Candidate | Rows | Eras | CORR | BMC proxy | Last 200 BMC | Avg corr vs benchmark | Delta vs raw | 95% paired interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    primary_rows = payload["cohorts"]["common_finite_transform_support"]["rows"]
    for row in primary_rows:
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        lines.append(
            f"| `{row['candidate']}` | {row['support_rows']:,} | {row['support_eras']} | "
            f"{row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | "
            f"{row['avg_corr_with_benchmark']:.6f} | {row['paired_bmc_delta_vs_raw']:+.6f} | {interval} |"
        )
    raw_folds = next(row for row in primary_rows if row["candidate"] == "raw_control")["per_fold"]
    lines += [
        "",
        "## Fold Stability on Common Support",
        "",
        "| Candidate | Fold | Eras | CORR | BMC proxy | Delta vs raw |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in primary_rows:
        if row["candidate"] == "raw_control":
            continue
        for fold, values in row["per_fold"].items():
            delta = values["bmc_mean"] - raw_folds[fold]["bmc_mean"]
            lines.append(
                f"| `{row['candidate']}` | {fold} | {values['eras']} | "
                f"{values['corr_mean']:.6f} | {values['bmc_mean']:.6f} | {delta:+.6f} |"
            )
    primary_pairwise = payload["cohorts"]["common_finite_transform_support"]["pairwise"]
    if primary_pairwise:
        lines += ["", "## Pairwise Family Comparison", "", "| Left | Right | Delta (left - right) | 95% interval |", "|---|---|---:|---|"]
        for row in primary_pairwise:
            interval = "[" + ", ".join(f"{value:.6f}" for value in row["interval"]) + "]"
            lines.append(f"| `{row['left']}` | `{row['right']}` | {row['mean_bmc_delta_left_minus_right']:+.6f} | {interval} |")
        primary = payload.get("primary_comparison")
        if primary is not None:
            pair = next(
                (row for row in primary_pairwise if row["left"] == primary["left"] and row["right"] == primary["right"]),
                None,
            )
            if pair is not None:
                lines += [
                    "",
                    f"Pre-registered primary direction `{primary['left']} - {primary['right']}`: "
                    f"`{pair['mean_bmc_delta_left_minus_right']:+.6f}`; 95% block interval "
                    f"`[{pair['interval'][0]:.6f}, {pair['interval'][1]:.6f}]`.",
                    "Secondary candidate-versus-raw intervals are descriptive and were not multiplicity-adjusted.",
                ]
    lines += [
        "",
        "## Complete OOF Support Sensitivity",
        "",
        "| Candidate | Rows | Eras | CORR | BMC proxy | Last 200 BMC | Avg corr vs benchmark | Delta vs raw | 95% paired interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["cohorts"]["complete_oof_prediction_support"]["rows"]:
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        lines.append(
            f"| `{row['candidate']}` | {row['support_rows']:,} | {row['support_eras']} | "
            f"{row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_mean']:.6f} | "
            f"{row['avg_corr_with_benchmark']:.6f} | {row['paired_bmc_delta_vs_raw']:+.6f} | {interval} |"
        )
    lines += [
        "",
        "## Support",
        "",
    ]
    for name, metadata in payload["support"]["candidate_metadata"].items():
        lines.append(
            f"- `{name}`: {metadata['finite_rows']:,}/{metadata['rows']:,} rows finite "
            f"({metadata['finite_row_fraction']:.2%}); {metadata['feature_count']} generated cells."
        )
    lines.append(
        f"- OOF prediction support: {payload['support']['raw_oof_rows']:,} rows / "
        f"{payload['support']['raw_oof_eras']} eras; candidate prediction key sets are exact."
    )
    bootstrap = payload["bootstrap"]
    lines.append(
        f"- Bootstrap: {bootstrap['resamples']:,} resamples, {bootstrap['block_length_eras']}-era blocks, "
        f"base seed `{bootstrap['base_seed']}`, 95% intervals."
    )
    lines += [
        "",
        "## Decision",
        "",
        "This is a support-control diagnostic only. A positive interval would still require fresh mature prospective evidence, exact official scoring context and explicit production review. No candidate is validated, promoted, uploaded, submitted or staked.",
    ]
    return "\n".join(lines) + "\n"


def _parse_candidate(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError("candidate must use NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise ValueError("candidate name and path cannot be empty")
    return name, Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True, help="NAME=PREDICTION_PATH")
    parser.add_argument("--support", action="append", required=True, help="NAME=MANIFEST_PATH|HORIZON|SUFFIX")
    parser.add_argument("--primary-comparison", help="LEFT=RIGHT candidate names")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    candidate_paths = dict(_parse_candidate(value) for value in args.candidate)
    support_specs: dict[str, tuple[Path, int, str]] = {}
    for value in args.support:
        if "=" not in value or "|" not in value.split("=", 1)[1]:
            parser.error("support must use NAME=MANIFEST_PATH|HORIZON|SUFFIX")
        name, spec = value.split("=", 1)
        manifest, horizon, suffix = spec.split("|", 2)
        support_specs[name] = (Path(manifest), int(horizon), suffix)
    if set(candidate_paths) != set(support_specs):
        parser.error("candidate and support names must match exactly")
    supports: dict[str, pd.Series] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for name, (manifest, horizon, suffix) in support_specs.items():
        supports[name], metadata[name] = build_transform_support(manifest, horizon=horizon, suffix=suffix)
    payload = run_audit(
        raw_prediction_path=args.raw,
        candidate_prediction_paths=candidate_paths,
        candidate_supports=supports,
        support_metadata=metadata,
        benchmark_path=args.benchmark,
        primary_comparison=tuple(args.primary_comparison.split("=", 1)) if args.primary_comparison else None,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown = args.markdown or args.output.with_suffix(".md")
    markdown.write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "markdown": str(markdown), "common_rows": payload["support"]["common_rows"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
