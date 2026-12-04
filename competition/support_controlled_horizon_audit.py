"""Support-controlled comparison for multi-horizon Unity candidates.

Longer lookbacks naturally have more missing values.  Comparing their OOF
scores on the candidate's own support can therefore mix predictive value with
coverage selection.  This read-only audit builds one shared finite-support
cohort for the requested horizons, evaluates every candidate on that cohort,
and reports paired BMC proxy deltas against the raw control.

The audit is deliberately offline: BMC is not official NMMC, the development
period is not a fresh holdout, and no registry lifecycle or production state
is changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from competition.scoring import moving_block_bootstrap_delta, per_era_scores


TARGET = "target_jupiter_60"
DEFAULT_TILE_MANIFEST = Path(
    "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/rank_tiles/manifest.json"
)
DEFAULT_BENCHMARK = Path(
    "example-scripts/numerai/v6.0/jupiter_cpu/development_benchmark.parquet"
)
DEFAULT_PREDICTIONS = Path(
    "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/predictions"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prediction_id(frame: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(frame["date"], utc=True, errors="raise").dt.strftime("%Y-%m-%d")
    return dates + ":" + frame["numerai_ticker"].astype(str)


def _tile_support(tile: Mapping[str, Any], horizon: int, *, manifest_path: Path) -> pd.DataFrame:
    """Read one representative rank column from a tile."""
    import pyarrow.parquet as pq

    raw_path = Path(str(tile["path"]))
    candidates = [raw_path]
    if not raw_path.is_absolute():
        # Manifests written from the repository root contain root-relative
        # paths, while portable test/archival manifests often contain only a
        # tile filename.  Resolve both forms without changing the manifest.
        candidates.append(manifest_path.parent / raw_path.name)
    path = next((candidate for candidate in candidates if candidate.is_file()), candidates[-1])
    features = [str(value) for value in tile.get("features", [])]
    if not features:
        raise ValueError(f"tile has no feature list: {path}")
    column = f"{features[0]}__hist_rank_{int(horizon)}w"
    parquet = pq.ParquetFile(path)
    if column not in parquet.schema.names:
        raise ValueError(f"tile is missing rank column {column}: {path}")
    frame = parquet.read(columns=["numerai_ticker", "date", column]).to_pandas()
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="raise")
    frame["id"] = _prediction_id(frame)
    frame["_finite"] = np.isfinite(frame[column].to_numpy(dtype=float))
    return frame[["id", "_finite"]]


def build_horizon_support(
    manifest_path: str | Path,
    horizons: Sequence[int],
) -> dict[int, pd.Series]:
    """Build and verify finite `(date, ticker)` support for each horizon.

    Every feature block is checked against the first block.  Unity's current
    rank materialization has a common warmup mask, but this explicit check
    prevents silently treating one representative feature as the whole block.
    """
    manifest_path = Path(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise ValueError("rank tile manifest must be complete")
    tiles = list(payload.get("tiles", []))
    if not tiles:
        raise ValueError("rank tile manifest contains no tiles")
    result: dict[int, pd.Series] = {}
    for horizon in dict.fromkeys(int(value) for value in horizons):
        reference: pd.Series | None = None
        for tile in tiles:
            current = _tile_support(tile, horizon, manifest_path=manifest_path).set_index("id")["_finite"].sort_index()
            if reference is None:
                reference = current
            else:
                if not current.index.equals(reference.index):
                    raise ValueError(f"tile support keys differ for {horizon}w")
                if not current.equals(reference):
                    raise ValueError(
                        f"finite rank support differs across feature blocks for {horizon}w"
                    )
        assert reference is not None
        result[horizon] = reference
    return result


def _load_prediction(path: str | Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    required = {"id", "era", TARGET, "prediction"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"prediction file is missing columns: {missing}")
    if frame["id"].duplicated().any():
        raise ValueError(f"prediction file has duplicate ids: {path}")
    return frame


def run_audit(
    *,
    manifest_path: str | Path,
    prediction_paths: Mapping[str, str | Path],
    benchmark_path: str | Path,
    horizons: Sequence[int] = (26, 104),
    block_length: int = 13,
    bootstrap_resamples: int = 2000,
    seed: int = 20261108,
) -> dict[str, Any]:
    """Evaluate candidates on one identical finite-support cohort."""
    if "raw_control" not in prediction_paths:
        raise ValueError("prediction_paths must contain raw_control")
    horizons = tuple(dict.fromkeys(int(value) for value in horizons))
    if not horizons or any(value < 1 for value in horizons):
        raise ValueError("horizons must contain positive integers")
    supports = build_horizon_support(manifest_path, horizons)
    predictions = {name: _load_prediction(path) for name, path in prediction_paths.items()}
    common_ids = set(predictions["raw_control"]["id"].astype(str))
    for horizon in horizons:
        finite_ids = set(supports[horizon].index[supports[horizon].to_numpy()])
        common_ids &= finite_ids
    if not common_ids:
        raise ValueError("common finite support is empty")
    benchmark = pd.read_parquet(benchmark_path)
    baseline = predictions["raw_control"]
    baseline_subset = baseline[baseline["id"].astype(str).isin(common_ids)].copy()
    baseline_scores = per_era_scores(baseline_subset, benchmark)

    rows: list[dict[str, Any]] = []
    for index, (name, frame) in enumerate(predictions.items()):
        subset = frame[frame["id"].astype(str).isin(common_ids)].copy()
        scores = per_era_scores(subset, benchmark)
        delta = moving_block_bootstrap_delta(
            scores["bmc"],
            baseline_scores["bmc"],
            # Small synthetic fixtures may have fewer eras than the default
            # 13-era block.  The production run keeps the requested block;
            # the bounded test path uses the largest valid block instead of
            # weakening the scoring function's input checks.
            block_length=min(int(block_length), len(scores)),
            n_resamples=bootstrap_resamples,
            seed=seed + index,
        ) if name != "raw_control" else {
            "mean_delta": 0.0,
            "interval": [0.0, 0.0],
            "bootstrap_positive_fraction": 0.0,
        }
        rows.append({
            "candidate": name,
            "support_rows": int(len(subset)),
            "support_eras": int(len(scores)),
            "corr_mean": float(scores["corr"].mean()),
            "bmc_mean": float(scores["bmc"].mean()),
            "bmc_last_200_mean": float(scores["bmc"].tail(200).mean()),
            "paired_bmc_delta_vs_raw": float(delta["mean_delta"]),
            "paired_bmc_delta_interval": [float(value) for value in delta["interval"]],
            "paired_bmc_delta_positive_fraction": float(delta["bootstrap_positive_fraction"]),
            "prediction_path": str(prediction_paths[name]),
            "prediction_sha256": _sha256(Path(prediction_paths[name])),
            "per_fold": {
                str(fold): {
                    "eras": int(len(group)),
                    "bmc_mean": float(group["bmc"].mean()),
                    "corr_mean": float(group["corr"].mean()),
                }
                for fold, group in scores.groupby("cv_fold", sort=False)
            } if "cv_fold" in scores else {},
        })
    support_counts = {
        str(horizon): int(supports[horizon].sum()) for horizon in horizons
    }
    return {
        "version": "support-controlled-horizon-audit-v1",
        "created_utc": _utc_now(),
        "target": TARGET,
        "horizons_weeks": list(horizons),
        "manifest": {"path": str(manifest_path), "sha256": _sha256(Path(manifest_path))},
        "benchmark": {"path": str(benchmark_path), "sha256": _sha256(Path(benchmark_path))},
        "support": {
            "finite_rows_by_horizon": support_counts,
            "common_rows": int(len(common_ids)),
            "common_support_is_intersection": True,
        },
        "rows": rows,
        "evidence_scope": "consumed 2019-2023 development diagnostic",
        "metric_policy": "offline CORR and BMC proxy; BMC/NBMC is not official NMMC",
        "selection_status": "diagnostic_only_no_production_promotion",
        "governance": {
            "selection_eligible": False,
            "automatic_upload": False,
            "automatic_submission": False,
            "automatic_staking": False,
        },
    }


def render_report(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Support-Controlled Multi-Horizon Audit",
        "",
        "This read-only diagnostic evaluates the requested horizons on the exact intersection of finite rank support. It controls a coverage difference; it does not make consumed development data independent and it does not turn BMC proxy into official NMMC.",
        "",
        f"- Target: `{payload['target']}`.",
        f"- Common finite support: `{payload['support']['common_rows']:,}` rows.",
        f"- Horizons: `{', '.join(str(value) + 'w' for value in payload['horizons_weeks'])}`.",
        "",
        "| Candidate | Rows | Eras | CORR | BMC proxy | Delta vs raw | 95% paired interval |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        interval = "[" + ", ".join(f"{value:.6f}" for value in row["paired_bmc_delta_interval"]) + "]"
        lines.append(
            f"| `{row['candidate']}` | {row['support_rows']:,} | {row['support_eras']} | "
            f"{row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | "
            f"{row['paired_bmc_delta_vs_raw']:+.6f} | {interval} |"
        )
    lines += [
        "",
        "## Coverage",
        "",
    ]
    for horizon, count in payload["support"]["finite_rows_by_horizon"].items():
        lines.append(f"- `{horizon}w` finite rank rows before intersection: `{count:,}`.")
    lines += [
        "",
        "## Decision",
        "",
        "The report is a support-control diagnostic only. A positive paired interval would still require fresh mature prospective evidence, official scoring and explicit production review. No Champion, model ID, upload, submission or stake was changed.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_TILE_MANIFEST)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--raw", type=Path, default=DEFAULT_PREDICTIONS / "raw_control.parquet")
    parser.add_argument("--candidate", action="append", required=True, help="NAME=PATH")
    parser.add_argument("--horizons", nargs="+", type=int, default=[26, 104])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    paths: dict[str, Path] = {"raw_control": args.raw}
    for value in args.candidate:
        if "=" not in value:
            parser.error("--candidate must use NAME=PATH")
        name, path = value.split("=", 1)
        paths[name] = Path(path)
    payload = run_audit(
        manifest_path=args.manifest,
        prediction_paths=paths,
        benchmark_path=args.benchmark,
        horizons=args.horizons,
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
