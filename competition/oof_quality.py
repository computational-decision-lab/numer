"""Read-only quality and diversity audit for audited OOF prediction stores.

The audit checks that model predictions are comparable before any stacking
decision: same target contract, same mature date/security support, compatible
folds and snapshots, finite predictions, per-date predictive diagnostics and
pairwise prediction similarity.  BMC remains an offline benchmark proxy; this
module never labels it official NMMC and never chooses ensemble weights.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from competition.oof_store import (
    OOF_SCHEMA_VERSION,
    reject_unmatured_targets,
    sha256_file,
    validate_oof_frame,
)


def _canonical_contract(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "target_names": tuple(sorted(frame["target_name"].unique().tolist())),
        "dataset_versions": tuple(sorted(frame["dataset_version"].unique().tolist())),
        "dates": tuple(frame["date"].drop_duplicates().sort_values().tolist()),
    }


def _finite_corr(left: pd.Series, right: pd.Series) -> float | None:
    if len(left) < 2 or left.nunique(dropna=True) < 2 or right.nunique(dropna=True) < 2:
        return None
    value = left.corr(right, method="spearman")
    return float(value) if pd.notna(value) else None


def audit_oof_quality(paths: Sequence[str | Path]) -> dict[str, object]:
    """Audit compatible OOF stores and return JSON-serializable diagnostics."""
    if len(paths) < 2:
        raise ValueError("at least two OOF stores are required for a diversity audit")
    frames = []
    manifests = []
    maturity_cutoff_values = []
    for raw_path in paths:
        path = Path(raw_path)
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        if not manifest_path.is_file():
            raise ValueError(f"OOF store manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != OOF_SCHEMA_VERSION:
            raise ValueError(f"unsupported OOF manifest schema: {path}")
        if not manifest.get("require_target"):
            raise ValueError(f"OOF store is not an evaluation store: {path}")
        if manifest.get("sha256") != sha256_file(path):
            raise ValueError(f"OOF store hash does not match manifest: {path}")
        manifests.append(manifest)
        frame = validate_oof_frame(pd.read_parquet(path), require_target=True)
        if len(frame) != manifest.get("rows"):
            raise ValueError(f"OOF row count does not match manifest: {path}")
        cutoff = manifest.get("target_maturity_cutoff")
        if not cutoff:
            raise ValueError(f"OOF store manifest has no target maturity cutoff: {path}")
        reject_unmatured_targets(frame, cutoff)
        maturity_cutoff_values.append(pd.Timestamp(cutoff).tz_convert("UTC").isoformat())
        if frame["model_id"].nunique() != 1 or frame["model_version"].nunique() != 1:
            raise ValueError(f"each OOF store must contain one model_id and model_version: {path}")
        if frame["target_name"].nunique() != 1 or frame["dataset_version"].nunique() != 1:
            raise ValueError(f"each OOF store must contain one target and dataset version: {path}")
        frames.append(frame)

    model_names = [str(frame.model_id.iloc[0]) for frame in frames]
    if len(set(model_names)) != len(model_names):
        raise ValueError("each OOF store must contain a distinct model_id")
    contracts = [_canonical_contract(frame) for frame in frames]
    reference = contracts[0]
    for index, contract in enumerate(contracts[1:], start=1):
        for key in ("target_names", "dataset_versions"):
            if contract[key] != reference[key]:
                raise ValueError(f"OOF contract mismatch for {key}: {model_names[0]} vs {model_names[index]}")
    maturity_cutoffs = set(maturity_cutoff_values)
    if len(maturity_cutoffs) != 1:
        raise ValueError("OOF stores must use the same target maturity cutoff")

    keys = [set(zip(frame.date, frame.numerai_ticker)) for frame in frames]
    if any(item != keys[0] for item in keys[1:]):
        raise ValueError("OOF stores must have identical (date, numerai_ticker) support")

    reference_targets = frames[0].set_index(["date", "numerai_ticker"])["target"].sort_index()
    reference_folds = frames[0].set_index(["date", "numerai_ticker"])["validation_fold"].sort_index()
    benchmark_series = None
    if all("benchmark_prediction" in frame for frame in frames):
        benchmark_series = frames[0].set_index(["date", "numerai_ticker"])["benchmark_prediction"].sort_index()
    for frame, model in zip(frames[1:], model_names[1:]):
        targets = frame.set_index(["date", "numerai_ticker"])["target"].sort_index()
        if not reference_targets.equals(targets):
            raise ValueError(f"OOF targets differ by row for model {model}")
        folds = frame.set_index(["date", "numerai_ticker"])["validation_fold"].sort_index()
        if not reference_folds.equals(folds):
            raise ValueError(f"OOF validation folds differ by row for model {model}")
        if benchmark_series is not None:
            benchmark = frame.set_index(["date", "numerai_ticker"])["benchmark_prediction"].sort_index()
            if not benchmark_series.equals(benchmark):
                raise ValueError(f"stored benchmark predictions differ by row for model {model}")

    joined = frames[0][["date", "numerai_ticker", "target"]].copy()
    for frame, model in zip(frames, model_names):
        joined[model] = frame.set_index(["date", "numerai_ticker"]).loc[
            pd.MultiIndex.from_frame(joined[["date", "numerai_ticker"]]), "prediction"
        ].to_numpy()
    joined = joined.sort_values(["date", "numerai_ticker"], kind="mergesort").reset_index(drop=True)

    # Compute all per-date diagnostics in one groupby pass.  The previous
    # implementation re-scanned every date once per model pair, which made a
    # 19-model audit needlessly quadratic in Python overhead.
    per_date_corr: dict[str, list[float]] = {model: [] for model in model_names}
    pairwise_values: dict[tuple[str, str], list[float]] = {
        (left, right): []
        for left_index, left in enumerate(model_names)
        for right in model_names[left_index + 1 :]
    }
    for _, group in joined.groupby("date", sort=True):
        model_corr = group[model_names].corr(method="spearman")
        for model in model_names:
            corr = _finite_corr(group[model], group["target"])
            if corr is not None:
                per_date_corr[model].append(corr)
        for (left, right), values in pairwise_values.items():
            corr = model_corr.at[left, right]
            if pd.notna(corr):
                values.append(float(corr))

    per_model: dict[str, object] = {}
    for model in model_names:
        values = pd.Series(per_date_corr[model], dtype="float64")
        per_model[model] = {
            "rows": int(len(joined)),
            "dates": int(joined.date.nunique()),
            "mean_per_date_corr": float(values.mean()) if len(values) else None,
            "std_per_date_corr": float(values.std(ddof=0)) if len(values) else None,
            "positive_date_fraction": float((values > 0).mean()) if len(values) else None,
            "per_date_defined": int(len(values)),
        }

    similarity: dict[str, dict[str, float | None]] = {model: {} for model in model_names}
    for (left, right), values in pairwise_values.items():
        similarity[left][right] = float(np.mean(values)) if values else None

    return {
        "audit_version": "oof-quality-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "models": model_names,
        "contract": {
            "target_names": list(reference["target_names"]),
            "dataset_versions": list(reference["dataset_versions"]),
            "target_maturity_cutoff": next(iter(maturity_cutoffs)),
            "validation_folds": sorted(reference_folds.unique().tolist()),
            "first_date": reference["dates"][0].isoformat(),
            "last_date": reference["dates"][-1].isoformat(),
            "dates": len(reference["dates"]),
            "support_rows": len(joined),
        },
        "model_inputs": {
            model: {
                "data_snapshot_hashes": sorted(frame["data_snapshot_hash"].unique().tolist()),
                "feature_schema_hashes": sorted(frame["feature_schema_hash"].unique().tolist()),
                "alpha_ids": sorted(frame["alpha_id"].unique().tolist()) if "alpha_id" in frame else [],
            }
            for model, frame in zip(model_names, frames)
        },
        "per_model": per_model,
        "pairwise_spearman_by_date_mean": similarity,
        "official_metrics": {
            "nmmc": "unavailable",
            "ncorr": "unavailable",
            "neutral_churn": "unavailable",
            "note": "This audit does not replace official scoring inputs.",
        },
        "source_manifests": manifests,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit_oof_quality(args.oof)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "models": result["models"], "rows": result["contract"]["support_rows"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
