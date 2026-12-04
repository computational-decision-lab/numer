"""Immutable prospective shadow prediction snapshots.

Shadow mode lets a Challenger run on a new official round and be compared
with the unchanged Champion before any upload or submission decision.  The
module validates exact date/ticker support, records hashes and prediction
diversity, and intentionally has no Numerai mutation/API submission path.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


VERSION = "prospective-shadow-challenger-v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize(frame: pd.DataFrame, *, name: str) -> pd.DataFrame:
    required = {"date", "numerai_ticker", "prediction"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    result = frame[["date", "numerai_ticker", "prediction", *[c for c in frame.columns if c not in {"date", "numerai_ticker", "prediction"}]]].copy()
    result["date"] = pd.to_datetime(result["date"], format="mixed", errors="raise", utc=True)
    result["numerai_ticker"] = result["numerai_ticker"].astype(str)
    if result["numerai_ticker"].str.strip().eq("").any():
        raise ValueError(f"{name}.numerai_ticker contains empty values")
    result["prediction"] = pd.to_numeric(result["prediction"], errors="raise").astype(float)
    values = result["prediction"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}.prediction contains non-finite values")
    if ((values < 0) | (values > 1)).any():
        raise ValueError(f"{name}.prediction must lie in [0, 1]")
    if result.duplicated(["date", "numerai_ticker"]).any():
        raise ValueError(f"{name} contains duplicate date/ticker keys")
    return result.sort_values(["date", "numerai_ticker"], kind="mergesort").reset_index(drop=True)


def write_shadow_snapshot(
    frame: pd.DataFrame,
    output_path: str | Path,
    *,
    model_id: str,
    model_version: str,
    round_number: int,
    target: str,
    dataset_version: str,
    feature_schema_hash: str,
    source_data_hash: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write one immutable Challenger prediction snapshot and manifest."""
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite shadow snapshot: {output}")
    if round_number < 1:
        raise ValueError("round_number must be positive")
    normalized = _normalize(frame, name="shadow")
    output.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_parquet(output, index=False)
    manifest = {
        "version": VERSION,
        "created_utc": _utc_now(),
        "read_only": True,
        "status": "SHADOW",
        "submission_performed": False,
        "model_id": str(model_id),
        "model_version": str(model_version),
        "round_number": int(round_number),
        "target": str(target),
        "dataset_version": str(dataset_version),
        "feature_schema_hash": str(feature_schema_hash),
        "source_data_hash": str(source_data_hash),
        "output": {"path": str(output), "sha256": sha256_file(output), "rows": int(len(normalized))},
        "dates": int(normalized["date"].nunique()),
        "tickers": int(normalized["numerai_ticker"].nunique()),
        "coverage": 1.0,
        "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable"},
    }
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load_shadow_snapshot(
    path: str | Path,
    *,
    round_number: int,
    target: str,
    dataset_version: str,
    model_version: str,
    source_data_hash: str,
    feature_schema_hash: str,
    model_id: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a shadow snapshot only after its sidecar proves its provenance.

    A prediction parquet is not self-authenticating.  The sidecar records the
    expected model, source data and feature schema, while the output digest
    proves that the bytes have not changed since the snapshot was written.
    ``run_shadow`` uses this gate when it reuses a Champion snapshot.
    """
    snapshot = Path(path)
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)
    manifest_path = Path(f"{snapshot}.manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"shadow prediction manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"shadow prediction manifest is invalid JSON: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("shadow prediction manifest must be a JSON object")
    if manifest.get("version") != VERSION:
        raise ValueError("shadow prediction manifest version is unsupported")
    if manifest.get("read_only") is not True or manifest.get("status") != "SHADOW":
        raise ValueError("shadow prediction manifest is not a read-only SHADOW artifact")
    if manifest.get("submission_performed") is not False:
        raise ValueError("shadow prediction manifest indicates a submission was performed")

    expected = {
        "round_number": int(round_number),
        "target": str(target),
        "dataset_version": str(dataset_version),
        "model_version": str(model_version),
        "source_data_hash": str(source_data_hash),
        "feature_schema_hash": str(feature_schema_hash),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"shadow prediction {key} does not match expected provenance")
    if model_id is not None and manifest.get("model_id") != str(model_id):
        raise ValueError("shadow prediction model_id does not match expected provenance")

    output = manifest.get("output")
    if not isinstance(output, dict) or not isinstance(output.get("sha256"), str):
        raise ValueError("shadow prediction manifest has no output SHA-256")
    actual_hash = sha256_file(snapshot)
    if output["sha256"] != actual_hash:
        raise ValueError("shadow prediction output SHA-256 does not match manifest")

    frame = _normalize(pd.read_parquet(snapshot), name="shadow snapshot")
    if output.get("rows") != len(frame):
        raise ValueError("shadow prediction row count does not match manifest")
    if manifest.get("dates") != int(frame["date"].nunique()):
        raise ValueError("shadow prediction date count does not match manifest")
    if manifest.get("tickers") != int(frame["numerai_ticker"].nunique()):
        raise ValueError("shadow prediction ticker count does not match manifest")
    return frame, manifest


def compare_prediction_snapshots(
    champion: pd.DataFrame,
    challenger: pd.DataFrame,
    *,
    champion_name: str = "Champion",
    challenger_name: str = "Challenger",
) -> dict[str, Any]:
    """Compare two same-round predictions without target or submission logic."""
    left = _normalize(champion, name="champion")
    right = _normalize(challenger, name="challenger")
    left_keys = pd.MultiIndex.from_frame(left[["date", "numerai_ticker"]])
    right_keys = pd.MultiIndex.from_frame(right[["date", "numerai_ticker"]])
    if not left_keys.equals(right_keys):
        missing_left = len(left_keys.difference(right_keys))
        missing_right = len(right_keys.difference(left_keys))
        raise ValueError(f"Champion/Challenger support differs: champion_only={missing_left}, challenger_only={missing_right}")
    delta = right["prediction"].to_numpy(dtype=float) - left["prediction"].to_numpy(dtype=float)
    if np.std(left["prediction"]) == 0 or np.std(right["prediction"]) == 0:
        prediction_corr = None
    else:
        prediction_corr = float(np.corrcoef(left["prediction"], right["prediction"])[0, 1])
    per_date = []
    for date, group in left.groupby("date", sort=True):
        positions = group.index.to_numpy(dtype=int)
        challenger_values = right.loc[positions, "prediction"].to_numpy(dtype=float)
        champion_values = group["prediction"].to_numpy(dtype=float)
        corr = None if np.std(champion_values) == 0 or np.std(challenger_values) == 0 else float(np.corrcoef(champion_values, challenger_values)[0, 1])
        per_date.append({
            "date": date.isoformat(),
            "rows": int(len(group)),
            "mean_delta": float(np.mean(challenger_values - champion_values)),
            "mean_abs_delta": float(np.mean(np.abs(challenger_values - champion_values))),
            "prediction_corr": corr,
        })
    return {
        "version": VERSION,
        "created_utc": _utc_now(),
        "read_only": True,
        "champion_name": champion_name,
        "challenger_name": challenger_name,
        "support": {
            "rows": int(len(left)),
            "dates": int(left["date"].nunique()),
            "tickers": int(left["numerai_ticker"].nunique()),
            "coverage": 1.0,
        },
        "prediction_correlation": prediction_corr,
        "mean_delta": float(delta.mean()),
        "mean_abs_delta": float(np.abs(delta).mean()),
        "delta_quantiles": {str(q): float(np.quantile(delta, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
        "per_date": per_date,
        "official_scores": {"ncorr": "unavailable", "nmmc": "unavailable"},
        "submission_performed": False,
        "decision": "shadow_only",
    }


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Prospective Shadow Challenger",
        "",
        "This artifact compares immutable Champion and Challenger predictions on the same round support. It does not submit, upload, stake or replace a model.",
        "",
        f"- Champion: `{payload['champion_name']}`",
        f"- Challenger: `{payload['challenger_name']}`",
        f"- Rows: `{payload['support']['rows']}`",
        f"- Dates: `{payload['support']['dates']}`",
        f"- Prediction correlation: `{payload['prediction_correlation']}`",
        f"- Mean absolute difference: `{payload['mean_abs_delta']:.8f}`",
        "",
        "Official NCORR/NMMC remains unavailable until a selected submission matures. Shadow diagnostics cannot establish live contribution.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--champion-name", default="Champion")
    parser.add_argument("--challenger-name", default="Challenger")
    args = parser.parse_args(argv)
    payload = compare_prediction_snapshots(
        pd.read_parquet(args.champion),
        pd.read_parquet(args.challenger),
        champion_name=args.champion_name,
        challenger_name=args.challenger_name,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "decision": payload["decision"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
