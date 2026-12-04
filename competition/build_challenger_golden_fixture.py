"""Build a deterministic, research-only golden fixture for a shadow bundle.

The fixture contains the exact live input contract used by the shadow runner
and its already-recorded prediction snapshot.  It is intentionally separate
from the production model and never submits, uploads or changes account state.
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

from competition.portable_predict import load_bundle, make_predict
from competition.run_prospective_shadow import (
    _bundle_feature_names,
    _bundle_horizons,
    _feature_contract,
    _prepare_rank_features,
    validate_round_live_path,
)


ROOT = Path(__file__).resolve().parents[1]
ROUND_NUMBER = 1394
DEFAULT_HISTORY = ROOT / "storage/datasets/v6.0/validation.parquet"
DEFAULT_FEATURES = ROOT / "storage/datasets/v6.0/features.json"
DEFAULT_BUNDLE = ROOT / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/shadow_bundle_104w/inference_bundle"
DEFAULT_SNAPSHOT = ROOT / "storage/experiments/multi_horizon_alpha_v2_full_350_20261108/prospective_shadow_1394_full_350_104w_v3_verified/challenger_predictions.parquet"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_fixture_live(path: str | Path | None, *, root: Path = ROOT) -> Path:
    """Resolve only an immutable Round 1394 snapshot."""
    if path is None:
        candidates = sorted(
            (root / "storage/datasets/v6.0").glob(f"live_round{ROUND_NUMBER}_*.parquet"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(
                f"no round-specific live snapshot exists for round {ROUND_NUMBER}; "
                "download and record the fixture round before building it"
            )
        path = candidates[0]
    return validate_round_live_path(path, round_number=ROUND_NUMBER)


def build_fixture(
    *,
    live: str | Path | None = None,
    history: str | Path = DEFAULT_HISTORY,
    feature_manifest: str | Path = DEFAULT_FEATURES,
    bundle: str | Path = DEFAULT_BUNDLE,
    prediction_snapshot: str | Path = DEFAULT_SNAPSHOT,
    output_dir: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    live_path = resolve_fixture_live(live)
    history_path, manifest_path = map(Path, (history, feature_manifest))
    bundle_path, snapshot_path, output = map(Path, (bundle, prediction_snapshot, output_dir))
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    for path in (live_path, history_path, manifest_path, bundle_path / "bundle.json", snapshot_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    live_frame = pd.read_parquet(live_path)
    live_frame["date"] = pd.to_datetime(live_frame["date"], utc=True, errors="raise")
    if live_frame["date"].nunique() != 1:
        raise ValueError("golden fixture requires exactly one live date")
    snapshot = pd.read_parquet(snapshot_path)
    required = {"date", "numerai_ticker", "prediction"}
    if not required.issubset(snapshot.columns):
        raise ValueError("prediction snapshot must contain date, numerai_ticker and prediction")
    snapshot["date"] = pd.to_datetime(snapshot["date"], utc=True, errors="raise")
    key_columns = ["date", "numerai_ticker"]
    live_keys = live_frame[key_columns]
    snapshot_keys = snapshot[key_columns]
    if live_keys.duplicated().any() or snapshot_keys.duplicated().any():
        raise ValueError("live and prediction snapshot keys must be unique")
    support = live_keys.merge(snapshot_keys, on=key_columns, how="outer", indicator=True)
    if len(support) != len(live_frame) or not (support["_merge"] == "both").all():
        live_dates = sorted(live_frame["date"].dt.strftime("%Y-%m-%d").unique().tolist())
        snapshot_dates = sorted(snapshot["date"].dt.strftime("%Y-%m-%d").unique().tolist())
        raise ValueError(
            "prediction snapshot does not cover exact live support "
            f"(live_rows={len(live_frame)}, snapshot_rows={len(snapshot)}, "
            f"live_dates={live_dates}, snapshot_dates={snapshot_dates})"
        )
    bundle_payload = load_bundle(bundle_path)
    metadata = bundle_payload.get("metadata") or {}
    candidate = str(metadata.get("candidate", ""))
    horizons = _bundle_horizons(candidate, metadata.get("horizons_weeks"))
    declared_scope = metadata.get("history_feature_scope")
    if not declared_scope:
        raise ValueError("shadow bundle must declare history_feature_scope")
    history_features = [str(value) for value in declared_scope]
    _, medium_features = _feature_contract(manifest_path)
    ranks = _prepare_rank_features(live_frame, history_path, history_features, horizons)
    candidate_input = live_frame[["date", "numerai_ticker", *medium_features]].merge(
        ranks, on=["date", "numerai_ticker"], how="left", validate="one_to_one"
    )
    feature_names = _bundle_feature_names(bundle_payload)
    if set(feature_names).difference(candidate_input.columns):
        missing = sorted(set(feature_names).difference(candidate_input.columns))
        raise ValueError(f"golden input is missing bundle features: {missing[:5]}")
    candidate_input = candidate_input[["date", "numerai_ticker", *feature_names]].copy()

    expected = candidate_input[["date", "numerai_ticker"]].merge(
        snapshot[["date", "numerai_ticker", "prediction"]],
        on=["date", "numerai_ticker"],
        how="left",
        validate="one_to_one",
    )
    if expected["prediction"].isna().any() or len(expected) != len(candidate_input):
        raise ValueError("prediction snapshot does not cover the exact fixture support")
    expected_values = expected["prediction"].astype("float64")
    predictor = make_predict(bundle_payload["components"], bundle_payload["weights"])
    actual = predictor(candidate_input, None)
    actual_values = actual["prediction"].to_numpy(dtype="float64")
    expected_array = expected_values.to_numpy(dtype="float64")
    if len(actual_values) != len(expected_array):
        raise ValueError("predictor output length does not match expected fixture")
    output.mkdir(parents=True, exist_ok=True)
    features_path = output / "features.parquet"
    expected_path = output / "expected_predictions.parquet"
    manifest_output = output / "round1394_golden_fixture_manifest.json"
    candidate_input.to_parquet(features_path, index=False)
    pd.DataFrame({"prediction": expected_array}).to_parquet(expected_path, index=False)
    payload = {
        "version": "challenger-golden-fixture-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "submission_performed": False,
        "candidate": candidate,
        "target": "target_jupiter_60",
        "round_number": 1394,
        "live_date": str(live_frame["date"].iloc[0].date()),
        "rows": int(len(candidate_input)),
        "feature_count": int(len(feature_names)),
        "feature_names_sha256": hashlib.sha256(json.dumps(feature_names, separators=(",", ":")).encode()).hexdigest(),
        "bundle_sha256": _sha256(bundle_path / "bundle.json"),
        "live_sha256": _sha256(live_path),
        "history_sha256": _sha256(history_path),
        "prediction_snapshot_sha256": _sha256(snapshot_path),
        "features_path": str(features_path),
        "features_sha256": _sha256(features_path),
        "expected_predictions_path": str(expected_path),
        "expected_predictions_sha256": _sha256(expected_path),
        "fixture_prediction_reproduction": {
            "max_absolute_error": float(abs(actual_values - expected_array).max()),
            "finite": bool(np.isfinite(actual_values).all()),
            "in_range": bool(((actual_values >= 0) & (actual_values <= 1)).all()),
        },
        "selection_eligible": False,
        "production_authorized": False,
    }
    manifest_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, default=None)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--feature-manifest", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--prediction-snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    payload = build_fixture(
        live=args.live,
        history=args.history,
        feature_manifest=args.feature_manifest,
        bundle=args.bundle,
        prediction_snapshot=args.prediction_snapshot,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    print(json.dumps({"output_dir": str(args.output_dir), "rows": payload["rows"], "feature_count": payload["feature_count"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
