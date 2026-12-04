"""Test two causal market-breadth features on the reproduced P0 recipe.

This is a single-hypothesis, consumed-development diagnostic. It preserves the
P0 fold-local feature lists, physical source row order, validation support and
LightGBM parameters, adding only two date-level state variables computed from
the complete source cross-section. It never uploads, submits, stakes or edits
production artifacts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from competition.fold_local_residual_ic_selection import (
    BENCHMARK_PATH,
    DATA_PATH,
    TARGET,
    sha256_file,
)
from competition.full_support_recipe_diagnostic import PARAMS
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "local_research/market_breadth_p0_diagnostic_20261112"
STATE_PATH = ROOT / "storage/experiments/multi_horizon_alpha_v1_20261107/market_state_v1/market_state_features.parquet"
STATE_MANIFEST = STATE_PATH.with_suffix(STATE_PATH.suffix + ".manifest.json")
P0_DIR = ROOT / "local_research/full_support_recipe_20261112"
P0_PREDICTIONS = P0_DIR / "predictions/original_full_reproduced.parquet"
BENCHMARK = BENCHMARK_PATH
FEATURES = ("market_high_breadth", "market_low_breadth")
FOLDS = (0, 1)
ATOL = 1e-12
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 20261112


def canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _fold_manifest(fold: int) -> dict:
    path = P0_DIR / "frozen" / f"p0_fold{fold}_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = [item["feature"] for item in payload["selected_features"]]
    if payload["feature_count"] != 512 or len(features) != 512 or len(set(features)) != 512:
        raise ValueError(f"invalid P0 feature manifest for fold {fold}")
    return {"path": path, "payload": payload, "features": features}


def _load_state() -> pd.DataFrame:
    state = pd.read_parquet(STATE_PATH, columns=["date", *FEATURES])
    state["date_key"] = pd.to_datetime(state["date"], utc=True, errors="raise").dt.strftime("%Y-%m-%d")
    if state["date_key"].duplicated().any() or state[list(FEATURES)].isna().any().any():
        raise ValueError("market state has duplicate dates or missing breadth values")
    if len(state) != 1096:
        raise ValueError(f"unexpected state row count: {len(state)}")
    return state.set_index("date_key", verify_integrity=True)[list(FEATURES)]


def _load_fold_frame(path: Path, eras: list[int], columns: list[str], expected: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=columns, filters=[("era", "in", eras)], use_threads=False)
    frame = frame.reset_index(drop=True)
    actual_keys = frame[["id", "date", "era", TARGET]].copy()
    expected_keys = expected[["id", "date", "era", TARGET]].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual_keys, expected_keys, check_dtype=False, check_exact=True)
    return frame


def _state_join(frame: pd.DataFrame, state: pd.DataFrame) -> pd.DataFrame:
    date_key = frame["date"].astype(str)
    joined = state.reindex(date_key.to_numpy())
    if joined.isna().any().any():
        raise ValueError("missing market state for source date")
    joined.index = frame.index
    return joined


def _score(candidate: pd.DataFrame, baseline: pd.DataFrame) -> dict:
    benchmark = pd.read_parquet(BENCHMARK)
    candidate_metrics = evaluate_predictions(candidate, benchmark)
    baseline_metrics = evaluate_predictions(baseline, benchmark)
    candidate_era = per_era_scores(candidate, benchmark)
    baseline_era = per_era_scores(baseline, benchmark)
    delta = moving_block_bootstrap_delta(
        candidate_era["bmc"], baseline_era["bmc"],
        block_length=13, n_resamples=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
    )
    corr_delta = moving_block_bootstrap_delta(
        candidate_era["corr"], baseline_era["corr"],
        block_length=13, n_resamples=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED + 1,
    )
    fold_rows = []
    for fold, group in candidate_era.groupby("cv_fold", sort=True):
        base = baseline_era.loc[group.index]
        fold_rows.append({
            "fold": int(fold),
            "eras": int(len(group)),
            "candidate_bmc": float(group["bmc"].mean()),
            "baseline_bmc": float(base["bmc"].mean()),
            "delta_bmc": float((group["bmc"] - base["bmc"]).mean()),
        })
    candidate_values = candidate["prediction"].to_numpy(float)
    baseline_values = baseline["prediction"].to_numpy(float)
    return {
        "candidate": candidate_metrics,
        "baseline": baseline_metrics,
        "bmc_delta": delta,
        "corr_delta": corr_delta,
        "folds": fold_rows,
        "prediction_pearson": float(np.corrcoef(candidate_values, baseline_values)[0, 1]),
        "prediction_spearman": float(pd.Series(candidate_values).corr(pd.Series(baseline_values), method="spearman")),
        "support": {"rows": int(len(candidate)), "eras": int(candidate["era"].nunique())},
    }


def run(output: Path = EXPERIMENT) -> dict:
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty experiment: {output}")
    output.mkdir(parents=True, exist_ok=True)
    state = _load_state()
    manifests = {fold: _fold_manifest(fold) for fold in FOLDS}
    sources = {
        "script": sha256_file(Path(__file__)),
        "data": sha256_file(DATA_PATH),
        "benchmark": sha256_file(BENCHMARK),
        "state": sha256_file(STATE_PATH),
        "state_manifest": sha256_file(STATE_MANIFEST),
        "p0_predictions": sha256_file(P0_PREDICTIONS),
        **{f"p0_manifest_fold{fold}": sha256_file(item["path"]) for fold, item in manifests.items()},
    }
    registration = {
        "version": "market-breadth-p0-diagnostic-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CONSUMED_DEVELOPMENT_DIAGNOSTIC_ONLY",
        "target": TARGET,
        "hypothesis": "Complete-source date-level high/low breadth adds complementary context to the reproduced P0 K512 model.",
        "state_features": list(FEATURES),
        "state_definition": "Fractions of finite source feature cells at value 4 or 0, computed per date from the complete source cross-section; no target is used.",
        "source_state_manifest": str(STATE_MANIFEST.resolve()),
        "folds": list(FOLDS),
        "model_params": PARAMS,
        "support_contract": "P0 fold-local train/validation keys, original physical row order, 512 selected features plus exactly two state columns.",
        "bootstrap": {"block_length": 13, "n_resamples": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
        "official_nmmc": None,
        "sources": sources,
    }
    registration["registration_sha256"] = canonical_hash(registration)
    (output / "PREREGISTRATION.json").write_text(json.dumps(registration, indent=2, default=_json_default) + "\n", encoding="utf-8")
    (output / "PREREGISTRATION.md").write_text(
        "# Market breadth on reproduced P0\n\n"
        "Single-variable diagnostic: add `market_high_breadth` and `market_low_breadth` to the exact P0 fold-local K512 recipe.\n\n"
        "The period is consumed 2019-2023 development history. BMC is an offline public-benchmark proxy, not official NMMC. No upload, submission, staking or production promotion is part of this experiment.\n\n"
        f"Registration SHA-256: `{registration['registration_sha256']}`\n",
        encoding="utf-8",
    )

    predictions = []
    for fold in FOLDS:
        manifest = manifests[fold]["payload"]
        features = manifests[fold]["features"]
        train_keys = pd.read_parquet(P0_DIR / "frozen" / f"fold{fold}_train_keys.parquet")
        valid_keys = pd.read_parquet(P0_DIR / "frozen" / f"fold{fold}_validation_keys.parquet")
        columns = ["id", "date", "era", TARGET, *features]
        train = _load_fold_frame(DATA_PATH, manifest["train_eras"], columns, train_keys)
        valid = _load_fold_frame(DATA_PATH, manifest["validation_eras"], columns, valid_keys)
        train_state = _state_join(train, state)
        valid_state = _state_join(valid, state)
        train_x = pd.concat([train[features], train_state], axis=1)
        valid_x = pd.concat([valid[features], valid_state], axis=1)
        import lightgbm as lgb
        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(train_x, train[TARGET].to_numpy(dtype=np.float32))
        pred = np.asarray(model.predict(valid_x), dtype=np.float64)
        out = valid[["id", "date", "era", TARGET]].copy()
        out["cv_fold"] = fold
        out["prediction"] = pred
        out["state_features"] = ",".join(FEATURES)
        path = output / f"predictions_fold{fold}.parquet"
        path.parent.mkdir(exist_ok=True)
        out.to_parquet(path, index=False, compression="zstd")
        predictions.append(out)
        del train, valid, train_x, valid_x, train_state, valid_state, model

    candidate = pd.concat(predictions, ignore_index=True)
    baseline = pd.read_parquet(P0_PREDICTIONS)
    candidate = candidate.sort_values(["cv_fold", "id"], kind="mergesort").reset_index(drop=True)
    baseline = baseline.sort_values(["cv_fold", "id"], kind="mergesort").reset_index(drop=True)
    if not candidate[["id", "date", "era", TARGET, "cv_fold"]].equals(
        baseline[["id", "date", "era", TARGET, "cv_fold"]]
    ):
        raise ValueError("candidate and P0 support differ")
    candidate.to_parquet(output / "predictions.parquet", index=False, compression="zstd")
    result = _score(candidate, baseline)
    result.update({
        "status": "CONSUMED_DEVELOPMENT_DIAGNOSTIC_ONLY",
        "registration_sha256": registration["registration_sha256"],
        "candidate_prediction_sha256": sha256_file(output / "predictions.parquet"),
        "selection_eligible": False,
        "production_promotion": False,
        "submission_performed": False,
        "stake_performed": False,
        "official_nmmc": None,
    })
    (output / "summary.json").write_text(json.dumps(result, indent=2, default=_json_default) + "\n", encoding="utf-8")
    bmc = result["bmc_delta"]
    lines = [
        "# Market breadth on reproduced P0",
        "",
        "This is a consumed-development diagnostic. It does not establish fresh Alpha, official NMMC, Top 1% rank or production readiness.",
        "",
        "| Candidate | CORR | BMC proxy | Last 200 BMC |",
        "|---|---:|---:|---:|",
        f"| P0 + breadth | {result['candidate']['corr_mean']:.6f} | {result['candidate']['bmc_mean']:.6f} | {result['candidate']['bmc_last_200_eras']['mean']:.6f} |",
        f"| P0 baseline | {result['baseline']['corr_mean']:.6f} | {result['baseline']['bmc_mean']:.6f} | {result['baseline']['bmc_last_200_eras']['mean']:.6f} |",
        "",
        f"BMC delta: `{bmc['mean_delta']:+.6f}`; 95% 13-era block interval `[{bmc['interval'][0]:+.6f}, {bmc['interval'][1]:+.6f}]`; bootstrap positive fraction `{bmc['bootstrap_positive_fraction']:.4f}`.",
        f"Prediction correlation with P0: Pearson `{result['prediction_pearson']:.6f}`, Spearman `{result['prediction_spearman']:.6f}`.",
        "",
        "| Fold | Eras | Candidate BMC | P0 BMC | Delta |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in result["folds"]:
        lines.append(f"| {row['fold']} | {row['eras']} | {row['candidate_bmc']:+.6f} | {row['baseline_bmc']:+.6f} | {row['delta_bmc']:+.6f} |")
    lines += ["", "The result is an offline proxy on consumed development data. Any positive result can only justify a future shadow snapshot; it cannot authorize upload or submission."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=_json_default))
