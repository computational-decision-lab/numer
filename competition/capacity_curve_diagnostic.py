"""Frozen 256/1024/full capacity curve on consumed development support.

This diagnostic registers one new original-parameter fit per chronological
fold at 1,024 rows/date.  The historical full-support OOF and the completed
original-parameter hash256 OOF are copied as immutable controls.  Commands are
deliberately one-way: ``prepare`` freezes inputs, ``fit-fold`` fits once, and
``summarize`` creates new reports from completed artifacts. ``audit`` checks
completed artifacts without writing. Nothing here changes production
configuration or uploads a submission.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from competition.deterministic_sampling import (
    DEFAULT_SAMPLING_SEED, HASH_SAMPLING_VERSION,
    select_per_date_hash_keys, selected_ids_sha256,
)
from competition.fold_local_residual_ic_selection import (
    BASE_PARAMS, DATA_PATH, BENCHMARK_PATH, FEATURES_JSON, TARGET, BENCHMARK,
    chronological_folds, sha256_file, validate_selection_manifest,
)
from competition.sampling_bridge_diagnostic import (
    MANIFESTS, REFERENCE_PATH, REFERENCE_NAME, read_selected, require_same_support,
)
from competition.scoring import evaluate_predictions, per_era_scores, moving_block_bootstrap_delta

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "local_research/improvement_review_20261117/capacity_curve"
ORIGINAL_DIR = ROOT / "local_research/improvement_review_20261111/original_capacity_sampling"
ORIGINAL_PREDICTION = ORIGINAL_DIR / "predictions/original_hash256.parquet"
ORIGINAL_REGISTRATION = ORIGINAL_DIR / "PREREGISTRATION.json"
CANDIDATE = "original_hash1024"
HASH256 = "original_hash256"
PARAMS = {
    "n_estimators": 300, "learning_rate": 0.04, "num_leaves": 31,
    "max_depth": 6, "min_child_samples": 500, "colsample_bytree": 0.5,
    "subsample": 1.0, "reg_alpha": 0.0, "reg_lambda": 1.0,
    "random_state": 20261104, "n_jobs": 1, "verbosity": -1,
    "deterministic": True, "force_col_wise": True, "max_bin": 255,
}
CONTROLS = (REFERENCE_NAME, HASH256)
CONTRASTS = [(CANDIDATE, REFERENCE_NAME), (CANDIDATE, HASH256)]
STATUS = {"selection_eligible": False, "production_promotion": False,
          "submission_performed": False, "stake_performed": False,
          "official_nmmc": None}


def json_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def write_json(path, payload):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _same_keys(actual, expected, message="sampling keys differ"):
    cols = ["id", "date", "sampling_hash"]
    try:
        pd.testing.assert_frame_equal(actual[cols].reset_index(drop=True),
                                      expected[cols].reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError(message) from error


def _validate_nested(hash256, hash1024):
    """Check daily counts and the exact ordered subset contract."""
    if len(hash256) == 0 or len(hash1024) == 0:
        raise ValueError("sampling selections must be nonempty")
    if not hash256.groupby("date").size().eq(256).all():
        raise ValueError("hash256 must contain exactly 256 rows per date")
    if not hash1024.groupby("date").size().eq(1024).all():
        raise ValueError("hash1024 must contain exactly 1024 rows per date")
    for date, group in hash1024.groupby("date", sort=False):
        small = hash256.loc[hash256.date.eq(date)].reset_index(drop=True)
        if len(small) != 256:
            raise ValueError("hash256/hash1024 dates differ")
        _same_keys(small, group.head(256).reset_index(drop=True),
                   "hash256 is not the ordered hash1024 prefix")
    if set(hash256.id).difference(hash1024.id):
        raise ValueError("hash256 is not a subset of hash1024")


def prepare(output):
    """Freeze metadata, selected keys and controls without fitting."""
    import lightgbm as lgb
    from competition import original_capacity_sampling_diagnostic as prior_diagnostic

    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("refusing to overwrite prepared experiment")
    if {**BASE_PARAMS, "max_bin": 255} != PARAMS:
        raise ValueError("historical BASE_PARAMS changed")
    if not ORIGINAL_PREDICTION.is_file() or not ORIGINAL_REGISTRATION.is_file():
        raise FileNotFoundError("completed original_hash256 control is required")
    prior_diagnostic.load_registration(ORIGINAL_DIR)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    sources = {str(path): sha256_file(path) for path in [
        DATA_PATH, BENCHMARK_PATH, FEATURES_JSON, REFERENCE_PATH,
        ORIGINAL_PREDICTION, ORIGINAL_REGISTRATION,
        Path(__file__).resolve(), ROOT / "competition/fold_local_residual_ic_selection.py",
        ROOT / "competition/deterministic_sampling.py", ROOT / "competition/sampling_bridge_diagnostic.py",
        ROOT / "competition/scoring.py",
    ]}
    keys = pd.read_parquet(DATA_PATH, columns=["id", "date", "era", TARGET])
    if keys[["id", "date", "era", TARGET]].isna().any().any() or keys.id.duplicated().any():
        raise ValueError("invalid source keys/targets")
    if keys.groupby("era").date.nunique().ne(1).any() or keys.groupby("date").era.nunique().ne(1).any():
        raise ValueError("date and era are not bijective")
    if not keys.groupby("era").size().eq(2048).all():
        raise ValueError("source must contain exactly 2048 rows per era")
    reference = pd.read_parquet(REFERENCE_PATH)
    hash256 = pd.read_parquet(ORIGINAL_PREDICTION)
    require_same_support(reference, hash256)
    prior_reg = json.loads(ORIGINAL_REGISTRATION.read_text())
    if prior_reg.get("candidate") != "original_hash256" or prior_reg.get("params") != PARAMS:
        raise ValueError("original_hash256 control registration differs")
    allowed = set(json.loads(FEATURES_JSON.read_text())["feature_sets"]["all"]) - {"feature_country"}
    frozen_folds, samples, supports = [], {}, []
    for fold in chronological_folds(keys.era.unique()):
        f = fold["fold"]
        manifest_path = MANIFESTS / f"fold_{f}_k512.json"
        manifest = json.loads(manifest_path.read_text())
        features = validate_selection_manifest(manifest, allowed_features=allowed,
            data_sha256=sources[str(DATA_PATH)], benchmark_sha256=sources[str(BENCHMARK_PATH)])
        if (len(features) != 512 or manifest["train_eras"] != fold["train_eras"]
                or manifest["validation_eras"] != fold["validation_eras"]
                or manifest["inputs"]["features_json_sha256"] != sources[str(FEATURES_JSON)]):
            raise ValueError("fold-local feature/fold contract changed")
        ranking = Path(manifest["ranking_path"])
        if sha256_file(ranking) != manifest["ranking_sha256"]:
            raise ValueError("ranking changed")
        sources[str(manifest_path)] = sha256_file(manifest_path)
        sources[str(ranking)] = manifest["ranking_sha256"]
        train_keys = keys.loc[keys.era.isin(fold["train_eras"]), ["id", "date"]]
        selected1024 = select_per_date_hash_keys(train_keys, 1024, seed=DEFAULT_SAMPLING_SEED)
        selected256 = select_per_date_hash_keys(train_keys, 256, seed=DEFAULT_SAMPLING_SEED)
        _validate_nested(selected256, selected1024)
        if set(selected1024.id).difference(train_keys.id):
            raise ValueError("hash1024 selection is not a subset of full support")
        prior_keys = ORIGINAL_DIR / "frozen" / f"fold_{f}_training_keys.parquet"
        _same_keys(selected256, pd.read_parquet(prior_keys), "existing hash256 key order differs")
        sources[str(prior_keys)] = sha256_file(prior_keys)
        support = keys.loc[keys.era.isin(fold["validation_eras"]), ["id", "era", TARGET]].copy()
        support["cv_fold"] = f
        require_same_support(reference.loc[reference.cv_fold.eq(f)], support)
        for frame in (reference, hash256):
            rows = frame.loc[frame.cv_fold.eq(f)]
            if not rows.feature_manifest_sha256.eq(manifest["manifest_sha256"]).all():
                raise ValueError("OOF feature manifest differs from frozen fold")
        if set(selected1024.id).intersection(support.id):
            raise ValueError("training and validation IDs overlap")
        samples[f], supports = selected1024, [*supports, support]
        frozen_folds.append({**fold, "features": features,
            "feature_manifest_sha256": manifest["manifest_sha256"],
            "full_train_rows": len(train_keys), "train_rows": len(selected1024),
            "hash256_train_rows": len(selected256), "validation_rows": len(support),
            "training_ids_sha256": selected_ids_sha256(selected1024),
            "hash256_ids_sha256": selected_ids_sha256(selected256)})
    support = pd.concat(supports, ignore_index=True)
    require_same_support(reference, support)
    for sub in ("configs", "models", "predictions", "results", "plots", "frozen", "logs"):
        (output / sub).mkdir()
    history = output / "source_history"
    history.mkdir()
    source_sha = sources[str(Path(__file__).resolve())]
    shutil.copyfile(Path(__file__).resolve(), history / f"{source_sha}.py")
    frozen_files = {}
    for f, selected in samples.items():
        path = output / "frozen" / f"fold_{f}_training_keys.parquet"
        selected.to_parquet(path, index=False)
        frozen_files[str(path)] = sha256_file(path)
    support_path = output / "frozen/validation_support.parquet"
    support.to_parquet(support_path, index=False)
    frozen_files[str(support_path)] = sha256_file(support_path)
    for name, path in ((REFERENCE_NAME, REFERENCE_PATH), (HASH256, ORIGINAL_PREDICTION)):
        copy = output / "predictions" / f"{name}.parquet"
        shutil.copyfile(path, copy)
        frozen_files[str(copy)] = sha256_file(copy)
    registration = {
        "version": "capacity-curve-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PREREGISTERED_NOT_FITTED", **STATUS, "candidate": CANDIDATE,
        "controls": list(CONTROLS), "params": PARAMS,
        "lightgbm_version": lgb.__version__, "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "sampling_version": HASH_SAMPLING_VERSION, "sampling_seed": DEFAULT_SAMPLING_SEED,
        "folds": frozen_folds, "sources_sha256": sources, "frozen_files_sha256": frozen_files,
        "contrasts": [{"candidate": c, "control": b} for c, b in CONTRASTS],
        "bootstrap": {"block_length": 13, "n_resamples": 4000, "seed": 20261117,
                      "confidence": 0.95, "bonferroni_confidence": 0.975},
        "stopping_rule": "Exactly one new 1024/date fit per fold (two total); no sweep, full-data refit or production action.",
        "limitations": [
            "All validation labels are consumed development data; intervals are not fresh confirmation.",
            "The 1024/date arm estimates the joint effect of count, membership, row order and LightGBM binning relative to hash256.",
            "The full control is historical OOF and the hash256 control is a previously completed consumed fit.",
            "Neutralized values use sampled 2,048-row support and are not official NCORR/NMMC.",
        ],
    }
    registration["registration_sha256"] = json_hash(registration)
    write_json(output / "PREREGISTRATION.json", registration)
    write_json(output / "configs" / f"{CANDIDATE}.json",
               {"params": PARAMS, "sampling_seed": DEFAULT_SAMPLING_SEED, "rows_per_date": 1024, **STATUS})
    print(json.dumps({"event": "prepared_no_training", "output": str(output),
                      "registration_sha256": registration["registration_sha256"],
                      "folds": [{k: f[k] for k in ("fold", "full_train_rows", "train_rows", "validation_rows")} for f in frozen_folds]}), flush=True)
    return registration


def load_registration(output, *, allow_archived_source=False):
    import lightgbm as lgb
    output = Path(output).resolve()
    data = json.loads((output / "PREREGISTRATION.json").read_text())
    unsigned = dict(data)
    declared = unsigned.pop("registration_sha256")
    if json_hash(unsigned) != declared or data["params"] != PARAMS:
        raise ValueError("preregistration or parameters changed")
    if (lgb.__version__ != data["lightgbm_version"] or np.__version__ != data["numpy_version"]
            or pd.__version__ != data["pandas_version"]):
        raise ValueError("prepared numerical runtime changed")
    for path, digest in {**data["sources_sha256"], **data["frozen_files_sha256"]}.items():
        if sha256_file(path) != digest:
            # Only a completed-artifact audit/report can use a registered source
            # snapshot. Training always requires the live code to match exactly.
            archive = output / "source_history" / f"{digest}.py"
            if (allow_archived_source and Path(path).resolve() == Path(__file__).resolve()
                    and archive.is_file() and sha256_file(archive) == digest):
                continue
            raise ValueError(f"frozen input changed: {path}")
    return data


def fit_fold(output, fold_number):
    import lightgbm as lgb
    output = Path(output).resolve()
    registration = load_registration(output)
    fold = next(f for f in registration["folds"] if f["fold"] == fold_number)
    model_path = output / "models" / f"{CANDIDATE}_fold{fold_number}.txt"
    pred_path = output / "predictions" / f"{CANDIDATE}_fold{fold_number}.parquet"
    record_path = output / "results" / f"fit_fold{fold_number}.json"
    if any(path.exists() for path in (model_path, pred_path, record_path)):
        raise FileExistsError("refusing to overwrite an attempted fold fit")
    write_json(output / "results" / f"fit_fold{fold_number}_attempt.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "fold": fold_number,
        "registration_sha256": registration["registration_sha256"],
    })
    started = time.monotonic()
    selected = pd.read_parquet(output / "frozen" / f"fold_{fold_number}_training_keys.parquet")
    if selected_ids_sha256(selected) != fold["training_ids_sha256"]:
        raise ValueError("frozen training ID order differs")
    support = pd.read_parquet(output / "frozen/validation_support.parquet")
    support = support.loc[support.cv_fold.eq(fold_number)].copy()
    train = read_selected(selected.id.tolist(), fold["features"])
    valid = read_selected(support.id.tolist(), fold["features"])
    valid["cv_fold"] = fold_number
    require_same_support(valid, support)
    if (len(train) != fold["train_rows"] or set(train.era.unique()) != set(fold["train_eras"])
            or int(train.era.max()) + 13 >= int(valid.era.min())
            or set(train.id).intersection(valid.id)):
        raise ValueError("training support or embargo differs")
    print(json.dumps({"event": "fit_start", "candidate": CANDIDATE, "fold": fold_number,
                      "train_rows": len(train), "validation_rows": len(valid)}), flush=True)
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(train[fold["features"]], train[TARGET])
    if model.n_estimators_ != 300:
        raise ValueError("fit did not produce the frozen 300 trees")
    del train
    gc.collect()
    prediction = model.predict(valid[fold["features"]])
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite predictions")
    model.booster_.save_model(str(model_path))
    if "[max_bin: 255]" not in model_path.read_text():
        raise ValueError("saved booster did not use max_bin=255")
    frame = valid[["id", "era", TARGET, "cv_fold"]].copy()
    frame["prediction"] = prediction
    frame["model_sha256"] = sha256_file(model_path)
    frame["feature_manifest_sha256"] = fold["feature_manifest_sha256"]
    frame.to_parquet(pred_path, index=False)
    record = {"candidate": CANDIDATE, "fold": fold_number, "train_rows": fold["train_rows"],
              "valid_rows": len(valid), "seconds": time.monotonic() - started,
              "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
              "training_ids_sha256": fold["training_ids_sha256"],
              "feature_manifest_sha256": fold["feature_manifest_sha256"], "model_sha256": sha256_file(model_path),
              "prediction_sha256": sha256_file(pred_path), "effective_max_bin": 255,
              "effective_num_trees": model.n_estimators_, "registration_sha256": registration["registration_sha256"]}
    write_json(record_path, record)
    print(json.dumps({"event": "fit_done", **record}), flush=True)


def _validated_fold(output, registration, fold):
    f = fold["fold"]
    record = json.loads((output / "results" / f"fit_fold{f}.json").read_text())
    model_path = output / "models" / f"{CANDIDATE}_fold{f}.txt"
    pred_path = output / "predictions" / f"{CANDIDATE}_fold{f}.parquet"
    if (sha256_file(model_path) != record["model_sha256"] or sha256_file(pred_path) != record["prediction_sha256"]
            or record["registration_sha256"] != registration["registration_sha256"]
            or record["training_ids_sha256"] != fold["training_ids_sha256"]
            or record["feature_manifest_sha256"] != fold["feature_manifest_sha256"]
            or record["train_rows"] != fold["train_rows"] or record["valid_rows"] != fold["validation_rows"]
            or record["effective_num_trees"] != 300 or record["effective_max_bin"] != 255):
        raise ValueError("completed fit provenance differs")
    frame = pd.read_parquet(pred_path)
    if (not frame.cv_fold.eq(f).all() or len(frame) != fold["validation_rows"]
            or not frame.feature_manifest_sha256.eq(fold["feature_manifest_sha256"]).all()
            or not frame.model_sha256.eq(record["model_sha256"]).all()
            or not np.isfinite(frame.prediction).all()):
        raise ValueError("completed fit OOF provenance differs")
    support = pd.read_parquet(output / "frozen/validation_support.parquet")
    require_same_support(frame, support.loc[support.cv_fold.eq(f)])
    return frame, record


def _require_summary_absent(output):
    paths = [output / "summary.json", output / "experiment.md", output / "results/summary_attempt.json",
             output / "predictions" / f"{CANDIDATE}.parquet", output / "plots/cumulative_corr_bmc.png"]
    for name in (CANDIDATE, *CONTROLS):
        paths.extend([output / "results" / f"{name}.json", output / "results" / f"{name}_per_era.csv"])
    if any(path.exists() for path in paths):
        raise FileExistsError("refusing to overwrite existing summary artifacts; use audit to verify them")


def summarize(output):
    output = Path(output).resolve()
    registration = load_registration(output, allow_archived_source=True)
    _require_summary_absent(output)
    pieces, records = [], []
    for fold in registration["folds"]:
        frame, record = _validated_fold(output, registration, fold)
        pieces.append(frame)
        records.append(record)
    frames = {CANDIDATE: pd.concat(pieces, ignore_index=True)}
    frames.update({name: pd.read_parquet(output / "predictions" / f"{name}.parquet") for name in CONTROLS})
    support = pd.read_parquet(output / "frozen/validation_support.parquet")
    for frame in frames.values():
        require_same_support(frame, support)
    write_json(output / "results/summary_attempt.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "registration_sha256": registration["registration_sha256"],
    })
    frames[CANDIDATE].to_parquet(output / "predictions" / f"{CANDIDATE}.parquet", index=False)
    benchmark = pd.read_parquet(BENCHMARK_PATH, columns=["id", "era", BENCHMARK])
    metrics, scores = {}, {}
    for name, frame in frames.items():
        scores[name] = per_era_scores(frame, benchmark)
        metrics[name] = evaluate_predictions(frame, benchmark)
        scores[name].to_csv(output / "results" / f"{name}_per_era.csv")
        write_json(output / "results" / f"{name}.json", metrics[name])
    contrasts = {}
    for candidate, baseline in CONTRASTS:
        a, b = scores[candidate], scores[baseline]
        contrasts[f"{candidate}_minus_{baseline}"] = {
            "bmc_delta": moving_block_bootstrap_delta(a.bmc, b.bmc, block_length=13, n_resamples=4000, seed=20261117),
            "bmc_bonferroni": moving_block_bootstrap_delta(a.bmc, b.bmc, block_length=13, n_resamples=4000, seed=20261117, confidence=.975),
            "fold_deltas": {str(f): float((g.bmc - b.loc[g.index, "bmc"]).mean()) for f, g in a.groupby("cv_fold")},
            "corr_mean_delta": float((a["corr"] - b["corr"]).mean()),
            "last_200_bmc_delta": float((a.bmc - b.bmc).tail(200).mean()),
        }
    summary = {"status": "CONSUMED_DEVELOPMENT_DIAGNOSTIC", **STATUS,
               "registration_sha256": registration["registration_sha256"], "scores": metrics,
               "contrasts": contrasts, "fits": records, "support_rows": len(support),
               "support_eras": int(support.era.nunique()), "limitations": registration["limitations"]}
    write_json(output / "summary.json", summary)
    _report(output, summary, scores)
    return summary


def _report(output, summary, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for name, frame in scores.items():
        for ax, metric in zip(axes, ("corr", "bmc")):
            ax.plot(frame.index.astype(int), frame[metric].cumsum(), label=name, linewidth=1.2)
            ax.set_ylabel("Cumulative " + metric.upper() + (" proxy" if metric == "bmc" else ""))
            ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Era (consumed development)")
    fig.tight_layout()
    fig.savefig(output / "plots/cumulative_corr_bmc.png", dpi=150)
    plt.close(fig)
    lines = ["# Capacity curve diagnostic", "", "One new original-parameter 1,024/date fit per fold; historical full and original hash256 are frozen controls.", "",
             "| Model | CORR | BMC proxy | Last 200 BMC | Benchmark Spearman | BMC drawdown |", "|---|---:|---:|---:|---:|---:|"]
    for name, metric in summary["scores"].items():
        lines.append(f"| {name} | {metric['corr_mean']:.6f} | {metric['bmc_mean']:.6f} | {metric['bmc_last_200_eras']['mean']:.6f} | {metric['spearman_with_benchmark_mean']:.6f} | {metric['bmc']['max_drawdown']:.6f} |")
    lines += ["", "| Contrast | Delta BMC | 95% interval | Bonferroni 97.5% interval | Fold deltas |", "|---|---:|---|---|---|"]
    for name, contrast in summary["contrasts"].items():
        lines.append(f"| {name} | {contrast['bmc_delta']['mean_delta']:+.6f} | {contrast['bmc_delta']['interval']} | {contrast['bmc_bonferroni']['interval']} | {contrast['fold_deltas']} |")
    lines += ["", "![Cumulative scores](plots/cumulative_corr_bmc.png)", "", *summary["limitations"], "", "No production promotion, upload or stake is part of this runner.", ""]
    (output / "experiment.md").write_text("\n".join(lines))


def run(output):
    output = Path(output).resolve()
    registration = load_registration(output)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    for fold in registration["folds"]:
        if (output / "results" / f"fit_fold{fold['fold']}.json").exists():
            _validated_fold(output, registration, fold)
            continue
        partial_paths = [output / "results" / f"fit_fold{fold['fold']}_attempt.json",
                         output / "models" / f"{CANDIDATE}_fold{fold['fold']}.txt",
                         output / "predictions" / f"{CANDIDATE}_fold{fold['fold']}.parquet"]
        if any(path.exists() for path in partial_paths):
            raise FileExistsError("incomplete attempted fold requires audit; refusing to fit again")
        subprocess.run([sys.executable, "-m", "competition.capacity_curve_diagnostic", "fit-fold",
                        "--output-dir", str(output), "--fold", str(fold["fold"])],
                       cwd=ROOT, env=env, check=True, timeout=900)
    return summarize(output)


def audit(output):
    """Verify registered inputs, saved fits and combined OOF without mutation."""
    output = Path(output).resolve()
    registration = load_registration(output, allow_archived_source=True)
    fits = [_validated_fold(output, registration, fold) for fold in registration["folds"]]
    combined = pd.read_parquet(output / "predictions" / f"{CANDIDATE}.parquet")
    expected = pd.concat([frame for frame, _ in fits], ignore_index=True)
    try:
        pd.testing.assert_frame_equal(combined, expected, check_exact=True)
    except AssertionError as error:
        raise ValueError("combined predictions differ from saved folds") from error
    summary = json.loads((output / "summary.json").read_text())
    if (summary["registration_sha256"] != registration["registration_sha256"]
            or summary["fits"] != [record for _, record in fits]):
        raise ValueError("summary fit provenance differs")
    result = {"status": "AUDIT_PASSED_NO_WRITES", "registration_sha256": registration["registration_sha256"],
              "registered_source_sha256": registration["sources_sha256"].get(str(Path(__file__).resolve())),
              "live_source_sha256": sha256_file(Path(__file__).resolve()),
              "folds": len(fits), "rows": len(combined), "eras": int(combined.era.nunique()),
              "official_nmmc": None, "production_promotion": False}
    print(json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "summarize", "fit-fold", "audit"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.output_dir)
    elif args.command == "run":
        run(args.output_dir)
    elif args.command == "summarize":
        summarize(args.output_dir)
    elif args.command == "audit":
        audit(args.output_dir)
    elif args.fold is None:
        parser.error("fit-fold requires --fold")
    else:
        fit_fold(args.output_dir, args.fold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
