"""Fit a frozen ensemble before 2024 and open its full-universe holdout once."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import time

import numpy as np
import pandas as pd

from competition.portable_predict import export_lgbm, export_ridge, export_torch, make_predict, predict_component, save_bundle
from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores

ROOT = Path(__file__).resolve().parents[1]
TARGET = "target_jupiter_60"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_holdout_manifest(holdout_path, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("status") != "complete" or manifest.get("data_version") != "v6.0":
        raise ValueError("A complete v6.0 prepared-data manifest is required")
    holdout_spec = manifest["outputs"]["holdout_locked"]
    expected_path = (Path(manifest_path).parent / holdout_spec["file"]).resolve()
    if Path(holdout_path).resolve() != expected_path:
        raise ValueError("Holdout path must match the file registered in the prepared-data manifest")
    holdout_hash = file_hash(holdout_path)
    if holdout_hash != holdout_spec["sha256"]:
        raise ValueError("Locked holdout file hash differs from the prepared-data manifest")
    return manifest, holdout_spec, holdout_hash, file_hash(manifest_path)


def validate_holdout_frame(holdout, holdout_spec):
    if holdout.empty or holdout.id.duplicated().any():
        raise ValueError("Holdout rows must be nonempty and have unique ids")
    rows_by_date = {str(date): int(count) for date, count in holdout.groupby("date", sort=False).size().items()}
    if (len(holdout) != holdout_spec["rows"] or len(rows_by_date) != holdout_spec["dates"]
            or rows_by_date != holdout_spec["rows_by_date"]):
        raise ValueError("Loaded holdout rows/dates differ from the locked prepared-data manifest")


def load_config(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.suffix == ".json" else runpy.run_path(str(path))["CONFIG"]


def fit_components(train, frozen, features):
    """Reconstruct a frozen recipe; caller enforces its chronological cutoff."""
    labels = train[TARGET].to_numpy(dtype=float)
    if not np.isfinite(labels).all() or not train[TARGET].between(0, 1).all():
        raise ValueError("Training labels must be finite finalized values in [0,1]")
    cap = int(frozen["final_fit"]["max_train_samples"])
    if len(train) > cap:
        indices = np.random.default_rng(frozen["final_fit"]["sample_seed"]).choice(len(train), cap, replace=False)
        train = train.iloc[np.sort(indices)].reset_index(drop=True)
    components, weights, fits = [], [], []
    tree_weight, neural_weight = frozen["tree_weight"], frozen["neural_weight"]
    if tree_weight:
        from competition.tree_research import build_research_model
        selection = frozen["tree_selection"]
        config_path = selection.get("config_path") or selection.get("selected_config")
        if not config_path:
            raise ValueError("Tree frozen selection must supply config_path")
        if selection.get("config_sha256") != file_hash(config_path):
            raise ValueError("Tree config hash differs from the frozen selection metadata")
        config = load_config(config_path)
        columns = [name for name in features[config["data"]["feature_set"]]
                   if pd.api.types.is_numeric_dtype(train[name])]
        if (config["data"]["feature_set"] != selection.get("feature_set")
                or config["model"]["params"] != selection.get("model_params")
                or columns != selection.get("numeric_feature_order")):
            raise ValueError("Tree config parameters or feature order differ from the frozen selection")
        model = build_research_model(config["model"]["type"], config["model"]["params"],
                                     config["model"], feature_cols=columns)
        begin = time.perf_counter()
        model.fit(train[columns], train[TARGET])
        if config["model"]["type"] == "LGBMRegressor":
            component = export_lgbm(model, columns)
        elif config["model"]["type"] == "RidgeControl":
            imputer, scaler, ridge = model.model.steps[0][1], model.model.steps[1][1], model.model.steps[2][1]
            component = export_ridge(ridge, columns)
            component["coef"] = np.asarray(ridge.coef_, dtype=float) / scaler.scale_
            component["intercept"] = float(ridge.intercept_ - component["coef"] @ scaler.mean_)
            component["impute_values"] = imputer.statistics_.copy()
        else:
            raise ValueError("Unsupported frozen control type")
        np.testing.assert_allclose(model.predict(train[columns].iloc[:2048]),
                                   predict_component(component, train.iloc[:2048]), rtol=1e-6, atol=1e-7)
        components.append(component)
        weights.append(tree_weight)
        fits.append({"type": config["model"]["type"], "features": len(columns), "rows": len(train),
                     "fit_seconds": time.perf_counter() - begin, "params": config["model"]["params"]})
        print(json.dumps({"fitted": "tree", **fits[-1]}), flush=True)
        del model
    if neural_weight:
        from agents.code.modeling.models.torch_tabular_regressor import TorchTabularRegressor
        selection = frozen["neural_selection"]
        config_path = selection.get("config_path")
        if not config_path or selection.get("config_sha256") != file_hash(config_path):
            raise ValueError("Neural config hash differs from the frozen selection metadata")
        neural_config = load_config(config_path)
        if (neural_config["data"]["feature_set"] != selection["feature_set"]
                or neural_config["model"]["params"] != selection["params"]):
            raise ValueError("Neural config parameters differ from the frozen selection")
        columns = features[selection["feature_set"]]
        seeds = selection["ensemble_seeds"]
        for seed in seeds:
            params = dict(selection["params"], random_state=seed)
            model = TorchTabularRegressor(feature_cols=columns, **params)
            begin = time.perf_counter()
            model.fit(train[columns], train[TARGET])
            component = export_torch(model)
            np.testing.assert_allclose(model.predict(train[columns].iloc[:2048]),
                                       predict_component(component, train.iloc[:2048]), rtol=1e-4, atol=2e-6)
            components.append(component)
            weights.append(neural_weight / len(seeds))
            fits.append({"type": "neural", "seed": seed, "features": len(columns), "rows": len(train),
                         "fit_seconds": time.perf_counter() - begin, "params": params})
            print(json.dumps({"fitted": "neural", **fits[-1]}), flush=True)
            del model
    return components, weights, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-ensemble", type=Path, required=True)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--holdout-data", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--features-json", type=Path, required=True)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "storage/datasets/v6.0/prepared/manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "evaluation_started.json").exists():
        raise FileExistsError("Preserve the one-time evaluation; do not silently refit or reopen this holdout")
    frozen = json.loads(args.frozen_ensemble.read_text())
    if not frozen.get("development_quality_gate") or frozen.get("locked_holdout_scored"):
        raise ValueError("A positive development selection frozen before holdout evaluation is required")
    digest = hashlib.sha256(args.frozen_ensemble.read_bytes()).hexdigest()
    manifest, holdout_spec, holdout_hash, manifest_hash = validate_holdout_manifest(
        args.holdout_data, args.manifest)
    started = pd.Timestamp.now(tz="UTC").isoformat()
    recipe = {"frozen_selection_sha256": digest, "started_utc": started,
              "training_data": str(args.training_data.resolve()), "training_cutoff": "2023-09-29",
              "holdout_data": str(args.holdout_data.resolve()), "holdout_start": "2024-01-05",
              "holdout_end": "2026-07-31", "selection_was_frozen": True,
              "holdout_sha256": holdout_hash, "prepared_manifest_sha256": manifest_hash,
              "expected_holdout_rows": holdout_spec["rows"], "expected_holdout_dates": holdout_spec["dates"],
              "final_fit": frozen["final_fit"]}
    write_json(output / "evaluation_started.json", recipe)
    train = pd.read_parquet(args.training_data)
    if train.empty or train.date.max() > recipe["training_cutoff"] or train.id.duplicated().any():
        raise ValueError("Training data violates the frozen date/key boundary")
    features = json.loads(args.features_json.read_text())["feature_sets"]
    components, weights, fits = fit_components(train, frozen, features)
    bundle_dir = output / "inference_bundle"
    save_bundle(components, weights, bundle_dir, metadata={**recipe, "fit_records": fits,
                "target": TARGET, "data_version": "v6.0", "purpose": "frozen historical evaluation candidate"})
    del train
    holdout = pd.read_parquet(args.holdout_data)
    if (holdout.date.min() < recipe["holdout_start"]
            or holdout.date.max() > recipe["holdout_end"]):
        raise ValueError("Holdout data violates the fixed date/key boundary")
    validate_holdout_frame(holdout, holdout_spec)
    benchmark = pd.read_parquet(args.benchmark)
    predictor = make_predict(components, weights)
    begin = time.perf_counter()
    predicted = predictor(holdout, None)
    if not predicted.index.equals(holdout.index):
        raise ValueError("Inference changed input index alignment")
    predictions = holdout[["id", "date", "numerai_ticker", "era", TARGET]].copy()
    predictions["prediction"] = predicted.prediction.to_numpy()
    predictions.to_parquet(output / "holdout_predictions.parquet", index=False, compression="zstd")
    summary = evaluate_predictions(predictions, benchmark)
    scores = per_era_scores(predictions, benchmark)
    scores.to_csv(output / "holdout_per_era.csv")
    baseline = predictions.copy()
    baseline["prediction"] = benchmark.set_index("id").loc[baseline.id, "lgbm_jupiter_60"].to_numpy()
    baseline_summary = evaluate_predictions(baseline, benchmark)
    baseline_scores = per_era_scores(baseline, benchmark)
    report = {"candidate": summary, "official_benchmark": baseline_summary,
              "absolute_bmc_block_bootstrap": moving_block_bootstrap_delta(scores.bmc),
              "corr_delta_vs_benchmark_block_bootstrap": moving_block_bootstrap_delta(scores["corr"], baseline_scores["corr"]),
              "positive_holdout_corr_and_bmc": summary["corr_mean"] > 0 and summary["bmc_mean"] > 0,
              "prediction_seconds": time.perf_counter() - begin, "fit_records": fits,
              "frozen_selection_sha256": digest, "completed_utc": pd.Timestamp.now(tz="UTC").isoformat(),
              "full_cross_sections": True, "used_for_parameter_selection": False,
              "actual_tournament_mmc_measured": False, "deployed": False}
    write_json(output / "holdout_metrics.json", report)
    # Preserve a realistic, multi-date fixture for independent Python 3.13 packaging tests.
    dates = sorted(holdout.date.unique())[:3]
    smoke = holdout.loc[holdout.date.isin(dates)].copy()
    smoke = smoke.set_index(["date", "numerai_ticker"], drop=False)
    smoke.to_parquet(output / "packaging_features.parquet")
    predictor(smoke, None).to_parquet(output / "packaging_expected.parquet")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for name, frame in (("Frozen candidate", scores), ("Official benchmark", baseline_scores)):
        axes[0].plot(frame.index, frame["corr"].cumsum(), label=name)
        axes[1].plot(frame.index, frame["bmc"].cumsum(), label=name)
    axes[0].set_ylabel("Cumulative Numerai CORR")
    axes[1].set_ylabel("Cumulative single-benchmark BMC")
    axes[1].set_xlabel("Weekly era; locked 2024–July 2026 holdout")
    for axis in axes:
        axis.axhline(0, color="grey", linewidth=0.7)
        axis.legend()
        axis.grid(alpha=0.2)
    figure.savefig(output / "holdout.png", dpi=180)
    plt.close(figure)
    text = ["# 冻结模型：完整截面留出检验", "", f"完成时间：{report['completed_utc']}", "",
            "模型和权重在评价前冻结；训练仅到 2023-09-29，留出区间为 2024-01-05 至 2026-07-31。", "",
            "| 模型 | CORR | BMC | 近期 BMC | CORR Sharpe |", "|---|---:|---:|---:|---:|"]
    for name, metrics in (("冻结候选", summary), ("官方单模型 benchmark", baseline_summary)):
        text.append(f"| {name} | {metrics['corr_mean']:.6f} | {metrics['bmc_mean']:.6f} | {metrics['bmc_last_200_eras']['mean']:.6f} | {metrics['corr']['sharpe']:.3f} |")
    text.extend(["", f"完整评价覆盖：{summary['coverage']['prediction_rows']:,} 行、{summary['coverage']['n_eras']} 个日期，benchmark 覆盖率 100%。", "",
                 f"绝对 BMC 的 13 周块 bootstrap：`{json.dumps(report['absolute_bmc_block_bootstrap'])}`。", "",
                 "![留出期累计 CORR 与 BMC](holdout.png)", "",
                 "这是真实历史留出检验，尚未衡量实际 Meta Model 的 MMC，也不等于实时排名或未来收益。不能根据此留出结果继续调参后仍将它称为独立留出。", "",
                 "可移植数组与模型文本保存在 `inference_bundle/`；正式 pickle 必须在匹配的 Python 3.13 环境构建并另行验证。", ""])
    (output / "experiment.md").write_text("\n".join(text))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
