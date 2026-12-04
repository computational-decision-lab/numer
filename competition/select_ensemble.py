"""Select a small, predeclared rank-blend grid using development OOF only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from competition.scoring import evaluate_predictions, moving_block_bootstrap_delta, per_era_scores

TARGET = "target_jupiter_60"
BENCHMARK = "lgbm_jupiter_60"
WEIGHTS = (0.0, 0.20, 0.25, 0.5, 0.75, 1.0)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aligned_inputs(tree_path, neural_path):
    tree, neural = pd.read_parquet(tree_path), pd.read_parquet(neural_path)
    for name, frame in (("tree", tree), ("neural", neural)):
        if frame.id.duplicated().any() or frame.empty:
            raise ValueError(f"{name} predictions have duplicate ids or are empty")
        if not frame.era.astype(int).between(836, 1096).all():
            raise ValueError("Selection may only access the predeclared 2019–2023 development OOF")
    if len(tree) != len(neural) or len(set(tree.id).symmetric_difference(neural.id)):
        raise ValueError("Both components must have identical OOF support; use comparable scale runs")
    neural = neural.set_index("id").loc[tree.id].reset_index()
    for column in ("era", TARGET, "cv_fold"):
        if column in tree and column in neural and not np.array_equal(tree[column], neural[column]):
            raise ValueError(f"Components disagree on {column}")
    return tree, neural


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-predictions", type=Path, required=True)
    parser.add_argument("--neural-predictions", type=Path, required=True)
    parser.add_argument("--tree-selection", type=Path, required=True)
    parser.add_argument("--neural-selection", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    frozen_path = output / "frozen_ensemble.json"
    if frozen_path.exists():
        raise FileExistsError("This selection is already frozen; preserve it for final evaluation")
    tree_selection = json.loads(args.tree_selection.read_text())
    neural_selection = json.loads(args.neural_selection.read_text())
    for name, path, selection in (("tree", args.tree_predictions, tree_selection),
                                  ("neural", args.neural_predictions, neural_selection)):
        declared_path = selection.get("development_predictions")
        expected_hash = selection.get("development_prediction_sha256")
        if not declared_path or Path(declared_path).resolve() != path.resolve():
            raise ValueError(f"{name} OOF path differs from its frozen selection metadata")
        if not expected_hash or file_hash(path) != expected_hash:
            raise ValueError(f"{name} OOF hash differs from its frozen selection metadata")
    if neural_selection.get("development_prediction_semantics") != "mean_within_date_percentile_rank_across_seeds":
        raise ValueError("Neural OOF semantics must identify the frozen equal-weight seed rank average")
    tree, neural = aligned_inputs(args.tree_predictions, args.neural_predictions)
    benchmark = pd.read_parquet(args.benchmark)
    rank_tree = tree.groupby("era").prediction.rank(method="average", pct=True)
    rank_neural = neural.prediction.to_numpy(dtype=float)
    if not np.isfinite(rank_neural).all() or np.any(rank_neural < 0) or np.any(rank_neural > 1):
        raise ValueError("Neural OOF must contain the mean within-date percentile ranks of its frozen seeds")
    summaries, scores, rows = {}, {}, []
    predictions_dir = output / "predictions"
    predictions_dir.mkdir(exist_ok=True)
    for weight in WEIGHTS:
        name = f"neural_weight_{weight:.2f}"
        frame = tree.copy()
        mixed = (1 - weight) * rank_tree.to_numpy() + weight * rank_neural
        frame["prediction"] = pd.Series(mixed, index=frame.index).groupby(frame.era, sort=False).rank(
            method="average", pct=True).to_numpy()
        summary = evaluate_predictions(frame, benchmark)
        per_era = per_era_scores(frame, benchmark)
        summary["neural_weight"] = weight
        summary["tree_weight"] = 1 - weight
        summary["development_quality_gate"] = bool(
            summary["corr_mean"] > 0 and summary["bmc_mean"] > 0
            and summary["bmc_last_200_eras"]["mean"] > 0
            and all(fold["corr_mean"] > 0 for fold in summary.get("per_fold", {}).values())
        )
        frame.to_parquet(predictions_dir / f"{name}.parquet", index=False, compression="zstd")
        per_era.to_csv(output / f"{name}_per_era.csv")
        summaries[name], scores[name] = summary, per_era
        rows.append({"name": name, "neural_weight": weight, "corr_mean": summary["corr_mean"],
                     "bmc_mean": summary["bmc_mean"],
                     "bmc_last_200_eras": summary["bmc_last_200_eras"]["mean"],
                     "corr_sharpe": summary["corr"]["sharpe"],
                     "bmc_max_drawdown": summary["bmc"]["max_drawdown"],
                     "spearman_with_benchmark": summary["spearman_with_benchmark_mean"],
                     "quality_gate": summary["development_quality_gate"]})
    eligible = [name for name, result in summaries.items() if result["development_quality_gate"]]
    pool = eligible or list(summaries)
    winner = max(pool, key=lambda name: (summaries[name]["bmc_last_200_eras"]["mean"],
                                         summaries[name]["bmc_mean"]))
    official = tree.copy()
    official["prediction"] = benchmark.set_index("id").loc[tree.id, BENCHMARK].to_numpy()
    scores["official_benchmark"] = per_era_scores(official, benchmark)
    benchmark_metrics = evaluate_predictions(official, benchmark)
    baseline = "neural_weight_0.00"
    paired = moving_block_bootstrap_delta(scores[winner].bmc, scores[baseline].bmc)
    absolute = moving_block_bootstrap_delta(scores[winner].bmc)
    source_paths = {"tree_predictions": args.tree_predictions, "neural_predictions": args.neural_predictions,
                    "tree_selection": args.tree_selection, "neural_selection": args.neural_selection,
                    "benchmark": args.benchmark}
    frozen = {
        "selected_name": winner, "target": TARGET, "benchmark_proxy": BENCHMARK,
        "neural_weight": summaries[winner]["neural_weight"],
        "tree_weight": summaries[winner]["tree_weight"],
        "development_quality_gate": bool(eligible),
        "selection_rule": "Positive development CORR/BMC and per-fold CORR, then last-200 BMC; full BMC tiebreak",
        "predeclared_neural_weights": list(WEIGHTS),
        "rank_rule": "Rank each NN seed by date and average seed ranks; blend with date-ranked tree; rank final blend by date",
        "development_last_era": 1096, "holdout_start": "2024-01-05", "holdout_end": "2026-07-31",
        "holdout_training_cutoff": "2023-09-29", "embargo_calendar_weeks": 13,
        "final_fit": {"max_train_samples": 400000, "sample_seed": 1337,
                      "training_date_limit": "2023-09-29", "fit_seeds_from_neural_selection": True},
        "frozen_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "source_files": {name: {"path": str(path.resolve()), "sha256": file_hash(path)}
                         for name, path in source_paths.items()},
        "tree_selection": tree_selection,
        "neural_selection": neural_selection,
        "selected_development_metrics": summaries[winner],
        "official_benchmark_development_metrics": benchmark_metrics,
        "paired_bmc_delta_vs_tree_block_bootstrap": paired,
        "absolute_bmc_block_bootstrap": absolute,
        "locked_holdout_scored": False, "release_approved": False,
        "limitations": ["Jupiter BMC against one benchmark is not actual tournament MMC or payout",
                        "Development OOF is cross-sectionally sampled; confirm on full cross sections",
                        "Bootstrap intervals are not corrected for model/hyperparameter selection"],
    }
    # Exclusive creation prevents a later rerun silently changing the frozen winner.
    with frozen_path.open("x") as stream:
        json.dump(frozen, stream, indent=2, allow_nan=False)
        stream.write("\n")
    (output / "development_metrics.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    pd.DataFrame(rows).to_csv(output / "leaderboard.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for name in dict.fromkeys(["official_benchmark", baseline, "neural_weight_1.00", winner]):
        label = name.replace("neural_weight_", "NN weight ")
        axes[0].plot(scores[name].index, scores[name]["corr"].cumsum(), label=label)
        axes[1].plot(scores[name].index, scores[name]["bmc"].cumsum(), label=label)
    axes[0].set_ylabel("Cumulative Numerai CORR")
    axes[1].set_ylabel("Cumulative benchmark contribution")
    axes[1].set_xlabel("Weekly era; 2019–2023 development only")
    for axis in axes:
        axis.axhline(0, color="grey", linewidth=0.7)
        axis.legend()
        axis.grid(alpha=0.2)
    figure.savefig(output / "development_ensemble.png", dpi=180)
    plt.close(figure)
    table = ["| NN weight | CORR | BMC | Last 200 BMC | CORR Sharpe |", "|---:|---:|---:|---:|---:|"]
    for row in rows:
        table.append(f"| {row['neural_weight']:.2f} | {row['corr_mean']:.6f} | {row['bmc_mean']:.6f} | {row['bmc_last_200_eras']:.6f} | {row['corr_sharpe']:.3f} |")
    report = "\n".join([
        "# 冻结集成：开发集报告", "", f"冻结时间：{frozen['frozen_utc']}", "",
        "在相同 OOF 日期和股票键上，只比较预先限定的五个树/神经网络排名权重。没有读取最终留出成绩。", "",
        *table, "", f"选中 `{winner}`。开发集质量门槛：`{bool(eligible)}`。", "",
        f"相对树模型的 BMC 日期均值增量及 13 周块 bootstrap：`{json.dumps(paired)}`。", "",
        "选择只使用 2019–2023 年开发期；2024-01-05 至 2026-07-31 仍用于冻结后的最终检验。", "",
        "![开发期累计 CORR 与 BMC](development_ensemble.png)", "",
        "BMC 对标单个 LightGBM benchmark，不代表实际 Meta Model 的 MMC 或未来收益。采样股票截面的分数也不等同完整比赛分数。", "",
        "原模型实验、参数、种子、输入文件哈希和选中权重均记录在 `frozen_ensemble.json`。", "",
    ])
    (output / "experiment.md").write_text(report)
    print(json.dumps({"frozen_selection": str(frozen_path), "winner": winner,
                      "development_metrics": summaries[winner], "bmc_delta_vs_tree": paired}, indent=2))


if __name__ == "__main__":
    main()
