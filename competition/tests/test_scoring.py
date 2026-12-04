"""Synthetic checks only: no tournament data or locked holdout is loaded."""
import json
import unittest

import numpy as np
import pandas as pd
from numerai_tools.scoring import correlation_contribution, numerai_corr

from competition.scoring import (
    evaluate_predictions, max_drawdown, moving_block_bootstrap_delta, per_era_scores,
)


class TestScoring(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.pred = pd.DataFrame({
            "id": [f"synthetic-{i}" for i in range(80)],
            "era": np.repeat([1, 2, 3, 4], 20),
            "target_jupiter_60": np.tile(np.repeat(np.linspace(0, 1, 5), 4), 4),
            "prediction": rng.normal(size=80),
            "cv_fold": np.repeat([0, 1], 40),
        })
        self.bench = self.pred[["id", "era"]].copy()
        self.bench["lgbm_jupiter_60"] = rng.normal(size=80)

    def test_shuffled_alignment_matches_official_scores(self):
        result = per_era_scores(self.pred.sample(frac=1, random_state=2),
                                self.bench.sample(frac=1, random_state=3))
        for era, group in self.pred.groupby("era"):
            bench = self.bench.set_index("id").loc[group.id, "lgbm_jupiter_60"]
            bench.index = group.index
            expected_corr = numerai_corr(group[["prediction"]], group.target_jupiter_60.copy()).iloc[0]
            expected_bmc = correlation_contribution(group[["prediction"]], bench,
                                                    group.target_jupiter_60.copy()).iloc[0]
            self.assertAlmostEqual(result.loc[era, "corr"], expected_corr)
            self.assertAlmostEqual(result.loc[era, "bmc"], expected_bmc)
            self.assertAlmostEqual(result.loc[era, "spearman_with_benchmark"],
                                   group.prediction.corr(bench, method="spearman"))
        summary = evaluate_predictions(self.pred, self.bench)
        self.assertEqual(summary["coverage"]["prediction_rows"], 80)
        self.assertEqual(summary["coverage"]["fraction"], 1.0)
        self.assertEqual(set(summary["per_fold"]), {"0", "1"})
        self.assertAlmostEqual(summary["bmc_last_200_eras"]["mean"], summary["bmc_mean"])
        json.dumps(summary, allow_nan=False)

    def test_missing_duplicate_and_mismatched_benchmark_fail(self):
        for benchmark, message in (
            (self.bench.iloc[1:], "coverage"),
            (pd.concat([self.bench, self.bench.iloc[[0]]]), "duplicate"),
            (self.bench.assign(era=99), "eras"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                evaluate_predictions(self.pred, benchmark)

    def test_invalid_predictions_and_targets_fail_without_dropping(self):
        cases = [
            (pd.concat([self.pred, self.pred.iloc[[0]]]), "duplicate"),
            (self.pred.assign(prediction=np.nan), "nonfinite"),
            (self.pred.assign(target_jupiter_60=-1), "finalized"),
        ]
        for predictions, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                evaluate_predictions(predictions, self.bench)

    def test_initial_loss_is_part_of_drawdown(self):
        self.assertAlmostEqual(max_drawdown([-0.2, 0.1, -0.3, 0.5]), 0.4)
        self.assertEqual(max_drawdown([-0.2]), 0.2)
        self.assertEqual(max_drawdown([0.2, 0.3]), 0.0)

    def test_bootstrap_is_paired_and_deterministic(self):
        rng = np.random.default_rng(1)
        baseline = pd.Series(rng.normal(size=100), index=np.arange(1, 101))
        candidate = baseline + pd.Series(rng.normal(0.01, 0.03, 100), index=baseline.index)
        first = moving_block_bootstrap_delta(candidate, baseline.sample(frac=1, random_state=2), seed=123)
        second = moving_block_bootstrap_delta(candidate - baseline, seed=123)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["mean_delta"], (candidate - baseline).mean())
        self.assertLess(first["interval"][0], first["interval"][1])
        with self.assertRaisesRegex(ValueError, "matching era support"):
            moving_block_bootstrap_delta(candidate, baseline.iloc[1:])


if __name__ == "__main__":
    unittest.main()
