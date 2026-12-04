from __future__ import annotations

import unittest

import numpy as np
import pandas as pd


class TestTabMRegressor(unittest.TestCase):
    def test_registered_tabm_candidate_has_finite_deterministic_predictions(self):
        from agents.code.modeling.utils.model_factory import build_model

        rng = np.random.default_rng(123)
        values = rng.integers(0, 5, (256, 8)).astype(np.float32)
        names = [f"feature_{i}" for i in range(values.shape[1])]
        X = pd.DataFrame(values, columns=names)
        y = 0.5 + 0.04 * (values[:, 0] - values[:, 1])
        params = {
            "ensemble_size": 4,
            "width": 16,
            "depth": 1,
            "dropout": 0.0,
            "epochs": 3,
            "batch_size": 64,
            "learning_rate": 0.01,
            "n_threads": 1,
            "random_state": 7,
        }
        first = build_model("TabMRegressor", params, feature_cols=names)
        second = build_model("TabMRegressor", params, feature_cols=names)
        first.fit(X, y)
        second.fit(X, y)
        predictions = first.predict(X)
        np.testing.assert_array_equal(predictions, second.predict(X))
        self.assertEqual(predictions.shape, (len(X),))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertGreater(first.parameter_count_, 0)

    def test_tabm_requires_multiple_heads(self):
        from agents.code.modeling.utils.model_factory import build_model

        with self.assertRaises(ValueError, msg="TabM requires ensemble_size >= 2"):
            build_model("TabMRegressor", {"ensemble_size": 1}, feature_cols=["f"])


if __name__ == "__main__":
    unittest.main()
