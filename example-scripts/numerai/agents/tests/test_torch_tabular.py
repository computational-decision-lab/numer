from __future__ import annotations

import importlib.util
import unittest

import numpy as np
import pandas as pd

from agents.code.modeling.utils.model_data import normalize_x_groups


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch is not installed")
class TestTorchTabular(unittest.TestCase):
    def test_architectures_learn_and_ignore_metadata(self):
        from agents.code.modeling.utils.model_factory import build_model

        rng = np.random.default_rng(12)
        values = rng.integers(0, 5, (256, 8)).astype(np.float32)
        names = [f"feature_{i}" for i in range(8)]
        X = pd.DataFrame(values, columns=names)
        y = 0.5 + 0.04 * (values[:, 0] - values[:, 1])
        X["era"], X["benchmark"], X["target"] = 1, y, y
        for architecture in ["linear", "mlp", "resnet", "gated", "cross"]:
            with self.subTest(architecture=architecture):
                model = build_model("TorchTabularRegressor", {
                    "architecture": architecture, "width": 16, "depth": 1,
                    "dropout": 0, "epochs": 25, "batch_size": 128,
                    "learning_rate": 0.02, "n_threads": 1,
                }, feature_cols=names)
                model.fit(X, y)
                predictions = model.predict(X)
                self.assertEqual(predictions.shape, (256,))
                self.assertTrue(np.isfinite(predictions).all())
                self.assertGreater(np.corrcoef(predictions, y)[0, 1], 0.9)
                changed = X.copy()
                changed[["era", "benchmark", "target"]] = -1000
                np.testing.assert_array_equal(predictions, model.predict(changed))

    def test_seed_reproduces_predictions(self):
        from agents.code.modeling.models.torch_tabular_regressor import TorchTabularRegressor

        X = np.random.default_rng(123).integers(0, 5, (96, 6)).astype(np.float32)
        y = np.linspace(0, 1, len(X), dtype=np.float32)
        predictions = []
        for _ in range(2):
            model = TorchTabularRegressor(width=16, epochs=3, n_threads=1, batch_size=32)
            predictions.append(model.fit(X, y).predict(X))
        np.testing.assert_array_equal(*predictions)

    def test_categories_are_learned_only_on_training_rows(self):
        from agents.code.modeling.models.torch_tabular_regressor import TorchTabularRegressor

        X = pd.DataFrame({"bin": [0, 1, 2, 3, 4, 2], "country": ["US", "GB", "US", "GB", "US", None]})
        model = TorchTabularRegressor(feature_cols=["bin", "country"], width=8, epochs=1, n_threads=1)
        model.fit(X, np.array([0, .25, .5, .75, 1, .5]))
        schema = model.categorical_features_.copy()
        prediction = model.predict(pd.DataFrame({"bin": [2], "country": ["NEW_COUNTRY"]}))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertEqual(model.categorical_features_, schema)
        self.assertNotIn("NEW_COUNTRY", schema["country"])


class TestFeatureGroups(unittest.TestCase):
    def test_explicit_features_do_not_require_benchmarks(self):
        self.assertEqual(normalize_x_groups(["features"]), ["features"])
        self.assertEqual(normalize_x_groups(None), ["features", "era", "benchmark_models"])


if __name__ == "__main__":
    unittest.main()
