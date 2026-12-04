from __future__ import annotations

import unittest

import numpy as np
import pandas as pd


class TestRidgeControl(unittest.TestCase):
    def test_registered_model_fits_numeric_features_and_ignores_country(self):
        from agents.code.modeling.utils.model_factory import build_model

        rng = np.random.default_rng(41)
        values = rng.normal(size=(240, 3)).astype(np.float32)
        values[::17, 1] = np.nan
        target = 0.5 + 0.08 * values[:, 0] - 0.03 * np.nan_to_num(values[:, 1])
        frame = pd.DataFrame(values, columns=["f0", "f1", "f2"])
        frame["feature_country"] = "US"
        model = build_model(
            "RidgeControl",
            {"alpha": 10.0},
            feature_cols=["f0", "f1", "f2", "feature_country"],
        )
        model.fit(frame, target)
        predictions = model.predict(frame)

        self.assertEqual(model.n_features_in_, 3)
        self.assertEqual(predictions.shape, target.shape)
        self.assertTrue(np.isfinite(predictions).all())
        self.assertGreater(np.corrcoef(predictions, target)[0, 1], 0.9)

    def test_missing_features_and_infinity_are_rejected(self):
        from agents.code.modeling.models.ridge_control import RidgeControl

        model = RidgeControl(feature_cols=["f0", "f1"], alpha=1.0)
        with self.assertRaisesRegex(ValueError, "Missing RidgeControl features"):
            model.fit(pd.DataFrame({"f0": [0.0, 1.0]}), [0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "not infinity"):
            model.fit(pd.DataFrame({"f0": [0.0, np.inf], "f1": [1.0, 2.0]}), [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
