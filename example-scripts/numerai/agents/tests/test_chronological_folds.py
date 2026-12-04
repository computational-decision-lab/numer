from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from agents.code.modeling.utils.model_data import build_model_data_loader
from agents.code.modeling.utils.numerai_cv import build_oof_predictions


class RecordedModel:
    def __init__(self, seen):
        self.seen = seen

    def fit(self, X, y):
        self.seen.append(X.era.tolist())

    def predict(self, X):
        return np.zeros(len(X))


class TestChronologicalFolds(unittest.TestCase):
    def run_folds(self, definitions):
        eras = [1, 5, 9, 13, 17, 21, 25, 29, 30, 31, 32, 33, 34, 35, 36]
        data = pd.DataFrame({"era": eras, "target": 0.5, "id": list(map(str, eras))})
        loader = build_model_data_loader(full=data, x_cols=["era"], era_col="era", target_col="target", id_col="id")
        seen = []
        with patch("agents.code.modeling.utils.numerai_cv.build_model", side_effect=lambda *a, **k: RecordedModel(seen)):
            predictions, metadata = build_oof_predictions(
                eras, loader, "recorded", {}, {}, {"embargo": 13, "folds": definitions},
                None, 1337, "id", "era", "target",
            )
        return predictions, metadata, seen

    def test_embargo_uses_calendar_eras_with_sparse_training(self):
        predictions, metadata, seen = self.run_folds([{"validation_start": 30, "validation_end": 36}])
        self.assertEqual(seen, [[1, 5, 9, 13]])
        self.assertEqual(predictions.era.tolist(), list(range(30, 37)))
        self.assertGreater(30 - max(seen[0]), 13)
        self.assertEqual(metadata["mode"], "explicit_expanding")

    def test_overlapping_validation_windows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            self.run_folds([{"validation_start": 30, "validation_end": 34}, {"validation_start": 33, "validation_end": 36}])


if __name__ == "__main__":
    unittest.main()
