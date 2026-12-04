from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import pandas as pd

from agents.code.modeling.utils.pipeline import load_and_prepare_data


class TestPipelineFeatureExclusion(unittest.TestCase):
    def test_excluded_features_are_applied_before_parquet_projection(self) -> None:
        napi = Mock()
        loaded_columns: list[str] = []

        def fake_load_full_data(*args, **kwargs):
            loaded_columns.extend(args[2])
            return pd.DataFrame(
                {
                    "era": [1],
                    "target": [0.5],
                    "feature_numeric": [0.1],
                }
            )

        with patch(
            "agents.code.modeling.utils.pipeline.load_features",
            return_value=["feature_numeric", "feature_country"],
        ), patch(
            "agents.code.modeling.utils.pipeline.load_full_data",
            side_effect=fake_load_full_data,
        ):
            full, features = load_and_prepare_data(
                napi,
                "v6.0",
                "medium",
                "target",
                "era",
                "id",
                full_data_path="snapshot.parquet",
                nan_missing_all_twos=False,
                missing_value=2.0,
                excluded_features={"feature_country"},
            )

        self.assertEqual(features, ["feature_numeric"])
        self.assertEqual(loaded_columns, ["feature_numeric"])
        self.assertEqual(len(full), 1)

    def test_unknown_excluded_feature_fails_before_data_load(self) -> None:
        with patch(
            "agents.code.modeling.utils.pipeline.load_features",
            return_value=["feature_numeric"],
        ), patch(
            "agents.code.modeling.utils.pipeline.load_full_data"
        ) as load_full_data:
            with self.assertRaisesRegex(ValueError, "outside the selected feature set"):
                load_and_prepare_data(
                    Mock(),
                    "v6.0",
                    "medium",
                    "target",
                    "era",
                    "id",
                    full_data_path="snapshot.parquet",
                    nan_missing_all_twos=False,
                    missing_value=2.0,
                    excluded_features={"feature_country"},
                )

        load_full_data.assert_not_called()


if __name__ == "__main__":
    unittest.main()
