"""Synthetic integration tests; real holdout files are never opened."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from competition.build_full_data import prepare, prepare_production_sample, sample_per_date, with_keys


class TestFullDataBuilder(unittest.TestCase):
    def test_sampling_is_deterministic_and_target_independent(self):
        frame = pd.DataFrame({"date": np.repeat(["2019-01-04", "2019-01-11"], 20),
                              "numerai_ticker": list(map(str, range(20))) * 2,
                              "target_jupiter_60": np.linspace(0, 1, 40)})
        first = sample_per_date(frame, 5)
        second = sample_per_date(frame.sample(frac=1, random_state=7).assign(target_jupiter_60=-999), 5)
        self.assertEqual(first.numerai_ticker.tolist(), second.numerai_ticker.tolist())
        self.assertEqual(first.groupby("date").size().tolist(), [5, 5])

    def test_keys_reject_duplicates_and_wrong_weekdays(self):
        row = pd.DataFrame({"date": ["2019-01-04"], "numerai_ticker": ["A"]})
        self.assertEqual(with_keys(row).era.iloc[0], 836)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            with_keys(pd.concat([row, row]))
        with self.assertRaisesRegex(ValueError, "Friday"):
            with_keys(row.assign(date="2019-01-03"))

    def test_streaming_preparation_cutoffs_coverage_and_reuse(self):
        with tempfile.TemporaryDirectory(prefix="numerai-builder-test-") as directory:
            root = Path(directory)
            (root / "features.json").write_text(json.dumps({"feature_sets": {"medium": ["feature_a", "feature_b", "feature_country"]}}))
            split_dates = {"train": ["2003-01-03", "2006-01-06", "2018-09-28"],
                           "validation": ["2019-01-04", "2023-09-29", "2023-12-29", "2024-01-05", "2026-07-31", "2026-10-30"]}
            for split, dates in split_dates.items():
                rows = [{"date": date, "numerai_ticker": f"stock-{i}", "data_type": split,
                         "target_jupiter_60": np.nan if date == "2026-07-31" and i == 0 else i / 12,
                         "feature_a": i % 5, "feature_b": (i + 1) % 5,
                         "feature_country": "US" if i % 2 else "AT"}
                        for date in dates for i in range(12)]
                frame = pd.DataFrame(rows).astype({"feature_a": "int8", "feature_b": "int8"})
                frame.to_parquet(root / f"{split}.parquet", index=False, row_group_size=12)
                benchmark = frame.loc[frame.date >= "2006-01-06", ["date", "numerai_ticker"]].copy()
                benchmark["lgbm_jupiter_60"] = np.arange(len(benchmark), dtype=np.float32)
                benchmark.to_parquet(root / f"{split}_benchmark_models.parquet", index=False)
            destination, manifest = prepare(root, {}, rows_per_date=3)
            self.assertEqual(manifest["outputs"]["development"]["rows"], 72)
            self.assertEqual(manifest["outputs"]["frozen_fit"]["rows"], 60)
            self.assertEqual(manifest["outputs"]["frozen_fit_sample"]["rows"], 15)
            self.assertEqual(manifest["outputs"]["holdout_locked"]["rows"], 23)
            self.assertEqual(manifest["coverage"]["train"]["missing_pre2006_rows"], 12)
            self.assertEqual(manifest["invalid_labels_by_date"], {"2026-07-31": 1})
            self.assertEqual(manifest["outputs"]["frozen_fit"]["last_date"], "2023-09-29")
            self.assertEqual(manifest["outputs"]["holdout_locked"]["first_date"], "2024-01-05")
            self.assertEqual(manifest["feature_dtypes"]["feature_a"], "int8")
            self.assertEqual(manifest["feature_dtypes"]["feature_country"], "string")
            self.assertEqual(manifest["categorical_features"], ["feature_country"])
            reused, second = prepare(root, {}, rows_per_date=3)
            self.assertEqual(destination, reused)
            self.assertEqual(manifest, second)
            production, production_metadata = prepare_production_sample(destination)
            self.assertEqual(production_metadata["rows"], 24)
            self.assertEqual(production_metadata["dates"], 8)
            self.assertEqual(production_metadata["rows_by_date"]["2023-12-29"], 3)
            self.assertEqual(production_metadata["last_date"], "2026-07-31")
            self.assertEqual(prepare_production_sample(destination), (production, production_metadata))


if __name__ == "__main__":
    unittest.main()
