import pandas as pd

from competition.diagnostic_feature_sample_runner import _build_memory_lean_data_loader
from agents.code.modeling.utils.model_data import build_model_data_loader


def test_memory_lean_loader_matches_pipeline_loader():
    full = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "era": [1, 1, 2, 3],
            "target": [0.1, 0.3, 0.7, 0.9],
            "feature_a": [1.0, 2.0, 3.0, 4.0],
            "feature_b": [4.0, 3.0, 2.0, 1.0],
        }
    )
    kwargs = {
        "full": full,
        "x_cols": ["feature_a", "feature_b"],
        "era_col": "era",
        "target_col": "target",
        "id_col": "id",
    }
    original = build_model_data_loader(**kwargs).load([1, 3])
    memory_lean = _build_memory_lean_data_loader(**kwargs).load([1, 3])

    pd.testing.assert_frame_equal(memory_lean.X, original.X)
    pd.testing.assert_series_equal(memory_lean.y, original.y)
    pd.testing.assert_series_equal(memory_lean.era, original.era)
    pd.testing.assert_series_equal(memory_lean.id, original.id)
